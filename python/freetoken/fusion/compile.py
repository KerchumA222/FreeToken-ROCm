"""Partition a :class:`~freetoken.fusion.ir.Graph` into contraction-anchored kernels and write Triton for each.

Partitioning (one kernel per ``contract``, in topological order):

- The kernel's prologue is everything the contraction's activation needs that no earlier kernel computed. It runs inside the GEMV's
  K loop, so its values never leave registers. A prologue ``reduce`` over the looped K axis (an RMSNorm statistic) becomes a pre-pass:
  one extra loop over K that only accumulates; the second loop then computes the normalized value exactly as the unfused path rounds it.
- The epilogue is every later node whose inputs this kernel has (or can load). A ``reduce`` there may only run over a static output axis
  (a small axis unrolled in the program, such as the four hyper-connection streams), because every program owns all of it.
- A graph without a contraction (an elementwise chain with per-row statistics, such as a gated norm) uses row kernels: one program
  per assignment of the outer axes, the statistics' axis whole in its tile. Different large reduction axes are split at reduction
  results, retaining their following casts/layouts and sharing the materialized value. A row kernel can write q8_1 blocks.
- A value one kernel computes and a later one needs is rematerialized there when it is elementwise over values that are in memory
  anyway (graph outputs, inputs, statistics), and otherwise stored by its producer as a temporary.

Code generation unrolls the static axes at generation time, so ``load once, use for every stream`` is plain common-subexpression
elimination: a value whose axes do not include the unrolled axis has one memo entry and is emitted once. Values without the loop axis
are hoisted above the loop. Masked lanes are zeroed before they reach a sum.
"""

from __future__ import annotations

import hashlib
import importlib.util
import itertools
import math
import os
import struct
import sys
import tempfile
from dataclasses import dataclass, field
from pathlib import Path

import torch

from .ir import IQ4_NL_VALUES, INDEX_DTYPES, ROWS, SPLIT_AXIS, WEIGHT_BYTES, Graph, Node

MAX_STATIC = 16  # an axis this small or smaller may be unrolled in the program
_TORCH_DTYPES = {"f32": torch.float32, "f16": torch.float16, "bf16": torch.bfloat16, "q8_1": torch.uint8,
                 "i32": torch.int32, "i64": torch.int64}
Q8_BLOCK, Q8_BLOCK_BYTES, Q8_ROW_PADDING = 32, 36, 512


def q8_1_row_bytes(k: int) -> int:
    """Bytes of one q8_1 row of ``k`` values: 36 per 32 values, the row zero padded to a multiple of 512 values."""
    return -(-k // Q8_ROW_PADDING) * Q8_ROW_PADDING // Q8_BLOCK * Q8_BLOCK_BYTES
_TL_DTYPES = {"f16": "tl.float16", "bf16": "tl.bfloat16"}


class Unsupported(Exception):
    """The graph has a shape this compiler cannot fuse; the caller keeps its unfused path."""


# ------------------------------------------------------------------------------------------------------------------------------
# partition


@dataclass
class KernelPlan:
    index: int
    contract: Node | None  # None: a row kernel (statistics over ``row_axis`` held whole in the program, no contraction)
    row_axis: str | None = None
    chunked: bool = False  # a row kernel with no statistic over ``row_axis``: the axis is tiled across programs
    prologue: set[int] = field(default_factory=set)
    epilogue: set[int] = field(default_factory=set)
    remat: set[int] = field(default_factory=set)  # copies of an earlier kernel's elementwise values
    stores: list[Node] = field(default_factory=list)  # values this kernel writes to memory

    def computes(self, n: Node) -> bool:
        return (n.id in self.prologue or n.id in self.epilogue or n.id in self.remat
                or (self.contract is not None and n.id == self.contract.id))


@dataclass
class Plan:
    graph: Graph
    kernels: list[KernelPlan]
    buffers: dict[int, str]  # node id -> buffer name, for every value in memory (inputs, outputs, temporaries)
    inplace: dict[str, str] = field(default_factory=dict)  # output -> the input it may overwrite, verified by _check_inplace
    q8_pad_written: set = field(default_factory=set)  # q8 outputs whose kernel writes the padded tail itself: no zero fill

    def describe(self) -> str:
        from .analyze import opportunities

        lines = []
        for opportunity in opportunities(self.graph):
            lines.append(f"opportunity: {opportunity}")
        for k in self.kernels:
            c = k.contract
            if c is None:
                lines.append(f"kernel {k.index}: rows, whole {k.row_axis} per program")
            else:
                lines.append(f"kernel {k.index}: contract %{c.id} over {c.attr['over']} -> [{','.join(c.axes)}]")
            for label, ids in (("prologue", k.prologue), ("epilogue", k.epilogue), ("remat", k.remat)):
                if ids:
                    lines.append(f"  {label}: " + " ".join(f"%{i}" for i in sorted(ids)))
            lines.append("  stores: " + " ".join(f"%{n.id}->{self.buffers[n.id]}" for n in k.stores))
        return "\n".join(lines)


def _reaches_contract(n: Node, stop: set[int]) -> bool:
    if n.id in stop or n.op in ("input", "const"):
        return False
    if n.op == "contract":
        return True
    return any(_reaches_contract(a, stop) for a in n.args)


def _partition_rows(g: Graph) -> Plan:
    buffers = {n.id: n.attr["name"] for n in g.live() if n.op == "input"}
    buffers.update({n.id: name for name, n in g.outputs.items()})
    materialized: set[int] = set()
    kernels = []

    def region(roots):
        seen = {}

        def visit(n):
            if n.id in seen or n.id in materialized or n.op in ("input", "const"):
                return
            for a in n.args:
                visit(a)
            seen[n.id] = n

        for n in roots:
            visit(n)
        return list(seen.values())

    def build(roots):
        roots = [n for n in roots if n.id not in materialized]
        if not roots:
            return
        nodes = region(roots)
        # A flat lane cannot also serve as the independent reduction lane of its producer.
        cuts = {n.args[0].id: n.args[0] for n in nodes if n.op == "flatten"
                and any(a.op in ("reduce", "topk") for a in region(n.args))}
        if cuts:
            build(sorted(cuts.values(), key=lambda n: n.id))
            build(roots)
            return
        large = [n for n in nodes if n.op in ("reduce", "topk") and g.sizes[n.attr["axis"]] > MAX_STATIC]
        if len({n.attr["axis"] for n in large}) > 1:
            axis = max(large, key=lambda n: n.id).attr["axis"]
            cuts, visited = {}, set()

            def boundary(n):
                if n.id in visited or n.id in materialized or n.op in ("input", "const"):
                    return
                visited.add(n.id)
                while n.op == "cast" and n.dtype == "f32":
                    n = n.args[0]
                base = n
                while base.op in ("cast", "permute"):
                    base = base.args[0]
                if base.op == "reduce" and g.sizes[base.attr["axis"]] > MAX_STATIC and base.attr["axis"] != axis:
                    # Keep the eager rounding/layout immediately after a reduction
                    # with its producer, rather than widening the temporary.
                    cuts[n.id] = n
                    return
                for a in n.args:
                    boundary(a)

            for n in roots:
                boundary(n)
            build(sorted(cuts.values(), key=lambda n: n.id))
            build(roots)
            return
        # Every choice below is over ordered lists: a set's order follows string hashing, which differs per process, and the
        # same graph then compiled to different kernels (and tuning keys) from one run to the next.
        reduced = list(dict.fromkeys(n.attr["axis"] for n in large))
        out_axes = list(dict.fromkeys(a for n in roots for a in n.axes if a != ROWS))
        biggest = max(roots, key=lambda n: math.prod(g.sizes[a] for a in n.axes if a != ROWS))

        def pick(axes):  # the largest axis; on a tie, the innermost axis of the largest store, whose lanes carry the most work
            inner = [a for a in biggest.axes if a != ROWS]
            return max(axes, key=lambda a: (g.sizes[a], inner.index(a) if a in inner else -1))

        if not reduced:
            all_reduced = list(dict.fromkeys(n.attr["axis"] for n in nodes if n.op == "reduce"))
            candidates = out_axes or all_reduced
            if candidates:
                axis = pick(candidates)
                if axis in all_reduced:
                    reduced = [axis]
        if not out_axes and not reduced:
            raise Unsupported("no output with a column axis")
        axis = reduced[0] if reduced else pick(out_axes)
        for n in roots:
            buffers.setdefault(n.id, f"t{n.id}")
        kernels.append(KernelPlan(len(kernels), None, axis, not reduced,
                                  prologue={n.id for n in nodes}, stores=roots))
        materialized.update(n.id for n in roots)

    build(list(g.outputs.values()))
    return Plan(g, kernels, buffers)


def partition(g: Graph, split_stats: bool = False, split_prologue: bool = False) -> Plan:
    """``split_stats``: a prologue that needs a statistic over the K axis runs as its own row kernel first, instead of as a pre-pass
    that every program of the contraction repeats. ``split_prologue`` also materializes pointwise activations, using tiled row
    kernels when there is no K statistic. Offline measurements choose whether sharing the work offsets the extra launch."""
    live = g.live()
    contracts = [n for n in live if n.op == "contract"]
    if not contracts:
        return _partition_rows(g)
    owner: dict[int, int] = {}
    kernels: list[KernelPlan] = []

    downstream: set[int] = set()  # nodes computed from some contraction's result
    for n in live:
        if n.op == "contract" or any(a.id in downstream for a in n.args):
            downstream.add(n.id)

    def claim_prologue(n: Node, k: KernelPlan) -> None:
        # what an earlier contraction feeds belongs to that kernel's epilogue, and reaches this one through memory
        if n.op in ("input", "const") or n.id in owner or n.id in downstream:
            return
        owner[n.id] = k.index
        k.prologue.add(n.id)
        for a in n.args:
            claim_prologue(a, k)

    for i, c in enumerate(contracts):
        k = KernelPlan(i, c)
        claim_prologue(c.args[0], k)
        owner[c.id] = i
        kernels.append(k)
    # Values computed from inputs alone (a window of a bias vector, a scalar out of a scale tensor) belong to no contraction. They are
    # cheap, so each goes to the earliest kernel that uses it, after the others are placed.
    input_only: set[int] = set()
    for n in live:
        if n.op not in ("input", "const", "contract") and n.id not in owner and all(
                a.op in ("input", "const") or a.id in input_only for a in n.args):
            input_only.add(n.id)
    for n in live:
        if n.id in owner or n.op in ("input", "const") or n.id in input_only:
            continue
        deps = [owner[a.id] for a in n.args if a.id in owner]
        if not deps:
            raise Unsupported(f"{n!r} depends only on inputs and is not under a contraction")
        owner[n.id] = max(deps)
        kernels[owner[n.id]].epilogue.add(n.id)
    # Input-only values that reduce over a large axis (or are computed from one, or that only an output reads) are row work: they
    # run in the row kernel ahead of the first contraction, like the epilogue values beside it below.
    row_work: set[int] = set()
    if input_only:
        users = g.users()
        for n in live:
            if n.id in input_only and ((n.op == "reduce" and g.sizes[n.attr["axis"]] > MAX_STATIC)
                                       or any(a.id in row_work for a in n.args)):
                row_work.add(n.id)
        for n in reversed(live):  # users come later in the order, so they are placed first
            if n.id not in input_only or n.id in row_work:
                continue
            placed = [owner[u.id] for u in users.get(n.id, []) if u.id in owner]
            if not placed or any(u.id in row_work for u in users.get(n.id, [])):
                row_work.add(n.id)
                continue
            k = kernels[min(placed)]
            owner[n.id] = k.index
            in_prologue = any(owner.get(u.id) == k.index and (u.id in k.prologue or u is k.contract) for u in users[n.id])
            (k.prologue if in_prologue else k.epilogue).add(n.id)
        for nid in row_work:
            owner[nid] = 0

    # An epilogue value that does not depend on the contraction's result (the layer input mixed from the same streams the GEMV
    # reads, and its norm) has the K axis, not the output axis: it runs in the row kernel ahead of the contraction, beside the
    # prologue it is computed from. A contraction with such values always gets that row kernel.
    side = {k.index: {nid for nid in k.epilogue if nid not in downstream} for k in kernels}
    side[0] |= row_work
    split_k = any(k.contract.attr.get("split") for k in kernels)
    if split_stats or split_prologue or any(side.values()) or split_k:
        by_id = {n.id: n for n in live}
        split: list[KernelPlan] = []
        for k in kernels:
            kaxis = k.contract.attr["over"][-1]
            statistic = any(by_id[i].op == "reduce" and by_id[i].attr["axis"] == kaxis for i in k.prologue | side[k.index])
            if (k.prologue or side[k.index]) and (split_prologue or statistic or side[k.index]):
                split.append(KernelPlan(-1, None, kaxis, chunked=not statistic, prologue=k.prologue | side[k.index]))
                k.prologue = set()
                k.epilogue -= side[k.index]
            elif side[k.index]:
                raise Unsupported("values beside a contraction with no prologue to share a row kernel with")
            split.append(k)
            if k.contract.attr.get("split"):
                # split-K: the contraction kernel writes its partial sums; everything after them (their sum first) is a row
                # kernel over the output axis, held whole when the epilogue reduces over it
                if k.prologue & {n.id for n in g.outputs.values()}:
                    raise Unsupported("a split contraction's programs would each write its prologue outputs")
                out_axes = [a for a in k.contract.axes if a not in (ROWS, SPLIT_AXIS)]
                vaxis = max(out_axes, key=lambda a: g.sizes[a])
                # The finish kernel's program axis is an axis of what it writes: the contraction's output axis when a stored value
                # has it, else the largest axis of the stores (gate math over windows of 24 logits writes [4], [4] and [16]: the
                # windows are then read from the partial sums at their offsets)
                written = [by_id[i] for i in k.epilogue if by_id[i].id in {n.id for n in g.outputs.values()}]
                axis = vaxis
                if written and not any(vaxis in n.axes for n in written):
                    # the innermost axis of the largest store: its lanes carry the most work, and every other axis is unrolled
                    # (a [4, 4] gate matrix along its columns, not along the [4] gates beside it)
                    largest = max(written, key=lambda n: math.prod(g.sizes[a] for a in n.axes if a != ROWS))
                    axis = next((a for a in reversed(largest.axes) if a != ROWS), vaxis)
                whole = any(by_id[i].op in ("reduce", "topk", "slice") and by_id[i].attr["axis"] == axis for i in k.epilogue)
                # a reduction over the axis, or windows of it renamed onto other axes, need the whole row in one program
                split.append(KernelPlan(-1, None, axis, chunked=not whole, prologue=set(k.epilogue)))
                k.epilogue = set()
        old = {id(k): k.index for k in kernels}
        for i, k in enumerate(split):
            k.index = i
        remap = {old[id(k)]: k.index for k in split if id(k) in old}
        owner = {nid: remap[o] for nid, o in owner.items()}
        for k in split:
            if k.contract is None:
                for nid in k.prologue:
                    owner[nid] = k.index
        kernels = split

    outputs = {n.id for n in g.outputs.values()}
    buffers: dict[int, str] = {n.id: n.attr["name"] for n in live if n.op == "input"}
    for name, n in g.outputs.items():
        if n.op == "input":
            raise Unsupported("an output that is an input")
        buffers[n.id] = name
    materialized = set(outputs)

    def resolve(a: Node, k: KernelPlan, prologue: bool) -> None:
        """Make ``a`` (computed by an earlier kernel) available in ``k``: load it or recompute it.

        Recompute only for an epilogue, which runs once per output tile; a contraction prologue runs in every program for every K
        chunk, so recomputing there multiplies the work by the program count (measured: 22.7 us down GEMV loading ``rn`` against
        30.8 us recomputing it from ``R'`` and the statistic)."""
        if a.op in ("input", "const") or k.computes(a):
            return
        if a.id in materialized:
            return
        if not prologue and a.op in ("pw", "cast", "slice", "unflatten", "permute") and not _reaches_contract(a, materialized):
            k.remat.add(a.id)
            for b in a.args:
                resolve(b, k, prologue)
            return
        materialized.add(a.id)
        buffers[a.id] = f"t{a.id}"

    by_id = {n.id: n for n in live}
    for k in kernels:
        for nid in sorted(k.prologue | k.epilogue | ({k.contract.id} if k.contract is not None else set())):
            in_prologue = nid in k.prologue or (k.contract is not None and nid == k.contract.id)
            for a in by_id[nid].args:
                if a.id in owner and owner[a.id] != k.index:
                    resolve(a, k, in_prologue)
    for k in kernels:
        k.stores = [by_id[i] for i in sorted(materialized) if owner.get(i) == k.index]
    return Plan(g, kernels, buffers)


# ------------------------------------------------------------------------------------------------------------------------------
# code generation


class _Ctx:
    """How each axis is indexed at this point of the kernel: ``("dyn", expr, mask)`` or ``("static", int)``."""

    def __init__(self, index: dict[str, tuple]):
        self.index = index

    def bind(self, **kw: tuple) -> "_Ctx":
        out = dict(self.index)
        out.update(kw)
        return _Ctx(out)

    def sig(self, axes: tuple[str, ...]) -> tuple:
        return tuple((a, self.index[a]) for a in axes if a in self.index)


class _KernelWriter:
    def __init__(self, plan: Plan, k: KernelPlan):
        self.epilogue_windows: set[str] = set()  # window axes the GEMV epilogue binds to the lanes of its blocked axis
        self.plan, self.k, self.g = plan, k, plan.graph
        self.sizes = self.g.sizes
        self.params: dict[str, Node] = {}  # buffer name -> node, for every pointer argument
        self.lines: list[str] = []
        self.pending_outer: list[str] = []
        self.outer_memo: dict = {}
        self.inner_memo: dict | None = None
        self.inner_lines: list[str] | None = None
        self.loop_axis: str | None = None
        self.prepass_acc: dict[tuple, str] = {}
        self.tile_axis: str | None = None
        self.topk_memo: dict = {}
        self.q8_tile = False  # a GEMV kernel that writes q8 blocks: its output tile must be whole blocks
        self.chunk_span = None  # a tiled row kernel's walked length: its axis, or the padded q8 row
        self.accesses: list[tuple] = []  # (kind, buffer, {axis: index expression}, sequence, segment) for the in-place check
        self.segment = 0
        self._tmp = itertools.count()
        c = k.contract
        if c is None:
            self.vaxis = k.row_axis
            self.grid_axes: tuple[str, ...] = ()
            return
        x, w = c.args
        self.over = c.attr["over"]
        self.kaxis = self.over[-1]
        self.kstatic = self.over[:-1]
        out_axes = [a for a in c.axes if a not in (ROWS, SPLIT_AXIS)]  # a split-K partial's index is the program's, not a tile's
        if not out_axes:
            raise Unsupported("a contraction with no output axis")
        self.vaxis = max(out_axes, key=lambda a: self.sizes[a])
        self.vstatic = tuple(a for a in out_axes if a != self.vaxis)
        for a in self.kstatic + self.vstatic:
            if self.sizes[a] > MAX_STATIC:
                raise Unsupported(f"axis {a} ({self.sizes[a]}) is too large to unroll")
        if self.vaxis not in w.axes:
            raise Unsupported("the blocked output axis must come from the weight")
        self.x, self.w = x, w
        self.ksplit = c.attr.get("split")
        # Loop coalescing: an activation read straight from memory, contiguous over the contraction axes like the weight, is one flat
        # K range; looping per stream instead wastes the lanes of every partial tile (4 x 2560 in 1024-wide tiles is 17%).
        self.ksize = self.sizes[self.kaxis]
        self.pinned: dict[str, tuple] = {}
        if self.kstatic and not k.prologue and x.id in plan.buffers and not k.computes(x):
            self.ksize = math.prod(self.sizes[a] for a in self.over)
            self.pinned = {a: ("static", 0) for a in self.kstatic}  # the flat offset of (0, ..., k) is k
            self.kstatic = ()

    # -- helpers ---------------------------------------------------------------------------------------------------------

    def stride(self, n: Node, axis: str) -> str:
        if axis == ROWS:
            return f"s_{self.plan.buffers[n.id]}"
        axes = [a for a in n.axes if a != ROWS]
        return str(math.prod(self.sizes[a] for a in axes[axes.index(axis) + 1:]))

    def address(self, n: Node, ctx: _Ctx, kind: str = "load") -> tuple[str, str | None]:
        if n.id in self.plan.buffers:
            self.accesses.append((kind, self.plan.buffers[n.id], {a: ctx.index.get(a) for a in n.axes},
                                  len(self.accesses), self.segment))
        terms, masks = [], []
        for a in n.axes:
            if a not in ctx.index:
                raise Unsupported(f"axis {a} of {n!r} is not indexed here")
            kind = ctx.index[a]
            if kind[0] == "static":
                if kind[1]:
                    terms.append(f"{kind[1] * int(self.stride(n, a)) if a != ROWS else kind[1]}")
            else:
                terms.append(f"({kind[1]}) * {self.stride(n, a)}")
                if kind[2]:
                    masks.append(kind[2])
        name = self.plan.buffers[n.id]
        self.params[name] = n
        ptr = f"p_{name}" + "".join(f" + {t}" for t in terms)
        return ptr, (" & ".join(f"({m})" for m in masks) if masks else None)

    def new(self, prefix: str = "v") -> str:
        return f"{prefix}{next(self._tmp)}"

    def put(self, line: str, inner: bool) -> None:
        (self.inner_lines if inner and self.inner_lines is not None else
         self.pending_outer if self.inner_lines is not None else self.lines).append(line)

    # -- expressions -----------------------------------------------------------------------------------------------------

    def emit(self, n: Node, ctx: _Ctx) -> str:
        # in the loop when any axis is indexed by the loop offsets (a slice can rename the loop axis)
        inner = self.loop_axis is not None and any(
            ctx.index[a][0] == "dyn" and "offs_k" in ctx.index[a][1] for a in n.axes if a in ctx.index)
        memo = self.inner_memo if inner else self.outer_memo
        key = (n.id, ctx.sig(n.axes))
        if key in memo:
            return memo[key]
        val = self._emit(n, ctx, inner)
        memo[key] = val
        return val

    def _emit(self, n: Node, ctx: _Ctx, inner: bool) -> str:
        op = n.op
        if op == "const":
            value = n.attr["value"]
            if value == 0.0 and math.copysign(1.0, value) < 0:
                # Triton's Python literal cache equates +0.0 and -0.0. Build
                # the signed zero from its bits so division retains its sign.
                bits = struct.unpack("!I", struct.pack("!f", value))[0]
                return f"tl.full((), {bits}, tl.uint32).to(tl.float32, bitcast=True)"
            return repr(value) if math.isfinite(value) else f"float({repr(str(value))})"
        if n.id in self.plan.buffers and not self.k.computes(n):
            ptr, mask = self.address(n, ctx)
            t = self.new()
            if n.dtype in INDEX_DTYPES:  # an index: kept integer, used only in addresses
                m = f", mask={mask}, other=0" if mask else ""
                self.put(f"{t} = tl.load({ptr}{m}).to(tl.int64)", inner)
                return t
            m = f", mask={mask}, other=0.0" if mask else ""
            self.put(f"{t} = tl.load({ptr}{m}).to(tl.float32)", inner)
            return t
        if op == "pw":
            a = [self.emit(x, ctx) for x in n.args]
            fn = n.attr["fn"]
            expr = {
                "add": lambda: f"{a[0]} + {a[1]}", "sub": lambda: f"{a[0]} - {a[1]}",
                "mul": lambda: f"{a[0]} * {a[1]}", "div": lambda: f"{a[0]} / {a[1]}",
                "minimum": lambda: f"tl.minimum({a[0]}, {a[1]}, propagate_nan=tl.PropagateNan.ALL)",
                "maximum": lambda: f"tl.maximum({a[0]}, {a[1]}, propagate_nan=tl.PropagateNan.ALL)",
                "neg": lambda: f"-{a[0]}", "sigmoid": lambda: f"tl.sigmoid({a[0]})",
                "silu": lambda: f"{a[0]} * tl.sigmoid({a[0]})", "rsqrt": lambda: f"tl.rsqrt({a[0]})",
                "exp": lambda: f"tl.exp({a[0]})",
                "gelu": lambda: f"0.5 * {a[0]} * (1.0 + libdevice.erf({a[0]} * 0.7071067811865476))",
                "gelu_tanh": lambda: f"0.5 * {a[0]} * (1.0 + libdevice.tanh(0.7978845608028654 * ({a[0]} + 0.044715 * {a[0]} * {a[0]} * {a[0]})))",
                "tanh": lambda: f"libdevice.tanh({a[0]})", "sqrt": lambda: f"tl.sqrt({a[0]})",
                "abs": lambda: f"tl.abs({a[0]})", "log": lambda: f"tl.log({a[0]})",
            }[fn]()
            t = self.new()
            self.put(f"{t} = {expr}", inner)
            return t
        if op == "permute":
            return self.emit(n.args[0], ctx)
        if op == "topk":
            return self.emit_topk(n, ctx, inner)
        if op == "gather":
            table, index = n.args
            idx = self.emit(index, ctx)
            return self.emit(table, ctx.bind(**{n.attr["axis"]: ("dyn", idx, None)}))
        if op == "concat":
            axis, part_axes = n.attr["axis"], n.attr["part_axes"]
            kind = ctx.index.get(axis)
            if kind is None:
                raise Unsupported(f"concat axis {axis} is not indexed here")
            # the pieces index their own axes; the concatenated axis means nothing inside them
            inner_ctx = _Ctx({a: v for a, v in ctx.index.items() if a != axis})
            offsets = list(itertools.accumulate((self.sizes[a] for a in part_axes), initial=0))
            if kind[0] == "static":
                j = next(j for j in range(len(part_axes)) if offsets[j] <= kind[1] < offsets[j + 1])
                return self.emit(n.args[j], inner_ctx.bind(**{part_axes[j]: ("static", kind[1] - offsets[j])}))
            e, mask = kind[1], kind[2]
            values = []
            for j, (part, pa) in enumerate(zip(n.args, part_axes)):
                window = f"(({e}) >= {offsets[j]}) & (({e}) < {offsets[j + 1]})"
                values.append(self.emit(part, inner_ctx.bind(**{pa: ("dyn", f"({e}) - {offsets[j]}",
                                                                      f"({mask}) & {window}" if mask else window)})))
            expr = values[-1]
            for j in range(len(values) - 2, -1, -1):
                expr = f"tl.where(({e}) < {offsets[j + 1]}, {values[j]}, {expr})"
            t = self.new()
            self.put(f"{t} = {expr}", inner)
            return t
        if op == "cast":
            a = self.emit(n.args[0], ctx)
            if n.dtype == "f32":
                return a
            t = self.new()
            self.put(f"{t} = {a}.to({_TL_DTYPES[n.dtype]}).to(tl.float32)", inner)
            return t
        if op == "flatten":
            outer, inner_axis = n.attr["pair"]
            kind, index, *mask = ctx.index[n.attr["axis"]]
            size = self.sizes[inner_axis]
            if kind == "static":
                i, j = divmod(index, size)
                mapped = {outer: ("static", i), inner_axis: ("static", j)}
            else:
                mapped = {outer: ("dyn", f"({index}) // {size}", mask[0]),
                          inner_axis: ("dyn", f"({index}) % {size}", mask[0])}
            return self.emit(n.args[0], ctx.bind(**mapped))
        if op == "unflatten":  # the source element of (i, j) is i * size(j) + j
            ax, (outer, inner) = n.attr["axis"], n.attr["new_axes"]
            ko, ki = ctx.index.get(outer), ctx.index.get(inner)
            if ko is None or ki is None:
                raise Unsupported(f"unflatten axes {outer}, {inner} are not indexed here")
            size = self.sizes[inner]
            if ko[0] == "static" and ki[0] == "static":
                return self.emit(n.args[0], ctx.bind(**{ax: ("static", ko[1] * size + ki[1])}))
            expr = lambda k: str(k[1]) if k[0] == "static" else f"({k[1]})"
            masks = [k[2] for k in (ko, ki) if k[0] != "static" and k[2]]
            mask = " & ".join(f"({m})" for m in masks) if masks else None
            return self.emit(n.args[0], ctx.bind(**{ax: ("dyn", f"{expr(ko)} * {size} + {expr(ki)}", mask)}))
        if op == "slice":
            na, ax, st, sp = n.attr["new_axis"], n.attr["axis"], n.attr["start"], n.attr["stop"]
            # The source axis already indexed is the same element only for a window of the GEMV's blocked output axis (the epilogue
            # binds both to the same lane). Anywhere else the slice must re-index its source from the new axis: a slice that renames
            # the stream axis inside a sum over the new name read the destination stream for every term.
            if ax in ctx.index and (na not in ctx.index or na in self.epilogue_windows):
                return self.emit(n.args[0], ctx)
            kind = ctx.index.get(na)
            if kind is None:
                raise Unsupported(f"slice axis {na} is not indexed here")
            if kind[0] == "static":
                return self.emit(n.args[0], ctx.bind(**{ax: ("static", kind[1] + st)}))
            return self.emit(n.args[0], ctx.bind(**{ax: ("dyn", f"({kind[1]}) + {st}", kind[2])}))
        if op == "reduce":
            axis, kind = n.attr["axis"], n.attr["kind"]
            acc = self.prepass_acc.get((n.id, ctx.sig(n.axes)))
            if acc is not None:
                return f"{acc}[:, None]"
            if self.k.contract is None and axis == self.vaxis:  # a row kernel holds the whole axis
                if self.k.chunked:
                    raise Unsupported(f"{n!r} reduces over the tiled axis")
                # over the program's own lanes, whatever shifted window (a concat piece, a slice) reached this statistic
                v = self.emit(n.args[0], ctx.bind(**{axis: self.vbase}))
                t = self.new("stat")
                div = f" / {self.sizes[axis]}.0" if kind == "mean" else ""
                reduce_fn = "tl.max" if kind == "max" else "tl.sum"
                fill = "float('-inf')" if kind == "max" else "0.0"
                if self.tile_axis is not None:
                    self.put(f"{t} = ({reduce_fn}(tl.where(mask_m[:, None, None] & mask_n[None, :, None] & mask_v[None, None, :], "
                             f"tl.broadcast_to({v}, (BLOCK_M, BLOCK_N, BLOCK_K)), {fill}), axis=2){div})[:, :, None]", inner)
                else:
                    self.put(f"{t} = ({reduce_fn}(tl.where(mask_m[:, None] & mask_v[None, :], "
                             f"tl.broadcast_to({v}, (BLOCK_M, BLOCK_K)), {fill}), axis=1){div})[:, None]", inner)
                return t
            # A small axis is summed by unrolling it, whatever an enclosing expression bound it to (the result does not have the
            # axis), unless it is the program's own lanes: those values are a vector and cannot be taken one index at a time.
            own = {self.vaxis, getattr(self, "kaxis", None), getattr(self, "tile_axis", None)} | self.epilogue_windows
            if (axis in ctx.index and ctx.index[axis][0] != "static" and axis in own) or self.sizes[axis] > MAX_STATIC:
                raise Unsupported(f"{n!r} reduces over an axis the program does not own")
            parts = [self.emit(n.args[0], ctx.bind(**{axis: ("static", v)})) for v in range(self.sizes[axis])]
            t = self.new()
            scale = f" * {1.0 / self.sizes[axis]!r}" if kind == "mean" else ""
            expr = " + ".join(parts)
            if kind == "max":
                expr = parts[0]
                for part in parts[1:]:
                    expr = f"tl.maximum({expr}, {part}, propagate_nan=tl.PropagateNan.ALL)"
            self.put(f"{t} = ({expr}){scale}", inner)
            return t
        if op == "contract":
            if n.id != self.k.contract.id:
                raise Unsupported("another kernel's contraction")
            for a in self.vstatic:
                if ctx.index.get(a, ("dyn",))[0] != "static":
                    raise Unsupported(f"static output axis {a} is not bound")
            return self.acc_name({a: ctx.index[a][1] for a in self.vstatic})
        raise Unsupported(f"cannot emit {n!r} here")

    def emit_topk(self, n: Node, ctx: _Ctx, inner: bool) -> str:
        """The ``k`` largest along the row kernel's whole axis by repeated max: each round takes the max, its lowest index, and masks
        that lane out. Values and indices of one top-k share these rounds."""
        axis, k, x = n.attr["axis"], n.attr["k"], n.args[0]
        if self.k.contract is not None or axis != self.vaxis or self.k.chunked or self.tile_axis is not None:
            raise Unsupported("top-k needs a row kernel that holds its whole axis")
        key = (x.id, k, tuple((a, ctx.index[a]) for a in x.axes if a != axis and a in ctx.index))
        t = self.topk_memo.get(key)
        if t is None:
            t = self.topk_memo[key] = self.new("tk")
            v = self.emit(x, ctx.bind(**{axis: self.vbase}))
            V = self.sizes[axis]
            self.put(f"{t}_x = tl.where(mask_m[:, None] & mask_v[None, :], tl.broadcast_to({v}, (BLOCK_M, BLOCK_K)), float('-inf'))", inner)
            for i in range(k):
                self.put(f"{t}_v{i} = tl.max({t}_x, axis=1)", inner)
                self.put(f"{t}_i{i} = tl.min(tl.where({t}_x == {t}_v{i}[:, None], offs_v[None, :], {V}), axis=1)", inner)
                if i + 1 < k:
                    self.put(f"{t}_x = tl.where(offs_v[None, :] == {t}_i{i}[:, None], float('-inf'), {t}_x)", inner)
        new_axis = n.attr["new_axis"]
        if new_axis is None:
            i = 0
        else:
            kind = ctx.index.get(new_axis)
            if kind is None or kind[0] != "static":
                raise Unsupported(f"top-k axis {new_axis} must be unrolled where it is used")
            i = kind[1]
        return f"{t}_{'v' if n.attr['part'] == 'values' else 'i'}{i}[:, None]"

    def acc_name(self, assign: dict[str, int]) -> str:
        return "acc" + "".join(f"_{a}{v}" for a, v in sorted(assign.items()))

    def store_q8(self, n: Node, ctx: _Ctx) -> None:
        """Write a row kernel's tile as q8_1 blocks: per 32 values ``d = amax / 127`` and the sum as fp16, then ``round(x / d)`` int8.

        The quotient is a multiply by the hardware reciprocal, which matches the C++ quantizer's rounding best (kernel/triton/norm_q8.py).
        A concat along the innermost axis of pieces that are each the program's whole axis (``cat([norm(e), norm(h)])`` ahead of an
        MTP head's ``eh_proj``) writes each piece's blocks in place, in whole blocks: nothing is concatenated in registers."""
        V = self.sizes[self.vaxis]
        if V % Q8_BLOCK:
            raise Unsupported("q8 output needs its innermost axis in blocks of 32")
        name = self.plan.buffers[n.id]
        if self.k.contract is not None:
            # A GEMV epilogue: each program owns BLOCK_N outputs of the blocked axis, so with BLOCK_N a multiple of 32 it owns whole
            # blocks (the launch checks that). The value may not vary over an unrolled output axis: its blocks are written once.
            if n.axes != (ROWS, self.vaxis):
                raise Unsupported("a GEMV kernel writes q8 blocks of a [rows, blocked axis] value only")
            self.params[name] = n
            self.q8_tile = True
            val = self.emit(n.args[0], ctx)
            self.lines += [
                f"q_v = tl.where(mask_m[:, None] & mask_n[None, :], tl.broadcast_to({val}, (BLOCK_M, BLOCK_N)), 0.0)",
                f"q_v = tl.reshape(q_v, (BLOCK_M, BLOCK_N // {Q8_BLOCK}, {Q8_BLOCK}))",
                "q_amax = tl.max(tl.abs(q_v), axis=2)",
                "q_sum = tl.sum(q_v, axis=2)",
                "q_d = q_amax / 127.0",
                "q_q = tl.where(q_amax[:, :, None] == 0.0, 0.0, "
                "libdevice.round(q_v * libdevice.fast_dividef(1.0, q_d[:, :, None]))).to(tl.int8)",
                f"q_blk = pid * (BLOCK_N // {Q8_BLOCK}) + tl.arange(0, BLOCK_N // {Q8_BLOCK})",
                f"q_live = mask_m[:, None] & (q_blk[None, :] < {V // Q8_BLOCK})",
                f"q_base = p_{name} + offs_m[:, None] * s_{name} + q_blk[None, :] * {Q8_BLOCK_BYTES}",
                "tl.store(q_base.to(tl.pointer_type(tl.float16), bitcast=True), q_d.to(tl.float16), mask=q_live)",
                "tl.store((q_base + 2).to(tl.pointer_type(tl.float16), bitcast=True), q_sum.to(tl.float16), mask=q_live)",
                f"tl.store(q_base[:, :, None] + 4 + tl.arange(0, {Q8_BLOCK})[None, None, :], q_q, mask=q_live[:, :, None])",
            ]
            return
        self.params[name] = n
        blocks = [f"g_{a} * {int(self.stride(n, a)) // Q8_BLOCK}" for a in n.axes if a not in (ROWS, n.axes[-1])]
        if n.axes[-1] == self.vaxis:
            self._q8_blocks(name, self.emit(n.args[0], ctx), blocks, 0)
            return
        value, casts = n.args[0], []
        while value.op in ("cast", "permute"):  # rounding points and layouts: the q8 node's own axes fix the layout
            if value.op == "cast":
                casts.append(value.dtype)
            value = value.args[0]
        if value.op != "concat" or value.attr["axis"] != n.axes[-1] or any(a != self.vaxis for a in value.attr["part_axes"]):
            raise Unsupported("q8 output needs its innermost axis to be the program's axis, or a concat of such pieces")
        for j, part in enumerate(value.args):
            v = self.emit(part, ctx)
            for dtype in reversed(casts):  # the rounding points between the concat and the quantizer, innermost first
                if dtype != "f32":
                    t = self.new()
                    self.lines.append(f"{t} = {v}.to({_TL_DTYPES[dtype]}).to(tl.float32)")
                    v = t
            self._q8_blocks(name, v, blocks, j * V // Q8_BLOCK)

    def _q8_blocks(self, name: str, val: str, blocks: list[str], first_block: int) -> None:
        V = self.sizes[self.vaxis]
        offset = blocks + (["vb0"] if self.k.chunked else []) + ([str(first_block)] if first_block else []) + ["q_blk[None, :]"]
        self.lines += [
            f"q_v = tl.where(mask_m[:, None] & mask_v[None, :], tl.broadcast_to({val}, (BLOCK_M, BLOCK_K)), 0.0)",
            f"q_v = tl.reshape(q_v, (BLOCK_M, BLOCK_K // {Q8_BLOCK}, {Q8_BLOCK}))",
            "q_amax = tl.max(tl.abs(q_v), axis=2)",
            "q_sum = tl.sum(q_v, axis=2)",
            "q_d = q_amax / 127.0",
            "q_q = tl.where(q_amax[:, :, None] == 0.0, 0.0, "
            "libdevice.round(q_v * libdevice.fast_dividef(1.0, q_d[:, :, None]))).to(tl.int8)",
            f"q_blk = tl.arange(0, BLOCK_K // {Q8_BLOCK})",
            f"q_live = mask_m[:, None] & ({'vb0 + ' if self.k.chunked else ''}q_blk[None, :] < {(self.chunk_span if name in self.plan.q8_pad_written else V) // Q8_BLOCK})",
            f"q_base = p_{name} + offs_m[:, None] * s_{name} + ({' + '.join(offset)}) * {Q8_BLOCK_BYTES}",
            "tl.store(q_base.to(tl.pointer_type(tl.float16), bitcast=True), q_d.to(tl.float16), mask=q_live)",
            "tl.store((q_base + 2).to(tl.pointer_type(tl.float16), bitcast=True), q_sum.to(tl.float16), mask=q_live)",
            f"tl.store(q_base[:, :, None] + 4 + tl.arange(0, {Q8_BLOCK})[None, None, :], q_q, mask=q_live[:, :, None])",
        ]

    def store_all(self, n: Node, ctx: _Ctx) -> None:
        """Store ``n`` for every assignment of its small axes the program does not index (a top-k's k axis)."""
        free = tuple(a for a in n.axes if a not in ctx.index
                     and not (n.op == "q8" and a == n.axes[-1] and a != self.vaxis))
        if any(self.sizes[a] > MAX_STATIC for a in free):
            raise Unsupported(f"{n!r} has an axis this program neither indexes nor can unroll")
        for assign in self.assignments(free):
            self.store(n, ctx.bind(**{a: ("static", v) for a, v in assign.items()}), None, inner=False)

    def store(self, n: Node, ctx: _Ctx, extra: str | None, inner: bool) -> None:
        if n.op == "q8":
            return self.store_q8(n, ctx)
        if n.op == "scatter":
            x, index = n.args
            if self.k.contract is not None or self.tile_axis is not None:
                raise Unsupported("scatter outputs are written by plain row kernels")
            val = self.emit(x, ctx)
            idx = self.emit(index, ctx)
            row = ctx.index[ROWS]
            # the buffer row is the index; a negative index (a padded token) skips the row
            ctx = ctx.bind(**{ROWS: ("dyn", idx, f"({row[2]}) & ({idx} >= 0)")})
        else:
            val = self.emit(n, ctx)
        ptr, mask = self.address(n, ctx, "store")
        masks = [m for m in (mask, extra) if m]
        if self.k.contract is None:
            masks += [f"g_{a} == 0" for a in self.grid_axes if a not in n.axes]  # the programs that differ only in a then agree
        elif not any(ctx.index[a][0] == "dyn" for a in n.axes if a != ROWS):
            masks.append("pid == 0")  # a value every program computes alike: one program writes it
        m = f", mask={' & '.join(f'({x})' for x in masks)}" if masks else ""
        name = self.plan.buffers[n.id]
        if n.op == "scatter" and n.attr.get("accumulate") is not None:
            # Rows that share an index sum. Float atomics would make the result depend on which program got there first, so each
            # contribution is rounded to fixed point and added with integer atomics into a scratch accumulator laid out like the
            # state; the runtime adds the accumulator to the state once, in a second launch, and clears it.
            acc = f"{name}{ACC_SUFFIX}"
            self.params[acc] = n
            ptr = ptr.replace(f"p_{name}", f"p_{acc}", 1).replace(f"s_{name}", f"s_{acc}")
            bits = n.attr["accumulate"]
            self.put(f"tl.atomic_add({ptr}, libdevice.round(tl.broadcast_to({val}, (BLOCK_M, BLOCK_K)) * {float(1 << bits)!r})"
                     f".to(tl.{_accumulator_dtype(bits)[1]}){m})", inner)
            return
        self.put(f"tl.store({ptr}, {val}.to(p_{name}.dtype.element_ty){m})", inner)

    # -- loops -----------------------------------------------------------------------------------------------------------

    def begin_loop(self, axis: str) -> None:
        self.loop_axis, self.inner_lines, self.inner_memo, self.pending_outer = axis, [], {}, []

    def end_loop(self, header: list[str]) -> None:
        self.lines.extend(self.pending_outer)
        self.lines.extend(header)
        self.lines.extend("    " + ln for ln in self.inner_lines)
        self.loop_axis, self.inner_lines, self.inner_memo, self.pending_outer = None, None, None, []

    def k_loop_header(self, split: bool = False) -> list[str]:
        K = self.ksize
        if split:  # this program's whole BLOCK_K chunks of the K loop
            span = f"tl.cdiv(tl.cdiv({K}, BLOCK_K), {self.ksplit}) * BLOCK_K"
            return [f"for k0 in range(split_id * {span}, tl.minimum((split_id + 1) * {span}, {K}), BLOCK_K):",
                    "    offs_k = k0 + tl.arange(0, BLOCK_K)",
                    f"    mask_k = offs_k < {K}"]
        return [f"for k0 in range(0, {K}, BLOCK_K):",
                "    offs_k = k0 + tl.arange(0, BLOCK_K)",
                f"    mask_k = offs_k < {K}"]

    def assignments(self, axes: tuple[str, ...]) -> list[dict[str, int]]:
        return [dict(zip(axes, vals)) for vals in itertools.product(*(range(self.sizes[a]) for a in axes))]

    # -- the kernel ------------------------------------------------------------------------------------------------------

    def signature(self, name: str) -> tuple[str, list[str]]:
        params = sorted(self.params)
        strides = [f"s_{p}" for p in params if ROWS in self.params[p].axes]
        sig = [f"p_{p}" for p in params] + strides + ["M", "BLOCK_M: tl.constexpr", "BLOCK_N: tl.constexpr",
                                                       "BLOCK_K: tl.constexpr"]
        body = "\n".join("    " + ln for ln in self.lines)
        return f"@triton.jit\ndef {name}({', '.join(sig)}):\n{body}\n", params

    def write_rows(self, name: str) -> tuple[str, list[str]]:
        """One program per assignment of the non-row axes, the row axis whole in one tile of ``BLOCK_K`` lanes."""
        k = self.k
        by_id = {n.id: n for n in self.g.live()}
        nodes = [by_id[i] for i in sorted(k.prologue | k.epilogue | k.remat)]
        V = self.sizes[self.vaxis]
        unrolled = {n.attr["axis"] for n in nodes if n.op == "reduce" and n.attr["axis"] != self.vaxis}
        unrolled |= {n.attr["new_axis"] for n in nodes if n.op == "topk" and n.attr["new_axis"]}
        # Intermediate axes can be replaced by slices; only stored coordinates
        # belong in the grid. Slice emitters reconstruct their source offsets.
        grid_axes = set()
        for n in k.stores:
            axes = n.axes
            if n.op == "q8" and axes[-1] != self.vaxis:
                value = n.args[0]
                while value.op in ("cast", "permute"):
                    value = value.args[0]
                if (value.op == "concat" and value.attr["axis"] == axes[-1]
                        and all(a == self.vaxis for a in value.attr["part_axes"])):
                    # Packed concat pieces are written by store_q8 at fixed block
                    # offsets; the virtual concat axis must not multiply the grid.
                    axes = axes[:-1]
            grid_axes.update(a for a in axes if a not in (ROWS, self.vaxis))
        grid = sorted(grid_axes - unrolled)
        loads = {a for n in nodes for a in n.args if a.id in self.plan.buffers and not k.computes(a)}
        # Tile contiguous columns when the reduction walks strided rows. Requiring
        # every store to retain that axis avoids duplicate writes to scalar outputs.
        candidates = [a for a in grid if all(a in n.axes for n in k.stores)
                      and any(n.axes[-1] == a and self.vaxis in n.axes for n in loads)]
        if not k.chunked and candidates and not any(n.op == "q8" for n in k.stores):
            self.tile_axis = max(candidates, key=lambda a: self.sizes[a])
            grid.remove(self.tile_axis)
        self.grid_axes = tuple(grid)
        self.lines += ["pid = tl.program_id(0)", "offs_m = tl.program_id(1) * BLOCK_M + tl.arange(0, BLOCK_M)", "mask_m = offs_m < M"]
        rest = "pid"
        if k.chunked:  # the innermost program index walks the axis in BLOCK_K tiles
            # A q8 row is padded to a multiple of 512 values and the pad must read zero. When the row is exactly this kernel's
            # tiled axis, its programs walk the padded length and write those blocks (values past the axis are masked to zero, which
            # quantizes to zero blocks), so the output needs no zero fill, which is a launch of its own.
            padded = q8_1_row_bytes(V) // Q8_BLOCK_BYTES * Q8_BLOCK
            pads = [self.plan.buffers[n.id] for n in k.stores if n.op == "q8" and n.axes == (ROWS, self.vaxis)] if padded != V else []
            self.plan.q8_pad_written.update(pads)
            span = self.chunk_span = padded if pads else V
            self.lines += [f"chunk = pid % tl.cdiv({span}, BLOCK_K)", f"rest_v = pid // tl.cdiv({span}, BLOCK_K)",
                           "offs_v = chunk * BLOCK_K + tl.arange(0, BLOCK_K)", f"vb0 = chunk * (BLOCK_K // {Q8_BLOCK})"]
            rest = "rest_v"
        else:
            self.lines.append("offs_v = tl.arange(0, BLOCK_K)")
        self.lines.append(f"mask_v = offs_v < {V}")
        if self.tile_axis is not None:
            N = self.sizes[self.tile_axis]
            self.lines += [f"offs_n = (pid % tl.cdiv({N}, BLOCK_N)) * BLOCK_N + tl.arange(0, BLOCK_N)",
                           f"mask_n = offs_n < {N}", f"rest_n = pid // tl.cdiv({N}, BLOCK_N)"]
            rest = "rest_n"
            index = {ROWS: ("dyn", "offs_m[:, None, None]", "mask_m[:, None, None]"),
                     self.vaxis: ("dyn", "offs_v[None, None, :]", "mask_v[None, None, :]"),
                     self.tile_axis: ("dyn", "offs_n[None, :, None]", "mask_n[None, :, None]")}
        else:
            index = {ROWS: ("dyn", "offs_m[:, None]", "mask_m[:, None]"), self.vaxis: ("dyn", "offs_v[None, :]", "mask_v[None, :]")}
        self.vbase = index[self.vaxis]
        # Horizontal fusion: stores over different grid axes (q over its heads, k over its own) are independent regions; give each
        # its own span of program ids in one launch, instead of a grid over the product of their axes.
        groups: dict[tuple, list[Node]] = {}
        for n in k.stores:
            groups.setdefault(tuple(a for a in grid if a in n.axes), []).append(n)
        if len(groups) > 1 and not k.chunked and self.tile_axis is None:
            start = 0
            for axes, stores in groups.items():
                count = math.prod(self.sizes[a] for a in axes)
                outer, self.lines = self.lines, []
                self.outer_memo, self.grid_axes = {}, axes
                local, gindex = f"(pid - {start})", dict(index)
                for a in reversed(axes):
                    self.lines.append(f"g_{a} = {local} % {self.sizes[a]}")
                    self.lines.append(f"rest_{a} = {local} // {self.sizes[a]}")
                    local = f"rest_{a}"
                    gindex[a] = ("dyn", f"g_{a}", None)
                self.segment += 1
                for n in stores:
                    self.store_all(n, _Ctx(gindex))
                body, self.lines = self.lines, outer
                self.lines.append(f"if (pid >= {start}) & (pid < {start + count}):")
                self.lines += ["    " + ln for ln in body]
                start += count
            self.grid_axes, self.programs = tuple(grid), start
            return self.signature(name)
        for a in reversed(grid):  # the last grid axis varies fastest
            self.lines.append(f"g_{a} = {rest} % {self.sizes[a]}")
            self.lines.append(f"rest_{a} = {rest} // {self.sizes[a]}")
            rest = f"rest_{a}"
            index[a] = ("dyn", f"g_{a}", None)
        ctx = _Ctx(index)
        self.programs = math.prod(self.sizes[a] for a in grid)
        for n in k.stores:
            self.store_all(n, ctx)
        return self.signature(name)

    def write(self, name: str) -> tuple[str, list[str]]:
        if self.k.contract is None:
            return self.write_rows(name)
        k, g = self.k, self.g
        by_id = {n.id: n for n in g.live()}
        nodes = [by_id[i] for i in sorted(k.prologue | k.epilogue | k.remat)]
        base = _Ctx({ROWS: ("dyn", "offs_m[:, None]", "mask_m[:, None]")})
        kdyn = ("dyn", "offs_k[None, :]", "mask_k[None, :]")
        N = self.sizes[self.vaxis]
        self.lines += ["pid = tl.program_id(0)", "nprog = tl.num_programs(0)"]
        if self.ksplit:  # programs = output tiles x splits; each split sums its own slice of the K loop
            self.lines += [f"split_id = pid // tl.cdiv({N}, BLOCK_N)", f"pid = pid % tl.cdiv({N}, BLOCK_N)"]
            base = base.bind(**{SPLIT_AXIS: ("dyn", "split_id", None)})
        self.lines += ["offs_m = tl.arange(0, BLOCK_M)", "mask_m = offs_m < M",
                       "offs_n = pid * BLOCK_N + tl.arange(0, BLOCK_N)", f"mask_n = offs_n < {N}"]
        vec_stores = [n for n in k.stores if n.id in k.prologue and self.kaxis in n.axes]
        flat_stores = [n for n in k.stores if n.id in k.prologue and self.kaxis not in n.axes]
        if self.ksplit and (vec_stores or flat_stores):
            raise Unsupported("a split contraction does not store its prologue")
        stored: set[tuple] = set()
        nchunks = f"tl.cdiv({self.ksize}, BLOCK_K)"

        def owner_mask(assign: dict[str, int]) -> str:
            lin = 0
            for a in self.kstatic:  # chunk number across every pass of the contraction, spread over the programs
                lin = lin * self.sizes[a] + assign.get(a, 0)
            return f"((({lin} * {nchunks}) + k0 // BLOCK_K) % nprog == pid)"

        def store_vec(assign: dict[str, int], ctx: _Ctx) -> None:
            for n in vec_stores:
                st = tuple(a for a in self.kstatic if a in n.axes)
                key = (n.id, tuple(assign[a] for a in st))
                if key in stored or not all(a in assign for a in st):
                    continue
                stored.add(key)
                self.store(n, ctx, owner_mask(assign), inner=True)

        # pre-pass: statistics over the looped axis, one loop per assignment of the static contraction axes they depend on
        prepass = [n for n in nodes if n.op == "reduce" and n.id in k.prologue and n.attr["axis"] == self.kaxis]
        for n in prepass:
            if any(_reaches(n.args[0], {p.id for p in prepass}) for p in prepass):
                raise Unsupported("a statistic that depends on another statistic over the same axis")
        groups: dict[tuple, list[Node]] = {}
        for n in prepass:
            st = tuple(a for a in self.kstatic if a in n.axes)
            for assign in self.assignments(st):
                groups.setdefault(tuple(sorted(assign.items())), []).append(n)
        for key, reds in groups.items():
            assign = dict(key)
            ctx = base.bind(**{a: ("static", v) for a, v in assign.items()})
            accs = []
            for n in reds:
                acc = self.new("stat")
                initial = "tl.full((BLOCK_M,), float('-inf'), tl.float32)" if n.attr["kind"] == "max" else "tl.zeros((BLOCK_M,), dtype=tl.float32)"
                self.lines.append(f"{acc} = {initial}")
                accs.append((n, acc))
            self.begin_loop(self.kaxis)
            lctx = ctx.bind(**{self.kaxis: kdyn})
            for n, acc in accs:
                v = self.emit(n.args[0], lctx)
                if n.attr["kind"] == "max":
                    self.inner_lines.append(f"{acc} = tl.maximum({acc}, tl.max(tl.where(mask_m[:, None] & mask_k[None, :], "
                                            f"tl.broadcast_to({v}, (BLOCK_M, BLOCK_K)), float('-inf')), axis=1), "
                                            "propagate_nan=tl.PropagateNan.ALL)")
                else:
                    self.inner_lines.append(f"{acc} += tl.sum(tl.where(mask_m[:, None] & mask_k[None, :], "
                                            f"tl.broadcast_to({v}, (BLOCK_M, BLOCK_K)), 0.0), axis=1)")
            store_vec(assign, lctx)
            self.end_loop(self.k_loop_header())
            for n, acc in accs:
                if n.attr["kind"] == "mean":
                    self.lines.append(f"{acc} = {acc} / {self.sizes[self.kaxis]}.0")
                self.prepass_acc[(n.id, ctx.sig(n.axes))] = acc
        for n in flat_stores:
            st = tuple(a for a in n.axes if a != ROWS)
            for assign in self.assignments(st):
                self.store(n, base.bind(**{a: ("static", v) for a, v in assign.items()}), None, inner=False)

        # the contraction
        out_assigns = self.assignments(self.vstatic)
        for oa in out_assigns:
            self.lines.append(f"{self.acc_name(oa)} = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)")
        w = self.w
        for assign in self.assignments(self.kstatic):
            ctx = base.bind(**self.pinned, **{a: ("static", v) for a, v in assign.items()})
            self.begin_loop(self.kaxis)
            lctx = ctx.bind(**{self.kaxis: kdyn})
            xv = self.emit(self.x, lctx)
            xt = self.new("x")
            self.inner_lines.append(f"{xt} = tl.where(mask_m[:, None] & mask_k[None, :], "
                                    f"tl.broadcast_to({xv}, (BLOCK_M, BLOCK_K)), 0.0)")
            for oa in out_assigns:
                wctx = _Ctx({**self.pinned, **{a: ("static", v) for a, v in {**assign, **oa}.items()},
                             self.vaxis: ("dyn", "offs_n[:, None]", "mask_n[:, None]"), self.kaxis: kdyn})
                ptr, mask = self.address(w, wctx)
                wt = self.new("w")
                if w.dtype in WEIGHT_BYTES:
                    # ggml Q8_0: blocks of 32 values along the innermost axis, each an fp16 scale then 32 int8, so a weight's flat
                    # element index e sits at byte (e // 32) * 34 + 2 + e % 32 and its scale at (e // 32) * 34
                    e = ptr[len(f"p_{self.plan.buffers[w.id]}"):].lstrip(" +") or "0"
                    weight_base = f"p_{self.plan.buffers[w.id]}"
                    self.inner_lines.append(f"{wt}_e = {e}")
                    block = f"{weight_base} + ({wt}_e // 32) * {WEIGHT_BYTES[w.dtype]}"
                    if w.dtype == "q8_0":
                        self.inner_lines.append(f"{wt}_q = tl.load(({block} + 2 + {wt}_e % 32)"
                                                f".to(tl.pointer_type(tl.int8), bitcast=True), mask={mask}, other=0)")
                    else:
                        affine = w.dtype.endswith("_1")
                        five = w.dtype.startswith("q5")
                        header = 4 if affine else 2
                        self.inner_lines.append(f"{wt}_bits = tl.load({block} + {header + (4 if five else 0)} + {wt}_e % 16, mask={mask}, other=0)")
                        self.inner_lines.append(f"{wt}_q = (({wt}_bits >> (({wt}_e % 32 // 16) * 4)) & 15).to(tl.int32)"
                                                + (" - 8" if w.dtype == "q4_0" else ""))
                        if w.dtype == "iq4_nl":
                            packed = [sum((v & 255) << (8 * j) for j, v in enumerate(IQ4_NL_VALUES[i:i+4])) for i in range(0, 16, 4)]
                            lookup = f"tl.full((), {packed[-1]}, tl.uint32)"
                            for group in range(2, -1, -1):
                                lookup = f"tl.where({wt}_q < {(group + 1) * 4}, tl.full((), {packed[group]}, tl.uint32), {lookup})"
                            self.inner_lines.append(f"{wt}_table = {lookup}")
                            self.inner_lines.append(f"{wt}_q = ({wt}_table >> (({wt}_q & 3) * 8).to(tl.uint32)).to(tl.int8).to(tl.int32)")
                        if five:
                            self.inner_lines.append(f"{wt}_hi = tl.load({block} + {header} + ({wt}_e % 32 // 8), mask={mask}, other=0)")
                            self.inner_lines.append(f"{wt}_q = ({wt}_q | ((({wt}_hi >> ({wt}_e % 8)) & 1).to(tl.int32) << 4))"
                                                    + (" - 16" if not affine else ""))
                    self.inner_lines.append(f"{wt}_d = tl.load(({block})"
                                            f".to(tl.pointer_type(tl.float16), bitcast=True), mask={mask}, other=0.0)")
                    self.inner_lines.append(f"{wt} = {wt}_q.to(tl.float32) * {wt}_d.to(tl.float32)")
                    if w.dtype.endswith("_1"):
                        self.inner_lines.append(f"{wt}_m = tl.load(({block} + 2)"
                                                f".to(tl.pointer_type(tl.float16), bitcast=True), mask={mask}, other=0.0)")
                        self.inner_lines.append(f"{wt} = {wt} + {wt}_m.to(tl.float32)")
                else:
                    self.inner_lines.append(f"{wt} = tl.load({ptr}, mask={mask}, other=0.0).to(tl.float32)")
                self.inner_lines.append(f"{self.acc_name(oa)} += tl.sum({xt}[:, None, :] * {wt}[None, :, :], axis=2)")
            store_vec(assign, lctx)
            self.end_loop(self.k_loop_header(split=bool(self.ksplit)))
        missing = [n for n in vec_stores if not any(s[0] == n.id for s in stored)]
        if missing:
            raise Unsupported(f"prologue outputs {missing} were never written")

        # epilogue
        self.outer_memo = {}
        ectx = base.bind(**{self.vaxis: ("dyn", "offs_n[None, :]", "mask_n[None, :]")})
        for n in nodes:  # windows of the blocked axis that the epilogue writes under their own axis
            if n.op == "slice" and n.attr["axis"] == self.vaxis and n.id not in k.prologue:
                st, sp = n.attr["start"], n.attr["stop"]
                bound = ("dyn", f"offs_n[None, :] - {st}", f"mask_n[None, :] & (offs_n[None, :] >= {st}) & (offs_n[None, :] < {sp})")
                na = n.attr["new_axis"]
                if na in ectx.index and ectx.index[na] != bound:
                    raise Unsupported(f"two windows of {self.vaxis} are both named {na}")
                ectx = ectx.bind(**{na: bound})
                self.epilogue_windows.add(na)
        for n in k.stores:
            if n.id in k.prologue:
                continue
            st = tuple(a for a in self.vstatic if a in n.axes)
            for oa in self.assignments(st):
                self.store(n, ectx.bind(**{a: ("static", v) for a, v in oa.items()}), None, inner=False)

        return self.signature(name)


def _reaches(n: Node, targets: set[int]) -> bool:
    if n.id in targets:
        return True
    return any(_reaches(a, targets) for a in n.args)


# ------------------------------------------------------------------------------------------------------------------------------
# runtime


@dataclass
class KernelConfig:
    block_n: int = 4
    block_k: int = 1024
    num_warps: int = 4
    block_m: int | None = None


@dataclass
class _Built:
    fn: object
    params: list[str]
    strided: list[str]
    n_size: int  # blocked output size, or the program count of a row kernel
    row_block: int | None = None  # a row kernel's fixed tile
    chunk_size: int | None = None  # a chunked row kernel's axis size: programs = n_size * cdiv(chunk_size, block_k)
    k_size: int | None = None  # a contraction kernel's K loop length
    outer_size: int | None = None  # a row reduction tiled over a contiguous, non-reduced axis
    n_multiple: int = 1  # a contraction kernel's output tile must be a multiple of this (32 when it writes q8 blocks)
    k_split: int = 1  # a split-K contraction's partial sums: programs = output tiles x k_split


class CompiledGraph:
    """Generated kernels for one graph; call with tensors by name and get the outputs by name."""

    def __init__(self, plan: Plan, source: str, built: list[_Built], key: str = "", legacy_key: str | None = None):
        self.plan, self.source, self.built, self.key = plan, source, built, key
        # The key this graph had before the default row schedule became part of its identity. A tuning recorded under it still
        # applies where it names its row tiles explicitly (tune.entry): only an implicit tile meant something else then.
        self.legacy_key = legacy_key
        g = plan.graph
        self._nodes = {n.id: n for n in g.live()}
        self._by_buffer = {name: self._nodes[i] for i, name in plan.buffers.items()}
        self.output_names = list(g.outputs)
        self._accumulators: dict[tuple, torch.Tensor] = {}  # per state shape: the INT32 scratch of an accumulating scatter
        self._buffer_meta = {name: (self.numel(n), ROWS in n.axes, n.op == "scatter")
                             for name, n in self._by_buffer.items()}
        self._required = tuple(n.attr["name"] for n in self._nodes.values() if n.op in ("input", "scatter"))
        self._accumulating = {plan.buffers[n.id]: n for n in self._nodes.values()
                              if n.op == "scatter" and n.attr.get("accumulate") is not None}
        self._allocations = tuple((name, self.numel(n), _TORCH_DTYPES[n.dtype],
                                   n.op == "q8" and name not in plan.q8_pad_written
                                   and self.numel(n) != self.numel(n.args[0]) // Q8_BLOCK * Q8_BLOCK_BYTES)
                                  for name, n in self._by_buffer.items() if n.op not in ("input", "scatter"))
        default = KernelConfig()
        self._default_configs = tuple((default.block_n, default.block_k, default.num_warps, default.block_m) for _ in built)
        self._launches = {}

    def split(self, splits: int) -> "CompiledGraph":
        """The same graph and compile options with its deep contractions split ``splits`` ways (``Unsupported`` if none is deep)."""
        return compile_graph(self.source_graph, **self.options, split_k=splits)

    def numel(self, n: Node) -> int:
        k = math.prod(self.plan.graph.sizes[a] for a in n.axes if a != ROWS)
        if n.dtype in WEIGHT_BYTES:
            return k // 32 * WEIGHT_BYTES[n.dtype]
        return q8_1_row_bytes(k) if n.op == "q8" else k

    @staticmethod
    def _overlap(a: torch.Tensor, b: torch.Tensor) -> bool:
        """Whether two tensors share an element. Exact for row-strided 2-D views with one row stride (column windows of one buffer,
        such as q and k inside a qkv projection); otherwise their byte spans are compared, which may report a false overlap."""
        if not a.numel() or not b.numel() or a.untyped_storage().data_ptr() != b.untyped_storage().data_ptr():
            return False
        base = a.untyped_storage().data_ptr()

        def span(t):
            lo = t.data_ptr() - base
            return lo, lo + (sum((d - 1) * st for d, st in zip(t.shape, t.stride())) + 1) * t.element_size()

        (alo, ahi), (blo, bhi) = span(a), span(b)
        if not (alo < bhi and blo < ahi):
            return False
        if a.dim() == b.dim() == 2 and a.stride(1) == b.stride(1) == 1 and a.shape[0] > 1 and b.shape[0] > 1:
            ra, rb = a.stride(0) * a.element_size(), b.stride(0) * b.element_size()
            wa, wb = a.shape[1] * a.element_size(), b.shape[1] * b.element_size()
            if ra == rb and alo % ra + wa <= ra and blo % rb + wb <= rb:
                rows_a, rows_b = (alo // ra, alo // ra + a.shape[0]), (blo // rb, blo // rb + b.shape[0])
                cols_a, cols_b = (alo % ra, alo % ra + wa), (blo % rb, blo % rb + wb)
                return rows_a[0] < rows_b[1] and rows_b[0] < rows_a[1] and cols_a[0] < cols_b[1] and cols_b[0] < cols_a[1]
        return True

    def _check_aliases(self, tensors: dict[str, torch.Tensor]) -> None:
        """An output the caller supplies may share memory with an input only where compile_graph(inplace=...) verified it."""
        outputs = set(self.output_names)
        for out in outputs & tensors.keys():
            for name, t in tensors.items():
                if name != out and name not in outputs and self.plan.inplace.get(out) != name and self._overlap(tensors[out], t):
                    raise ValueError(f"output {out!r} overlaps input {name!r}; compile with inplace={{{out!r}: {name!r}}} if that is intended")

    def __call__(self, tensors: dict[str, torch.Tensor], configs: list[KernelConfig] | None = None) -> dict[str, torch.Tensor]:
        rows = None
        tensors = dict(tensors)
        for name, t in tensors.items():
            count, row_axis, scatter = self._buffer_meta[name]
            if row_axis and t.dim() == 1 and count == 1:  # one value per row, such as a position
                t = tensors[name] = t.view(-1, 1)
            if scatter:  # the caller's cache or state: any number of rows, contiguous within a row
                assert t.dim() == 2 and t.shape[1] == count and t.stride(1) == 1, name
            elif row_axis:
                rows = t.shape[0] if rows is None else rows
                assert t.dim() == 2 and t.shape == (rows, count) and t.stride(1) == 1, name
            else:
                assert t.is_contiguous() and t.numel() == count, name
        assert rows is not None, "no input with a row axis"
        missing = [name for name in self._required if name not in tensors]
        assert not missing, f"inputs or scatter buffers not given: {missing}"
        if any(name in tensors for name in self.output_names):
            self._check_aliases(tensors)
        bufs = tensors
        device = next(iter(tensors.values())).device
        for name in self._accumulating:  # kept between calls: the finishing launch leaves it zero, so no fill per call
            state = tensors[name]
            key = (name, state.device, tuple(state.shape))
            if key not in self._accumulators:
                self._accumulators[key] = torch.zeros(state.shape, dtype=_accumulator_dtype(self._accumulating[name].attr["accumulate"])[0],
                                                      device=state.device)
            bufs[name + ACC_SUFFIX] = self._accumulators[key]
        for name, count, dtype, padded in self._allocations:
            if name not in bufs:
                # a q8 row padded past its values must read zero there; an exact fit needs no fill
                alloc = torch.zeros if padded else torch.empty
                bufs[name] = alloc((rows, count), dtype=dtype, device=device)
        key = rows, tuple((c.block_n, c.block_k, c.num_warps, c.block_m) for c in configs) if configs else self._default_configs
        launches = self._launches.get(key)
        if launches is None:
            launches = self._prepare_launches(*key)
            if len(self._launches) >= 64:
                self._launches.clear()
            self._launches[key] = launches
        for launch, params, strided, options in launches:
            args = [bufs[p] for p in params] + [bufs[p].stride(0) for p in strided]
            launch(*args, rows, **options)
        for name, n in self._accumulating.items():
            _accumulate_finish(bufs[name], bufs[name + ACC_SUFFIX], n.attr["accumulate"])
        return {name: bufs[name] for name in self.output_names}

    def _prepare_launches(self, rows, configs):
        """Cache shape/configuration arithmetic and launch wrappers, never tensors or streams."""
        assert len(configs) == len(self.built), "one configuration per generated kernel is required"
        launches = []
        full_block_m = max(1, 1 << (rows - 1).bit_length())
        for b, values in zip(self.built, configs):
            cfg = KernelConfig(*values)
            if cfg.block_m is not None:
                block_m = cfg.block_m
            elif b.row_block is not None:
                # Whole-row reductions already fill a tile; separate CTAs expose independent rows.
                block_m = 1
            elif b.chunk_size is not None:
                block_m = max(1, min(full_block_m, 16, (1 << 14) // max(cfg.block_k, 1)))
            else:
                block_m = full_block_m
            assert block_m > 0 and block_m & (block_m - 1) == 0, "row tile must be a positive power of two"
            row_groups = triton_cdiv(rows, block_m)
            options = dict(BLOCK_M=block_m, BLOCK_N=1, BLOCK_K=cfg.block_k, num_warps=cfg.num_warps)
            if b.chunk_size is not None:
                assert cfg.block_k % Q8_BLOCK == 0, "a tiled row kernel's block is a multiple of 32"
                grid = (b.n_size * triton_cdiv(b.chunk_size, cfg.block_k), row_groups)
            elif b.row_block is not None:
                block_n = cfg.block_n if b.outer_size is not None else 1
                assert block_n > 0 and block_n & (block_n - 1) == 0, "column tile must be a positive power of two"
                programs = b.n_size * (triton_cdiv(b.outer_size, block_n) if b.outer_size is not None else 1)
                grid = (programs, row_groups)
                options.update(BLOCK_N=block_n, BLOCK_K=b.row_block)
            else:
                assert cfg.block_m is None, "explicit row tiling currently applies to row kernels"
                assert cfg.block_n % b.n_multiple == 0, f"this kernel writes q8 blocks: its output tile must be a multiple of {b.n_multiple}"
                grid = (triton_cdiv(b.n_size, cfg.block_n) * b.k_split,)
                options["BLOCK_N"] = cfg.block_n
            launches.append((b.fn[grid], b.params, b.strided, options))
        return launches


ACC_SUFFIX = "__acc"


def _accumulator_dtype(bits: int) -> tuple[torch.dtype, str]:
    return (torch.int32, "int32") if bits <= 24 else (torch.int64, "int64")

_finish_kernel = None


def _accumulate_finish(state: torch.Tensor, acc: torch.Tensor, bits: int) -> None:
    """``state += acc / 2**bits``, then ``acc = 0``: the single float add of an accumulating scatter.

    The clear is its own launch on purpose. Storing zeros back into ``acc`` inside the kernel that loaded it gave wrong, run-to-run
    varying sums on Triton 3.8 / gfx1030 whenever a thread held more than one element (BLOCK above 64 * num_warps)."""
    global _finish_kernel
    if _finish_kernel is None:
        import triton
        import triton.language as tl

        @triton.jit
        def kernel(state_ptr, acc_ptr, s_state, W, INV: tl.constexpr, BLOCK: tl.constexpr):
            row = tl.program_id(0).to(tl.int64)
            offs = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
            mask = offs < W
            total = tl.load(acc_ptr + row * W + offs, mask=mask, other=0)
            value = tl.load(state_ptr + row * s_state + offs, mask=mask, other=0.0).to(tl.float64) + total.to(tl.float64) * INV
            tl.store(state_ptr + row * s_state + offs, value.to(state_ptr.dtype.element_ty), mask=mask)

        _finish_kernel = kernel
    rows, width = state.shape
    block = min(1024, max(32, 1 << (width - 1).bit_length()))
    _finish_kernel[(rows, triton_cdiv(width, block))](state, acc, state.stride(0), width, INV=1.0 / (1 << bits), BLOCK=block, num_warps=4)
    acc.zero_()


def triton_cdiv(a: int, b: int) -> int:
    return -(-a // b)


_cache: dict[str, CompiledGraph] = {}


def _check_inplace(plan: Plan, writers: list) -> None:
    """Each declared ``output -> input`` must be safe in place: only row kernels touch them, every program reads exactly the rows and
    outer coordinates it writes (its own lanes of the whole axis may shift), and in program order every read comes before the first
    write. No kernel may read the input after the kernel that writes the output."""
    nodes = {n.id: n for n in plan.graph.live()}
    by_name = {name: nodes[i] for i, name in plan.buffers.items()}
    for out, inp in plan.inplace.items():
        if out not in plan.graph.outputs or by_name.get(inp) is None or by_name[inp].op != "input":
            raise Unsupported(f"inplace {out!r} -> {inp!r} must map a graph output onto a graph input")
        o, i = by_name[out], by_name[inp]
        if o.op not in ("pw", "cast", "concat", "permute", "slice", "gather", "reduce", "topk") or o.axes != i.axes or o.dtype != i.dtype:
            raise Unsupported(f"inplace {out!r} -> {inp!r} needs the same axes and dtype, written as plain values")
        written_in = None
        for idx, w in enumerate(writers):
            loads = [a for a in w.accesses if a[0] == "load" and a[1] == inp]
            stores = [a for a in w.accesses if a[0] == "store" and a[1] == out]
            if (loads or stores) and w.k.contract is not None:
                raise Unsupported("in place is verified for row kernels only")
            if loads and written_in is not None:
                raise Unsupported(f"kernel {idx} reads {inp!r} after kernel {written_in} overwrote it")
            if stores:
                written_in = idx
            exact = w.k.chunked or w.tile_axis is not None  # the whole axis is split across programs: lanes must match too
            for st in stores:
                for ld in loads:
                    if ld[4] != st[4]:
                        raise Unsupported(f"{inp!r} is read by another program region than the one writing {out!r}")
                    for a in i.axes:
                        if (a != w.vaxis or exact) and ld[2].get(a) != st[2].get(a):
                            raise Unsupported(f"in place {out!r} -> {inp!r}: a program reads {a} coordinates it does not write")
                    if ld[3] > st[3]:
                        raise Unsupported(f"in place {out!r} -> {inp!r}: {inp!r} is read after the write")


def compile_graph(g: Graph, split_stats: bool = False, inplace: dict[str, str] | None = None, *, split_prologue: bool = False,
                  split_k: int | None = None) -> CompiledGraph:
    """``inplace``: outputs the caller will pass the given input's own buffer for; each is verified safe or ``Unsupported`` is raised.
    ``split_k``: deep contractions as that many partial sums (``Graph.with_split_k``); ``CompiledGraph.split(k)`` builds the same."""
    options = dict(split_stats=split_stats, inplace=inplace, split_prologue=split_prologue)
    source_graph = g
    if split_k:
        g = g.with_split_k(split_k)
        if not any(n.attr.get("split") for n in g.live()):
            raise Unsupported("no contraction is deep enough to split")
    plan = partition(g, split_stats, split_prologue)
    plan.inplace = dict(inplace or {})
    parts = ["import triton", "import triton.language as tl", "from triton.language.extra import libdevice", ""]
    metas = []
    writers = []
    for k in plan.kernels:
        writer = _KernelWriter(plan, k)
        src, params = writer.write(f"fused_k{k.index}")
        writers.append(writer)
        parts.append(src)
        strided = [p for p in params if ROWS in writer.params[p].axes]
        if k.contract is None:
            programs = writer.programs
            if k.chunked:
                metas.append((params, strided, programs, None, writer.chunk_span))
            else:
                outer = g.sizes[writer.tile_axis] if writer.tile_axis is not None else None
                metas.append((params, strided, programs, 1 << (g.sizes[writer.vaxis] - 1).bit_length(), None, None, outer))
        else:
            metas.append((params, strided, g.sizes[writer.vaxis], None, None, writer.ksize, None, Q8_BLOCK if writer.q8_tile else 1,
                          writer.ksplit or 1))
    _check_inplace(plan, writers)
    source = "\n".join(parts)
    digest = hashlib.sha256(source.encode()).hexdigest()[:16]
    # two graphs can share source but not buffer dtypes (a materialized slice keeps its input's dtype without a cast)
    policy = "independent-row-default-v1" if any(k.contract is None and not k.chunked for k in plan.kernels) else ""
    identity = source + g.dump() + repr(sorted(plan.buffers.items())) + repr(sorted(plan.inplace.items()))
    key = hashlib.sha256((identity + policy).encode()).hexdigest()
    legacy_key = hashlib.sha256(identity.encode()).hexdigest()[:24] if policy else None
    # the dump leaves out axis sizes, so two graphs that differ only in an input's width (which the source need not mention) share
    # the key; the in-process cache tells them apart, while ``key`` (the tuning table's) stays as it was
    memo = key + repr(sorted(g.sizes.items()))
    if memo in _cache:
        return _cache[memo]
    cache_dir = Path(os.environ.get("FT_FUSION_CACHE", tempfile.gettempdir())) / "ft_fusion"
    cache_dir.mkdir(parents=True, exist_ok=True)
    path = cache_dir / f"graph_{digest}.py"
    if not path.exists():
        tmp = path.with_suffix(f".{os.getpid()}.tmp")
        tmp.write_text(source)
        os.replace(tmp, path)
    spec = importlib.util.spec_from_file_location(f"ft_fusion_{digest}", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    built = [_Built(getattr(module, f"fused_k{k.index}"), *meta) for k, meta in zip(plan.kernels, metas)]
    compiled = _cache[memo] = CompiledGraph(plan, source, built, key[:24], legacy_key)
    compiled.source_graph, compiled.options, compiled.split_k = source_graph, options, split_k
    return compiled


def compile_variants(g: Graph, *, native: bool = False) -> dict:
    """Build offline backend candidates for the existing measured variant selector."""
    variants = {"triton": compile_graph(g)}
    if native:
        from .hip import compile_hip

        try:
            variants["hip"] = compile_hip(g)
        except Unsupported:
            pass
    return variants


__all__ = ["CompiledGraph", "KernelConfig", "Plan", "Unsupported", "compile_graph", "compile_variants", "partition", "q8_1_row_bytes"]
