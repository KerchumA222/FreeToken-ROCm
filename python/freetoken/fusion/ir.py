"""A small tensor-expression graph for decode-sized fusions.

Every value carries named axes instead of a shape. ``m`` is the row axis (tokens, at most a few at decode); every other axis has a fixed
size declared on the graph. An input's axes are also its memory layout (row-major in the listed order, ``m`` taking a runtime stride), so a
weight ``[336, 10240]`` that is "336 outputs by 4 streams of 2560" is declared with axes ``("j", "s", "h")``.

Ops:

- ``input`` / ``const``: leaves.
- ``pw``: elementwise ``add sub mul div minimum maximum neg sigmoid silu rsqrt exp gelu gelu_tanh tanh sqrt abs log``; arguments
  broadcast by axis name.
- ``cast``: a rounding point, the value the unfused path stores in a narrower dtype and reloads. Fusion keeps it (it rounds in registers).
- ``reduce``: ``sum``, ``mean`` or ``max`` over one axis.
- ``contract``: ``sum over axes of x * w``, the GEMV. ``w`` must be an input; its other axes are the output axes. ``w`` may be a packed
  ggml ``q8_0`` weight (dequantized in the K loop; the activation stays in floats).
- ``slice``: a window ``[start, stop)`` of one axis, renamed to a new axis.
- ``unflatten``: one axis read as two whose sizes multiply to it (row-major), a view.
- ``permute``: the same named coordinates in a different memory order.
- ``gather``: ``table[index]``: rows of a table input picked by an integer input (a cos/sin cache by position). The table's leading axis
  is replaced by the index's axes.
- ``concat``: pieces laid end to end along a new axis; each piece supplies its own axis for its window (``torch.cat``, which is what
  ``rotate_half`` lowers to).
- ``output``: names a value the caller gets back.
- ``topk``: the ``k`` largest values, or their indices, along one axis, which becomes a small axis of size ``k`` (argmax: ``k=1``
  with the axis dropped). Ties take the lowest index.
- ``scatter``: an output written into rows of a caller's buffer (a cache or state) chosen by an integer input per token; a negative
  index skips the row. With ``accumulate`` the rows are added instead (``state.index_add``), and rows that share an index sum. The
  sum is taken in fixed point (each contribution rounded to ``2**-bits``, integer atomics) and added to the state once, so the result
  does not depend on the order the programs run in, which a float accumulation by atomics would.
- ``q8``: an output written as ggml q8_1 blocks (what the quantized GEMV kernels read) instead of floats, in a given axis order, so a
  transpose before the quantizer is only a layout. Its argument is the rounded value the separate quantizer would have read.

The graph is a plain DAG; :func:`freetoken.fusion.compile.compile_graph` partitions it into kernels and writes Triton for each.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
import math
import struct
from typing import Iterable

ROWS = "m"
SPLIT_AXIS = "ksplit"  # the partial sums of a split-K contraction (Graph.with_split_k)
_PW = {"add": 2, "sub": 2, "mul": 2, "div": 2, "minimum": 2, "maximum": 2,
       "neg": 1, "sigmoid": 1, "silu": 1, "rsqrt": 1, "exp": 1,
       "gelu": 1, "gelu_tanh": 1, "tanh": 1, "sqrt": 1, "abs": 1, "log": 1}
DTYPES = ("f32", "f16", "bf16")
# Fractional bits of an accumulating scatter. Up to 24 the accumulator is INT32 (sums below 2**(31 - bits)); above, INT64. The
# default keeps every bit of an fp32 contribution down to 2**-32 and cannot overflow on anything a half-precision model produces.
ACCUMULATE_BITS = int(os.environ.get("FT_FUSION_ACCUMULATE_BITS", "32"))
INDEX_DTYPES = ("i32", "i64")  # integer inputs (gather and scatter indices) and top-k index outputs
WEIGHT_BYTES = {"q8_0": 34, "q4_0": 18, "q4_1": 20, "q5_0": 22, "q5_1": 24, "iq4_nl": 18}
IQ4_NL_VALUES = (-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113)
WEIGHT_DTYPES = tuple(WEIGHT_BYTES)  # packed ggml weights: only the weight of a contract


@dataclass(eq=False)
class Node:
    op: str
    args: tuple["Node", ...]
    axes: tuple[str, ...]
    dtype: str
    attr: dict = field(default_factory=dict)
    id: int = -1

    def key(self) -> tuple:
        """Structural identity, for common-subexpression elimination."""
        frozen = tuple(sorted((k, v if not isinstance(v, (list, tuple)) else tuple(v)) for k, v in self.attr.items()))
        if self.op == "const":
            frozen = (("bits", struct.pack("!f", self.attr["value"])),)
        return (self.op, tuple(a.id for a in self.args), self.axes, self.dtype, frozen)

    def __repr__(self) -> str:
        name = self.attr.get("name") or self.attr.get("fn") or ""
        return f"%{self.id}={self.op}{'(' + name + ')' if name else ''}[{','.join(self.axes)}]:{self.dtype}"


def _merge_axes(*axes_lists: Iterable[str]) -> tuple[str, ...]:
    out: list[str] = []
    for axes in axes_lists:
        for a in axes:
            if a not in out:
                out.append(a)
    if ROWS in out:  # rows first, then the rest in order of appearance
        out.remove(ROWS)
        out.insert(0, ROWS)
    return tuple(out)


class Graph:
    def __init__(self, sizes: dict[str, int]):
        assert ROWS not in sizes, "the row axis is dynamic"
        self.sizes = dict(sizes)
        self.nodes: list[Node] = []
        self.outputs: dict[str, Node] = {}
        self._cse: dict[tuple, Node] = {}

    # -- construction ------------------------------------------------------------------------------------------------

    def _add(self, node: Node) -> Node:
        for a in node.axes:
            assert a == ROWS or a in self.sizes, f"unknown axis {a}"
        node.id = len(self.nodes)
        hit = self._cse.get(node.key()) if node.op not in ("input", "output") else None
        if hit is not None:
            return hit  # CSE at construction: structurally equal nodes are one node
        self.nodes.append(node)
        self._cse[node.key()] = node
        return node

    def input(self, name: str, axes: tuple[str, ...], dtype: str) -> Node:
        assert dtype in DTYPES + INDEX_DTYPES + WEIGHT_DTYPES
        assert dtype not in WEIGHT_DTYPES or (ROWS not in axes and self.sizes[axes[-1]] % 32 == 0), \
            "a packed weight has no row axis and its innermost axis is whole 32-value blocks"
        assert ROWS not in axes[1:], "rows must be the outermost axis of an input"
        return self._add(Node("input", (), tuple(axes), dtype, {"name": name}))

    def const(self, value: float) -> Node:
        value = float(value)
        try:
            value = struct.unpack("!f", struct.pack("!f", value))[0]
        except OverflowError:
            value = math.copysign(math.inf, value)
        return self._add(Node("const", (), (), "f32", {"value": value}))

    def _lift(self, x: Node | float) -> Node:
        return x if isinstance(x, Node) else self.const(x)

    def pw(self, fn: str, *args: Node | float) -> Node:
        assert len(args) == _PW[fn], fn
        nodes = tuple(self._lift(a) for a in args)
        return self._add(Node("pw", nodes, _merge_axes(*(n.axes for n in nodes)), "f32", {"fn": fn}))

    def add(self, a, b): return self.pw("add", a, b)
    def sub(self, a, b): return self.pw("sub", a, b)
    def mul(self, a, b): return self.pw("mul", a, b)
    def div(self, a, b): return self.pw("div", a, b)
    def sigmoid(self, a): return self.pw("sigmoid", a)
    def silu(self, a): return self.pw("silu", a)
    def rsqrt(self, a): return self.pw("rsqrt", a)

    def cast(self, x: Node, dtype: str) -> Node:
        assert dtype in DTYPES
        return self._add(Node("cast", (x,), x.axes, dtype))

    def permute(self, x: Node, axes: tuple[str, ...]) -> Node:
        assert sorted(axes) == sorted(x.axes)
        return x if axes == x.axes else self._add(Node("permute", (x,), tuple(axes), x.dtype))

    def reduce(self, x: Node, axis: str, kind: str = "sum") -> Node:
        assert axis in x.axes and axis != ROWS and kind in ("sum", "mean", "max")
        return self._add(Node("reduce", (x,), tuple(a for a in x.axes if a != axis), "f32", {"axis": axis, "kind": kind}))

    def contract(self, x: Node, w: Node, over: tuple[str, ...]) -> Node:
        assert w.op == "input" and ROWS not in w.axes, "the contracted operand is a weight input"
        assert x.dtype not in WEIGHT_DTYPES, "a packed weight can only be the contracted weight"
        assert all(a in x.axes and a in w.axes for a in over)
        assert w.axes[-len(over):] == tuple(over), "contraction axes must be the weight's innermost axes"
        assert x.axes[-len(over):] == tuple(over), "contraction axes must be the activation's innermost axes"
        out = tuple(a for a in x.axes if a not in over) + tuple(a for a in w.axes if a not in over)
        return self._add(Node("contract", (x, w), out, "f32", {"over": tuple(over)}))

    def slice(self, x: Node, axis: str, start: int, stop: int, new_axis: str) -> Node:
        assert axis in x.axes and new_axis in self.sizes and self.sizes[new_axis] == stop - start
        axes = tuple(new_axis if a == axis else a for a in x.axes)
        return self._add(Node("slice", (x,), axes, x.dtype, {"axis": axis, "start": start, "stop": stop, "new_axis": new_axis}))

    def unflatten(self, x: Node, axis: str, new_axes: tuple[str, str]) -> Node:
        """One axis as two, row-major: element ``(i, j)`` of the new axes is element ``i * size(j) + j`` of ``axis`` (a 16-wide window of
        gate logits read as the ``[4, 4]`` matrix it is)."""
        outer, inner = new_axes
        assert axis in x.axes and self.sizes[outer] * self.sizes[inner] == self.sizes[axis]
        assert outer not in x.axes and inner not in x.axes
        at = x.axes.index(axis)
        axes = x.axes[:at] + (outer, inner) + x.axes[at + 1:]
        return self._add(Node("unflatten", (x,), axes, x.dtype, {"axis": axis, "new_axes": (outer, inner)}))

    def flatten(self, x: Node, pair: tuple[str, str], axis: str) -> Node:
        at = x.axes.index(pair[0])
        assert x.axes[at:at + 2] == pair and axis not in x.axes
        assert self.sizes[axis] == self.sizes[pair[0]] * self.sizes[pair[1]]
        axes = x.axes[:at] + (axis,) + x.axes[at + 2:]
        return self._add(Node("flatten", (x,), axes, x.dtype, {"axis": axis, "pair": pair}))

    def gather(self, table: Node, index: Node) -> Node:
        """``table[index]``: ``table`` is an input whose leading axis is indexed by the integer input ``index``."""
        assert table.op == "input" and table.dtype in DTYPES and ROWS not in table.axes, "gather reads rows of a table input"
        assert index.op == "input" and index.dtype in INDEX_DTYPES, "gather indices are an integer input"
        axes = index.axes + table.axes[1:]
        return self._add(Node("gather", (table, index), axes, table.dtype, {"axis": table.axes[0]}))

    def concat(self, parts: list[Node], part_axes: list[str], axis: str) -> Node:
        """``parts`` end to end along ``axis``; part ``j`` contributes its axis ``part_axes[j]``. The other axes broadcast: a piece may
        lack one the others have (``cat([e.unsqueeze(1), h])``, one embedding beside every stream)."""
        assert len(parts) == len(part_axes) >= 2 and axis in self.sizes
        assert sum(self.sizes[a] for a in part_axes) == self.sizes[axis], "the pieces must exactly fill the new axis"
        assert all(pa in p.axes for p, pa in zip(parts, part_axes))
        renamed = [tuple(axis if a == pa else a for a in p.axes) for p, pa in zip(parts, part_axes)]
        assert all(r.count(axis) == 1 for r in renamed), f"{axis} already names an axis of a piece"
        axes = _merge_axes(*renamed)
        dtype = parts[0].dtype if len({p.dtype for p in parts}) == 1 else "f32"
        return self._add(Node("concat", tuple(parts), axes, dtype, {"part_axes": tuple(part_axes), "axis": axis}))

    def topk(self, x: Node, axis: str, k: int, part: str, new_axis: str | None) -> Node:
        """``part`` "values" or "indices" of the ``k`` largest along ``axis``; ``new_axis`` (size ``k``) holds them, or ``None`` for
        ``k == 1`` with the axis dropped (argmax / max)."""
        assert axis in x.axes and axis != ROWS and part in ("values", "indices") and 1 <= k <= self.sizes[axis]
        assert (new_axis is None and k == 1) or (new_axis in self.sizes and self.sizes[new_axis] == k)
        axes = tuple((new_axis,) if a == axis and new_axis else () if a == axis else (a,) for a in x.axes)
        axes = tuple(a for t in axes for a in t)
        dtype = "f32" if part == "values" else "i64"
        return self._add(Node("topk", (x,), axes, dtype, {"axis": axis, "k": k, "part": part, "new_axis": new_axis}))

    def output_scatter(self, name: str, x: Node, index: Node, dtype: str | None = None, accumulate: int | None = None) -> Node:
        """Write ``x`` (rows first) into the caller's buffer ``name`` at row ``index[m]`` of it; ``index`` is an integer input over rows.

        ``accumulate=bits`` adds instead of writing, in fixed point with ``bits`` fractional bits: each contribution is rounded to
        ``2**-bits`` and the sum to one element must stay below ``2**(31 - bits)`` in magnitude (INT32, up to 24 bits) or
        ``2**(63 - bits)`` (INT64, above)."""
        assert x.axes and x.axes[0] == ROWS and index.op == "input" and index.dtype in INDEX_DTYPES and index.axes == (ROWS,)
        assert accumulate is None or 8 <= accumulate <= 40, "accumulate takes 8 to 40 fractional bits"
        x = self.cast(x, dtype) if dtype is not None and dtype != x.dtype else x
        node = self._add(Node("scatter", (x, index), x.axes, x.dtype, {"name": name, "accumulate": accumulate}))
        self.outputs[name] = node
        return node

    def output_q8(self, name: str, x: Node, axes: tuple[str, ...] | None = None) -> Node:
        """``x`` as q8_1 blocks ``[rows, q8_1_row_bytes]`` uint8, laid out in ``axes`` order (default: ``x``'s own)."""
        axes = tuple(axes) if axes is not None else x.axes
        assert sorted(axes) == sorted(x.axes) and axes[0] == ROWS, "a q8 layout is a permutation of the value's axes, rows first"
        node = self._add(Node("q8", (x,), axes, "q8_1"))
        self.outputs[name] = node
        return node

    def output(self, name: str, x: Node, dtype: str | None = None) -> Node:
        x = self.cast(x, dtype) if dtype is not None and dtype != x.dtype else x
        other = next((k for k, v in self.outputs.items() if v is x), None)
        if other is not None:  # construction-time CSE can make two outputs one node
            raise ValueError(f"output {name!r} is the same value as {other!r}; read that one")
        self.outputs[name] = x
        return x

    # -- queries -----------------------------------------------------------------------------------------------------

    def users(self) -> dict[int, list[Node]]:
        out: dict[int, list[Node]] = {n.id: [] for n in self.nodes}
        for n in self.nodes:
            for a in n.args:
                out[a.id].append(n)
        return out

    def with_packed_weights(self, formats: dict[str, str]) -> "Graph":
        """Specialize traced dense weight inputs to packed storage, retaining all math and rounding nodes."""
        inputs = {n.attr["name"]: n for n in self.live() if n.op == "input"}
        users = self.users()
        for name, dtype in formats.items():
            if name not in inputs or dtype not in WEIGHT_DTYPES:
                raise ValueError(f"unknown packed input or format: {name}={dtype}")
            node = inputs[name]
            if (ROWS in node.axes or self.sizes[node.axes[-1]] % 32
                    or any(u.op != "contract" or u.args[1] is not node for u in users[node.id])):
                raise ValueError(f"{name} must only be used as a block-aligned contraction weight")
        result = Graph(self.sizes)
        copies = {}
        for n in self.nodes:
            dtype = formats.get(n.attr.get("name"), n.dtype) if n.op == "input" else n.dtype
            copies[n.id] = result._add(Node(n.op, tuple(copies[a.id] for a in n.args), n.axes, dtype, dict(n.attr)))
        result.outputs = {name: copies[n.id] for name, n in self.outputs.items()}
        return result

    def with_split_k(self, splits: int, min_k: int = 2048) -> "Graph":
        """Every contraction over at least ``min_k`` elements as ``splits`` partial sums along a new axis ``ksplit`` (right after the
        rows), followed by their sum. The code generator gives each partial a slice of the K loop, so a narrow output (24 gate
        logits over 20,480 inputs) still spreads over many programs; the sum runs in a row kernel after it, in a fixed order."""
        assert 2 <= splits <= 16, "the partial sums are unrolled where they are added up"
        sizes = dict(self.sizes)
        sizes[SPLIT_AXIS] = splits
        result = Graph(sizes)
        copies = {}
        for n in self.nodes:
            args = tuple(copies[a.id] for a in n.args)
            if n.op == "contract" and math.prod(self.sizes[a] for a in n.attr["over"]) >= min_k:
                rows = (ROWS,) if ROWS in n.axes else ()
                axes = rows + (SPLIT_AXIS,) + tuple(a for a in n.axes if a != ROWS)
                partial = result._add(Node("contract", args, axes, "f32", {**n.attr, "split": splits}))
                copies[n.id] = result._add(Node("reduce", (partial,), n.axes, "f32", {"axis": SPLIT_AXIS, "kind": "sum"}))
            else:
                copies[n.id] = result._add(Node(n.op, args, n.axes, n.dtype, dict(n.attr)))
        result.outputs = {name: copies[n.id] for name, n in self.outputs.items()}
        return result

    def live(self) -> list[Node]:
        """Nodes reachable from the outputs, in topological (creation) order."""
        seen: set[int] = set()
        stack = list(self.outputs.values())
        while stack:
            n = stack.pop()
            if n.id in seen:
                continue
            seen.add(n.id)
            stack.extend(n.args)
        return [n for n in self.nodes if n.id in seen]

    def dump(self) -> str:
        lines = []
        for n in self.live():
            args = ", ".join(f"%{a.id}" for a in n.args)
            lines.append(f"{n!r} <- {args}" if args else repr(n))
        for name, n in self.outputs.items():
            lines.append(f"out {name} = %{n.id}")
        return "\n".join(lines)


__all__ = ["ACCUMULATE_BITS", "Graph", "Node", "ROWS"]
