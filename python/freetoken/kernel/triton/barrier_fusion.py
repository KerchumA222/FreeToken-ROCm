"""Run a chain of dependent Triton launches as one persistent kernel with grid barriers between the stages.

A captured graph pays a fixed dispatch gap (about 4 us on an RX 6800) between kernels, while an atomic barrier between the workgroups of one
kernel costs under a microsecond. Fusing in the usual sense needs each stage to be row-local; this keeps every stage's own parallel layout and
only replaces the kernel boundary with a barrier.

    with barrier_fusion.record() as chain:
        ...ordinary code: allocations, views, and ``kernel[grid](...)`` launches of Triton kernels...
    chain.launch()          # one fused launch (or the plain launches, if the chain cannot be fused)

While recording, a Triton launch is remembered instead of run, so the code inside the block may only allocate, view and launch; a torch
compute op there would read tensors the recorded kernels have not written yet.

How a chain becomes one kernel: each stage function's source is rewritten so ``tl.program_id(axis)`` reads a virtual id passed in, and a
generated kernel runs stage k's whole virtual grid on its ``nprog`` persistent programs (a grid-stride loop), then waits at a barrier.
The barrier is an atomic counter: arrive with release, spin on an acquire read. It needs every program resident at once, so ``nprog`` is
kept to what the GPU holds (``FT_BARRIER_PROGRAMS`` overrides it), and the spin gives up after ``MAX_SPIN`` reads and raises a device
flag instead of hanging, which the tests read.
"""

from __future__ import annotations

import ast
import contextlib
import hashlib
import importlib.util
import os
import sys
import tempfile
import textwrap
import threading
from dataclasses import dataclass, field
from pathlib import Path

import torch
import triton
import triton.language as tl
from triton.runtime import jit as _jit

MAX_SPIN = int(os.environ.get("FT_BARRIER_MAX_SPIN", 1 << 21))  # reads of the counter before a barrier gives up (seconds)
_LAUNCH_OPTIONS = ("num_warps", "num_stages", "num_ctas", "debug", "instrumentation_mode", "maxnreg", "launch_pdl")
_state = threading.local()
_counters: dict[int, torch.Tensor] = {}
_chains: dict[tuple, "_Built"] = {}
_original_run = _jit.JITFunction.run


@triton.jit
def _grid_barrier(ctr_ptr, target, MAX_SPIN: tl.constexpr):
    tl.debug_barrier()
    tl.atomic_add(ctr_ptr, 1, sem="release", scope="gpu")
    spins = 0
    while (tl.atomic_add(ctr_ptr, 0, sem="acquire", scope="gpu") < target) & (spins < MAX_SPIN):
        spins += 1
    if spins >= MAX_SPIN:
        tl.atomic_add(ctr_ptr + 2, 1, sem="relaxed", scope="gpu")
    tl.debug_barrier()


def _counter_buffer(device: torch.device) -> torch.Tensor:
    """Four int32 words per device: arrivals, programs finished, barrier timeouts, spare. Zero between launches."""
    key = device.index if device.index is not None else torch.cuda.current_device()
    buf = _counters.get(key)
    if buf is None:
        buf = _counters[key] = torch.zeros(4, dtype=torch.int32, device=device)
    return buf


@dataclass
class _Launch:
    fn: _jit.JITFunction
    grid: tuple[int, int, int]
    values: dict | None  # parameter name -> value, constexprs and defaults included; None when the call could not be parsed
    options: dict
    args: tuple
    kwargs: dict


@dataclass
class _Built:
    kernel: object
    stages: list[tuple[str, list[str]]]  # (stage function name, its non-virtual parameter names)
    num_warps: int


@dataclass
class Chain:
    launches: list[_Launch] = field(default_factory=list)
    fused: bool = False

    def launch(self, *, fuse: bool = True, programs: int | None = None) -> None:
        """Run what was recorded: one fused kernel when the chain allows it, else the launches one by one."""
        launches, self.launches = self.launches, []
        if fuse and len(launches) > 1 and all(l.values is not None for l in launches):
            try:
                _run_fused(launches, programs)
                self.fused = True
                return
            except _Unfusable:
                pass
        for l in launches:
            _original_run(l.fn, *l.args, grid=l.grid, warmup=False, **l.kwargs)


class _Unfusable(Exception):
    pass


@contextlib.contextmanager
def record():
    """Remember the Triton launches made inside the block (see the module docstring for what the block may contain)."""
    chain = Chain()
    if getattr(_state, "chain", None) is not None:
        raise RuntimeError("barrier_fusion.record() does not nest")
    _state.chain = chain
    try:
        yield chain
    finally:
        _state.chain = None


def _patched_run(self, *args, grid, warmup, **kwargs):
    chain = getattr(_state, "chain", None)
    if chain is None or warmup:
        return _original_run(self, *args, grid=grid, warmup=warmup, **kwargs)
    names = list(self.arg_names)
    values: dict | None = dict(zip(names, args))
    options = {}
    for k, v in kwargs.items():
        if k in names:
            values[k] = v
        elif k in _LAUNCH_OPTIONS:
            options[k] = v
        else:
            values = None  # a launch option this does not know: the chain is run unfused
    if values is not None:
        for p in self.params:  # defaults the caller left out
            if p.name not in values and p.has_default:
                values[p.name] = p.default
        if callable(grid):
            grid = grid(values)
    g = tuple(int(x) for x in grid) + (1,) * (3 - len(grid))
    chain.launches.append(_Launch(self, g, values, options, args, kwargs))
    return None


_jit.JITFunction.run = _patched_run


def _rewrite_stage(fn: _jit.JITFunction, name: str) -> tuple[str, list[tuple[str, bool]]]:
    """The stage's source with ``tl.program_id(axis)`` replaced by virtual ids ``_vp<axis>``; plus its parameters as (name, is_constexpr)."""
    tree = ast.parse(textwrap.dedent(fn.src))
    func = tree.body[0]
    if not isinstance(func, ast.FunctionDef):
        raise _Unfusable("not a function")
    for node in ast.walk(func):
        if isinstance(node, ast.Return):
            raise _Unfusable(f"{fn.__name__} returns early; a stage must run to its end")
        if isinstance(node, ast.Attribute) and node.attr == "num_programs" and isinstance(node.value, ast.Name) and node.value.id == "tl":
            raise _Unfusable(f"{fn.__name__} reads tl.num_programs")

    class Rewrite(ast.NodeTransformer):
        def visit_Call(self, call):
            self.generic_visit(call)
            f = call.func
            if isinstance(f, ast.Attribute) and f.attr == "program_id" and isinstance(f.value, ast.Name) and f.value.id == "tl":
                axis = call.args[0].value if call.args else call.keywords[0].value.value
                return ast.copy_location(ast.Name(id=f"_vp{axis}", ctx=ast.Load()), call)
            return call

    Rewrite().visit(func)
    params = [(p.name, p.is_constexpr) for p in fn.params]
    func.name = name
    func.decorator_list = [ast.parse("triton.jit").body[0].value]
    for v in ("_vp0", "_vp1", "_vp2"):
        func.args.args.append(ast.arg(arg=v))
    ast.fix_missing_locations(tree)
    return ast.unparse(tree), params


def _module_of(fn) -> str:
    return fn.fn.__module__


def _key(launches: list[_Launch], num_warps: int) -> tuple:
    parts = []
    for l in launches:
        consts = tuple(sorted((p.name, l.values[p.name]) for p in l.fn.params if p.is_constexpr))
        parts.append((id(l.fn), consts))
    return (tuple(parts), num_warps)


def _build(launches: list[_Launch], num_warps: int) -> _Built:
    stage_src, stages, header_modules = [], [], []
    for k, l in enumerate(launches):
        src, params = _rewrite_stage(l.fn, f"_stage{k}_{l.fn.__name__.lstrip('_')}")
        stage_src.append(src)
        header_modules.append((k, _module_of(l.fn)))
        stages.append((f"_stage{k}_{l.fn.__name__.lstrip('_')}", params))
    sig, calls = [], []
    for k, (fname, params) in enumerate(stages):
        call_args = []
        for pname, is_const in params:
            sig.append(f"s{k}_{pname}: tl.constexpr" if is_const else f"s{k}_{pname}")
            call_args.append(f"s{k}_{pname}")
        sig += [f"g{k}_0", f"g{k}_1", f"g{k}_2"]
        total = f"(g{k}_0 * g{k}_1 * g{k}_2)"
        call = f"{fname}({', '.join(call_args)}, item // (g{k}_1 * g{k}_2), (item // g{k}_2) % g{k}_1, item % g{k}_2)"
        calls.append(f"    for item in range(pid, {total}, nprog):\n        {call}\n")
        if k < len(stages) - 1:
            calls.append(f"    _grid_barrier(ctr_ptr, nprog * {k + 1}, MAX_SPIN)\n")
    last = len(stages)
    body = f"""
@triton.jit
def _fused_chain({', '.join(sig + ['ctr_ptr', 'nprog', 'MAX_SPIN: tl.constexpr'])}):
    pid = tl.program_id(0)
{''.join(calls)}    # the last program through resets the counters for the next launch; every other program has left its wait loops by now
    done = tl.atomic_add(ctr_ptr + 1, 1, sem="acq_rel", scope="gpu")
    if done == nprog - 1:
        tl.store(ctr_ptr, 0)
        tl.store(ctr_ptr + 1, 0)
"""
    names = {m for _, m in header_modules}
    header = "import triton\nimport triton.language as tl\nimport importlib\n"
    header += "\n".join(f"globals().update({{k: v for k, v in vars(importlib.import_module({m!r})).items() if not k.startswith('__')}})" for m in sorted(names))
    header += "\nfrom freetoken.kernel.triton.barrier_fusion import _grid_barrier\n"
    text = header + "\n\n" + "\n\n".join(stage_src) + "\n" + body
    digest = hashlib.sha1(text.encode()).hexdigest()[:16]
    cache_dir = Path(os.environ.get("FT_BARRIER_CACHE", tempfile.gettempdir())) / "ft_barrier_fusion"
    cache_dir.mkdir(parents=True, exist_ok=True)
    path = cache_dir / f"chain_{digest}.py"
    if not path.exists():
        tmp = path.with_suffix(f".{os.getpid()}.tmp")
        tmp.write_text(text)
        os.replace(tmp, path)
    spec = importlib.util.spec_from_file_location(f"ft_barrier_chain_{digest}", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return _Built(module._fused_chain, stages, num_warps)


def _programs(launches: list[_Launch], device: torch.device) -> int:
    cap = int(os.environ.get("FT_BARRIER_PROGRAMS", "0")) or 2 * torch.cuda.get_device_properties(device).multi_processor_count
    widest = max(l.grid[0] * l.grid[1] * l.grid[2] for l in launches)
    return max(1, min(widest, cap))


def _run_fused(launches: list[_Launch], programs: int | None) -> None:
    # 4 warps: the fused program must stay small enough for 2 per multiprocessor to be resident (8 warps lost the whole gain on the
    # DeepSeek prologue, and more programs than fit deadlock until the spin limit)
    num_warps = int(os.environ.get("FT_BARRIER_WARPS", "0")) or 4
    device = next(v.device for l in launches for v in l.values.values() if isinstance(v, torch.Tensor))
    key = _key(launches, num_warps)
    built = _chains.get(key)
    if built is None:
        built = _chains[key] = _build(launches, num_warps)
    args = []
    for l, (_, params) in zip(launches, built.stages):
        for pname, is_const in params:
            v = l.values[pname]
            args.append(v if not isinstance(v, bool) or is_const else int(v))
        args += list(l.grid)
    nprog = programs or _programs(launches, device)
    args += [_counter_buffer(device), nprog]
    built.kernel[(nprog,)](*args, MAX_SPIN=MAX_SPIN, num_warps=num_warps)


def prepare(device: torch.device) -> None:
    """Allocate the barrier counters now: a graph capture must not be the first thing to touch them."""
    _counter_buffer(device)


def timeouts(device: torch.device | None = None) -> int:
    """How many barriers have given up waiting since the counters were last read (0 on a healthy run); a testing aid, it syncs."""
    buf = _counter_buffer(device or torch.device("cuda", torch.cuda.current_device()))
    torch.cuda.synchronize()
    return int(buf[2].item())


__all__ = ["record", "Chain", "prepare", "timeouts"]
