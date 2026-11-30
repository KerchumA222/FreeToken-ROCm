"""Lower a pure torch glue function to the fusion IR using FX, without running tensors.

Inputs declare named dimensions and dtypes; ``m`` is the dynamic token dimension.
Tensor operations keep their eager rounding points. Unsupported nodes raise
``Unsupported`` so the caller can retain its library implementation. This traces
trusted Python functions, not whole models, arbitrary control flow, or mutations.
"""

from __future__ import annotations

import builtins
import functools
import operator
from dataclasses import dataclass
from typing import Callable

import torch
import torch.nn.functional as F
from torch import fx

from .compile import Unsupported
from .ir import ACCUMULATE_BITS, ROWS, Graph, Node

_DTYPES = {torch.float32: "f32", torch.float16: "f16", torch.bfloat16: "bf16", torch.int32: "i32", torch.int64: "i64"}
_INDEX = (torch.int32, torch.int64)
_TORCH = {v: k for k, v in _DTYPES.items()}


def align(x, like, *dims):
    """Identity in eager torch (import it at module level where the traced code calls it: FX records calls through module
    globals). Traced, it states that ``x``'s dimensions are ``like``'s, position by position (only ``dims`` if
    given) where both are named: say, a cos/sin row and the head slice it rotates. Use it where the tracer would otherwise refuse to
    broadcast two differently named axes; it never matches axes by size on its own, and unequal sizes are an error."""
    return x


@dataclass(frozen=True)
class TensorSpec:
    axes: tuple[str, ...]
    dtype: torch.dtype


@dataclass(frozen=True)
class _Scatter:
    """A pending ``state.index_copy(0, index, value)``; returned under the state's own name it is a scatter output."""
    target: str
    value: "_Value"
    index: "_Value"
    accumulate: bool = False  # ``state.index_add``: rows sharing an index sum, independent of order


@dataclass(frozen=True)
class _Value:
    node: Node
    dims: tuple[str | None, ...]  # None is a singleton dimension, including keepdim reductions.

    @property
    def dtype(self) -> torch.dtype:
        return _TORCH[self.node.dtype]


def _dim(dim: int, rank: int) -> int:
    if type(dim) is not int or not -rank <= dim < rank:
        raise Unsupported(f"expected a static dimension in [-{rank}, {rank}), got {dim!r}")
    return dim % rank


class _Lower:
    def __init__(self, sizes: dict[str, int], inputs: dict[str, TensorSpec]):
        if ROWS in sizes or any(not name.isidentifier() or type(n) is not int or n < 1 for name, n in sizes.items()):
            raise Unsupported("static axes need identifier names and positive integer sizes; m is dynamic")
        self.graph = Graph(sizes)
        self.inputs = inputs
        self.source: dict[str, str] = {}  # a generated axis -> the declared axis it is a window of
        self.parent: dict[str, str] = {}  # a generated axis -> the axis it was cut from directly
        self.functions = {}
        self.methods = {}
        for name, targets in {
            "add": (operator.add, torch.add), "sub": (operator.sub, torch.sub),
            "mul": (operator.mul, torch.mul), "div": (operator.truediv, torch.div),
        }.items():
            lower = functools.partial(self.binary, name)
            self.functions.update(dict.fromkeys(targets, lower))
            self.methods[name] = lower
        for name, targets in {
            "neg": (operator.neg, torch.neg), "sigmoid": (torch.sigmoid,), "rsqrt": (torch.rsqrt,), "exp": (torch.exp,),
            "tanh": (torch.tanh,), "sqrt": (torch.sqrt,), "abs": (torch.abs, operator.abs), "log": (torch.log,),
        }.items():
            lower = functools.partial(self.unary, name)
            self.functions.update(dict.fromkeys(targets, lower))
            self.methods[name] = lower
        self.functions.update({torch.square: self.square, torch.pow: self.power, operator.pow: self.power,
                               torch.mean: functools.partial(self.reduce, "mean"),
                               torch.sum: functools.partial(self.reduce, "sum"),
                               torch.unsqueeze: self.unsqueeze, torch.transpose: self.transpose,
                               torch.permute: self.permute, F.silu: self.silu, F.linear: self.linear,
                               builtins.getattr: self.attribute})
        self.functions.update({torch.chunk: self.chunk, operator.getitem: self.getitem, torch.cat: self.cat,
                               torch.concat: self.cat, operator.floordiv: self.floordiv})
        self.functions.update({torch.clamp: self.clamp, torch.clip: self.clamp})
        self.functions.update({torch.softmax: self.softmax, torch.amax: functools.partial(self.reduce, "max")})
        self.functions[F.softmax] = self.softmax
        self.functions[F.layer_norm] = self.layer_norm
        self.functions[align] = self.align
        self.functions.update({F.gelu: self.gelu, F.relu: self.relu, torch.relu: self.relu, torch.topk: self.topk,
                               torch.argmax: self.argmax, torch.max: self.max})
        self.methods.update({"topk": self.topk, "argmax": self.argmax, "max": self.max, "relu": self.relu,
                             "index_copy": self.index_copy, "index_add": self.index_add, "expand": self.expand})
        self.methods.update({"square": self.square, "pow": self.power,
                             "mean": functools.partial(self.reduce, "mean"),
                             "sum": functools.partial(self.reduce, "sum"),
                             "float": functools.partial(self.cast, dtype=torch.float32),
                             "half": functools.partial(self.cast, dtype=torch.float16),
                             "bfloat16": functools.partial(self.cast, dtype=torch.bfloat16),
                             "to": self.cast, "type_as": self.type_as,
                             "unsqueeze": self.unsqueeze, "transpose": self.transpose, "permute": self.permute})
        self.methods["chunk"] = self.chunk
        self.methods.update({"unflatten": self.unflatten, "flatten": self.flatten})
        self.functions.update({torch.unflatten: self.unflatten, torch.flatten: self.flatten})
        self.methods.update({"softmax": self.softmax, "amax": functools.partial(self.reduce, "max")})
        self.methods.update({"clamp": self.clamp, "clip": self.clamp,
                             "clamp_min": functools.partial(self.clamp_bound, "min"),
                             "clamp_max": functools.partial(self.clamp_bound, "max")})

    def align(self, input: _Value, like: _Value, *positions) -> _Value:
        if not isinstance(input, _Value) or not isinstance(like, _Value) or len(input.dims) != len(like.dims):
            raise Unsupported("align needs two traced tensors of the same rank")
        chosen = {_dim(p, len(input.dims)) for p in positions} if positions else set(range(len(input.dims)))
        node, dims = input.node, list(input.dims)
        for i, (a, b) in enumerate(zip(input.dims, like.dims)):
            if i not in chosen or a is None or b is None or a == b:
                continue
            if a == ROWS or b == ROWS or self.graph.sizes[a] != self.graph.sizes[b] or b in dims:
                raise Unsupported(f"align cannot make {a} the axis {b}")
            node = self.graph.slice(node, a, 0, self.graph.sizes[a], b)  # a full window under the other name: a rename
            dims[i] = b
        return self.value(node, tuple(dims), input.dtype)

    def gelu(self, input: _Value, approximate: str = "none") -> _Value:
        if approximate not in ("none", "tanh"):
            raise Unsupported(f"gelu approximation {approximate!r}")
        return self.unary("gelu" if approximate == "none" else "gelu_tanh", input)

    def relu(self, input: _Value, inplace: bool = False) -> _Value:
        if inplace:
            raise Unsupported("in-place relu is not supported")
        return self.value(self.graph.pw("maximum", input.node, 0.0), input.dims, input.dtype)

    def topk(self, input: _Value, k: int, dim: int = -1, largest: bool = True, sorted: bool = True):
        dim = _dim(dim, len(input.dims))
        axis = input.dims[dim]
        if axis in (None, ROWS) or type(k) is not int or not largest or not sorted:
            raise Unsupported("topk supports the largest k, sorted, along a static axis")
        new = self.new_axis(f"{axis}_top{k}", k, f"{axis}_top{k}")
        dims = input.dims[:dim] + (new,) + input.dims[dim + 1:]
        values = self.value(self.graph.topk(input.node, axis, k, "values", new), dims, input.dtype)
        indices = self.value(self.graph.topk(input.node, axis, k, "indices", new), dims, torch.int64)
        return values, indices

    def _top1(self, input: _Value, dim: int, keepdim: bool, part: str, dtype) -> _Value:
        dim = _dim(dim, len(input.dims))
        axis = input.dims[dim]
        if axis in (None, ROWS) or type(keepdim) is not bool:
            raise Unsupported("argmax/max(dim) need a static axis")
        dims = input.dims[:dim] + ((None,) if keepdim else ()) + input.dims[dim + 1:]
        return self.value(self.graph.topk(input.node, axis, 1, part, None), dims, dtype)

    def argmax(self, input: _Value, dim=None, keepdim: bool = False) -> _Value:
        if dim is None:
            raise Unsupported("argmax over all dimensions is not supported")
        return self._top1(input, dim, keepdim, "indices", torch.int64)

    def max(self, input: _Value, dim=None, keepdim: bool = False):
        if dim is None or isinstance(dim, _Value):
            raise Unsupported("max supports max(dim) returning (values, indices)")
        return (self._top1(input, dim, keepdim, "values", input.dtype), self._top1(input, dim, keepdim, "indices", torch.int64))

    def index_copy(self, input: _Value, dim: int, index: _Value, source: _Value):
        """``state.index_copy(0, slots, x)`` on a state input: ``x``'s rows written into the caller's buffer at ``slots``."""
        if input.node.op != "input" or ROWS in input.dims or _dim(dim, len(input.dims)) != 0:
            raise Unsupported("index_copy writes rows of a state input along its first dimension")
        if not isinstance(index, _Value) or index.dtype not in _INDEX or index.dims != (ROWS,) or not isinstance(source, _Value):
            raise Unsupported("index_copy needs an integer index over rows and a traced source")
        if source.dims[0] != ROWS or source.dims[1:] != input.dims[1:]:
            raise Unsupported("index_copy source rows must match the state's row layout")
        return _Scatter(input.node.attr["name"], self.value(source.node, source.dims, input.dtype), index)

    def index_add(self, input: _Value, dim: int, index: _Value, source: _Value):
        """``state.index_add(0, rows, x)`` on a state input: ``x``'s rows added into the caller's buffer at ``rows``; rows that share
        an index sum. The kernel accumulates in fixed point, so the result does not depend on program order."""
        self.index_copy(input, dim, index, source)  # the same shape rules
        # No rounding to the state's dtype here: the contributions are summed as they are (fp32 products of fp16 inputs, say) and
        # only the finished sum is rounded, which is what makes the result the correctly rounded one.
        return _Scatter(input.node.attr["name"], source, index, True)

    def expand(self, input: _Value, *sizes):
        """``expand`` to sizes already broadcast by name: only ``-1`` or the existing size per dimension, and singletons that broadcast
        against the named axis of another operand later (the size given is not used to name it)."""
        if len(sizes) == 1 and isinstance(sizes[0], (tuple, list)):
            sizes = tuple(sizes[0])
        if len(sizes) != len(input.dims):
            raise Unsupported("expand needs one size per dimension")
        for a, n in zip(input.dims, sizes):
            if a not in (None, ROWS) and n not in (-1, self.graph.sizes[a]):
                raise Unsupported("expand can only broadcast singleton dimensions")
        return input

    def clamp_bound(self, bound, input, value):
        return self.clamp(input, **{bound: value})

    def softmax(self, input: _Value, dim: int, dtype=None, _stacklevel=3):
        dim = _dim(dim, len(input.dims))
        axis = input.dims[dim]
        if axis in (None, ROWS):
            raise Unsupported("softmax needs a static non-singleton dimension")
        if dtype is not None:
            input = self.cast(input, dtype)
        maximum = self.graph.reduce(input.node, axis, "max")
        exponents = self.graph.pw("exp", self.graph.sub(input.node, maximum))
        denominator = self.graph.reduce(exponents, axis, "sum")
        return self.value(self.graph.div(exponents, denominator), input.dims, input.dtype)

    def layer_norm(self, input: _Value, normalized_shape, weight=None, bias=None, eps=1e-5):
        axis = input.dims[-1]
        if axis in (None, ROWS) or tuple(normalized_shape) != (self.graph.sizes[axis],):
            raise Unsupported("layer_norm supports one static trailing dimension")
        if type(eps) not in (int, float):
            raise Unsupported("layer_norm epsilon must be static")
        mean = self.graph.reduce(input.node, axis, "mean")
        centered = self.graph.sub(input.node, mean)
        variance = self.graph.reduce(self.graph.mul(centered, centered), axis, "mean")
        node = self.graph.mul(centered, self.graph.rsqrt(self.graph.add(variance, eps)))
        for parameter, fn in ((weight, "mul"), (bias, "add")):
            if parameter is not None:
                if not isinstance(parameter, _Value) or parameter.dims != (axis,) or parameter.dtype != input.dtype:
                    raise Unsupported("layer_norm parameters must match the trailing axis and input dtype")
                node = self.graph.pw(fn, node, parameter.node)
        return self.value(node, input.dims, input.dtype)

    def clamp(self, input: _Value, min=None, max=None):
        if min is None and max is None:
            raise Unsupported("clamp requires a bound")
        if any(bound is not None and type(bound) not in (int, float) for bound in (min, max)):
            raise Unsupported("clamp bounds must be static numeric scalars")
        node = input.node
        if min is not None:
            node = self.graph.pw("maximum", node, min)
        if max is not None:
            node = self.graph.pw("minimum", node, max)
        return self.value(node, input.dims, input.dtype)

    def chunk(self, input: _Value, chunks: int, dim: int = 0):
        dim = _dim(dim, len(input.dims))
        axis = input.dims[dim]
        if axis in (None, ROWS) or type(chunks) is not int or chunks < 1:
            raise Unsupported("chunk needs a static non-singleton axis and a positive chunk count")
        size = self.graph.sizes[axis]
        if size % chunks:
            raise Unsupported("chunk currently requires equal-sized pieces")
        if chunks == 1:
            return (input,)
        width = size // chunks
        new_axis = self.new_axis(f"{axis}_chunk_{width}", width, axis)
        dims = input.dims[:dim] + (new_axis,) + input.dims[dim + 1:]
        return tuple(self.value(self.graph.slice(input.node, axis, i * width, (i + 1) * width, new_axis),
                                dims, input.dtype) for i in range(chunks))

    @property
    def inputs_axes(self):
        return {axis for spec in self.inputs.values() for axis in spec.axes}

    def unflatten(self, input: _Value, dim: int, sizes) -> _Value:
        dim = _dim(dim, len(input.dims))
        axis = input.dims[dim]
        if axis in (None, ROWS) or not isinstance(sizes, (tuple, list)) or len(sizes) != 2:
            raise Unsupported("unflatten requires a static axis and two sizes")
        width = self.graph.sizes[axis]
        outer, inner = sizes
        if any(type(s) is not int or s == 0 or s < -1 for s in sizes) or sizes.count(-1) > 1:
            raise Unsupported("invalid static unflatten sizes")
        if outer == -1:
            outer = width // inner
        if inner == -1:
            inner = width // outer
        if outer * inner != width or min(outer, inner) < 2:
            raise Unsupported("unflatten requires two non-singleton factors of the input axis")
        pair = (self.new_axis(f"{axis}_outer_{outer}_{inner}", outer, axis),
                self.new_axis(f"{axis}_inner_{outer}_{inner}", inner, axis))
        dims = input.dims[:dim] + pair + input.dims[dim + 1:]
        return self.value(self.graph.unflatten(input.node, axis, pair), dims, input.dtype)

    def flatten(self, input: _Value, start_dim: int = 0, end_dim: int = -1) -> _Value:
        start, end = (_dim(d, len(input.dims)) for d in (start_dim, end_dim))
        if start == end:
            return input
        pair = input.dims[start:end + 1]
        if len(pair) != 2 or any(a in (None, ROWS) for a in pair):
            raise Unsupported("flatten requires two adjacent static axes")
        width = self.graph.sizes[pair[0]] * self.graph.sizes[pair[1]]
        parent = self.parent.get(pair[0])
        if (parent is not None and parent == self.parent.get(pair[1]) and self.graph.sizes[parent] == width
                and pair[0].startswith(f"{parent}_outer_") and pair[1].startswith(f"{parent}_inner_")
                and parent not in input.dims):
            axis = parent
        else:
            axis = self.new_axis(f"{pair[0]}_{pair[1]}_flat", width, pair[0])
        dims = input.dims[:start] + (axis,) + input.dims[end + 1:]
        return self.value(self.graph.flatten(input.node, pair, axis), dims, input.dtype)

    def new_axis(self, name: str, size: int, source: str) -> str:
        """A generated axis of ``size``, a window of ``source``; reused when the same window was cut before."""
        root = self.source.get(source, source)
        while name in self.inputs_axes or (name in self.graph.sizes and (self.graph.sizes[name] != size
                                                                         or self.source.get(name) != root)):
            name += "_"  # never identify an unrelated declared dimension
        self.graph.sizes[name] = size
        self.source[name] = root
        self.parent[name] = source
        return name

    def floordiv(self, a, b):
        if type(a) is not int or type(b) is not int:
            raise Unsupported("floor division is supported on static sizes only")
        return a // b

    def getitem(self, input, index):
        if isinstance(input, tuple):
            if type(index) is not int or not -len(input) <= index < len(input):
                raise Unsupported("indexing a tuple needs a static index in range")
            return input[index]
        if not isinstance(input, _Value):
            raise Unsupported("indexing supports tensors and chunk results")
        if isinstance(index, _Value):
            return self.gather(input, index)
        index = index if isinstance(index, tuple) else (index,)
        if sum(i is Ellipsis for i in index) > 1:
            raise Unsupported("at most one Ellipsis in an index")
        if Ellipsis in index:
            at = index.index(Ellipsis)
            index = index[:at] + (slice(None),) * (len(input.dims) - len(index) + 1) + index[at + 1:]
        if len(index) > len(input.dims) or any(type(i) is not slice for i in index):
            raise Unsupported("tensor indexing supports static slices, Ellipsis and an integer index tensor")
        value = input
        for dim, window in enumerate(index):
            axis = value.dims[dim]
            if window == slice(None):
                continue
            if axis in (None, ROWS) or window.step not in (None, 1):
                raise Unsupported("slices need a static axis and unit step")
            size = self.graph.sizes[axis]
            start, stop, _ = window.indices(size)
            if any(b is not None and type(b) is not int for b in (window.start, window.stop)) or stop <= start:
                raise Unsupported("slice bounds must be static and nonempty")
            if (start, stop) == (0, size):
                continue
            new = self.new_axis(f"{axis}_{start}_{stop}", stop - start, axis)
            dims = value.dims[:dim] + (new,) + value.dims[dim + 1:]
            value = self.value(self.graph.slice(value.node, axis, start, stop, new), dims, value.dtype)
        return value

    def gather(self, table: _Value, index: _Value) -> _Value:
        if index.dtype not in _INDEX or index.node.op != "input":
            raise Unsupported("a tensor index must be an integer input")
        if table.node.op != "input" or ROWS in table.dims or None in table.dims or table.dtype in _INDEX:
            raise Unsupported("gather reads rows of a static float table input")
        return self.value(self.graph.gather(table.node, index.node), index.dims + table.dims[1:], table.dtype)

    def cat(self, tensors, dim: int = 0):
        tensors = list(tensors)
        if len(tensors) < 2 or not all(isinstance(t, _Value) for t in tensors):
            raise Unsupported("cat needs two or more traced tensors")
        rank = len(tensors[0].dims)
        dim = _dim(dim, rank)
        if any(len(t.dims) != rank for t in tensors):
            raise Unsupported("cat pieces need the same rank")
        merged = list(tensors[0].dims)
        for t in tensors[1:]:  # singleton dimensions broadcast, like torch.cat after expand
            for i, a in enumerate(t.dims):
                if i == dim:
                    continue
                if merged[i] is None:
                    merged[i] = a
                elif a is not None and a != merged[i]:
                    raise Unsupported("cat pieces must agree on every other dimension")
        part_axes = [t.dims[dim] for t in tensors]
        if any(a in (None, ROWS) for a in part_axes):
            raise Unsupported("cat along a singleton or the row dimension is not supported")
        total = sum(self.graph.sizes[a] for a in part_axes)
        # pieces cut from one axis and laid back to its full size are that axis again, so they broadcast against it by name: the
        # axis they were cut from directly (a slice of a head, rotated), else the declared axis they all come from
        parents = {self.parent.get(a, a) for a in part_axes}
        roots = {self.source.get(a, a) for a in part_axes}
        parent = parents.pop() if len(parents) == 1 else None
        root = roots.pop() if len(roots) == 1 else None
        if parent is not None and self.graph.sizes[parent] == total:
            axis = parent
        elif root is not None and self.graph.sizes[root] == total:
            axis = root
        else:
            axis = self.new_axis(f"cat_{total}", total, f"cat_{total}")
        dtype = functools.reduce(torch.promote_types, (t.dtype for t in tensors))
        nodes = [self.value(t.node, t.dims, dtype).node for t in tensors]
        dims = tuple(merged[:dim]) + (axis,) + tuple(merged[dim + 1:])
        return self.value(self.graph.concat(nodes, part_axes, axis), dims, dtype)

    def value(self, node: Node, dims: tuple[str | None, ...], dtype: torch.dtype) -> _Value:
        axes = tuple(a for a in dims if a is not None)
        if len(set(axes)) != len(axes) or dtype not in _DTYPES:
            raise Unsupported("repeated axes or unsupported dtype")
        node = self.graph.permute(node, axes)
        if node.dtype != _DTYPES[dtype]:
            node = self.graph.cast(node, _DTYPES[dtype])
        return _Value(node, dims)

    def placeholder(self, name: str, input_name: str | None = None) -> _Value:
        if name not in self.inputs:
            raise Unsupported(f"missing TensorSpec for {name!r}")
        input_name = input_name or name
        if not input_name.isidentifier():
            raise Unsupported(f"{name!r} is not a usable input name")
        spec = self.inputs[name]
        if not spec.axes or spec.dtype not in _DTYPES or len(set(spec.axes)) != len(spec.axes):
            raise Unsupported(f"scalar input, invalid dtype or repeated axes for {name!r}")
        if any(a != ROWS and a not in self.graph.sizes for a in spec.axes) or ROWS in spec.axes[1:]:
            raise Unsupported(f"unknown axes or non-leading row axis for {name!r}")
        dims = tuple(None if self.graph.sizes.get(a) == 1 else a for a in spec.axes)
        node = self.graph.input(input_name, tuple(a for a in dims if a is not None), _DTYPES[spec.dtype])
        return _Value(node, dims)

    def binary(self, fn: str, input, other) -> _Value:
        if type(input) is int and type(other) is int and fn != "div":  # static size arithmetic, such as shape[-1] * 2
            return {"add": input + other, "sub": input - other, "mul": input * other}[fn]
        values = [a for a in (input, other) if isinstance(a, _Value)]
        if not values or any(not isinstance(a, _Value) and type(a) not in (float, int) for a in (input, other)):
            raise Unsupported("elementwise operands must be tensors or Python numeric scalars")
        rank = max(len(a.dims) for a in values)
        dims = [None] * rank
        for value in values:
            for i, axis in enumerate((None,) * (rank - len(value.dims)) + value.dims):
                if axis is not None and dims[i] not in (None, axis):
                    raise Unsupported(f"positional broadcast aligns different named axes: {dims[i]} and {axis}")
                if axis is not None:
                    dims[i] = axis
        dtype = functools.reduce(torch.promote_types, (a.dtype for a in values))
        args = [a.node if isinstance(a, _Value) else a for a in (input, other)]
        return self.value(self.graph.pw(fn, *args), tuple(dims), dtype)

    def unary(self, fn: str, input: _Value) -> _Value:
        return self.value(self.graph.pw(fn, input.node), input.dims, input.dtype)

    def square(self, input: _Value) -> _Value:
        return self.binary("mul", input, input)

    def power(self, input: _Value, exponent) -> _Value:
        if exponent != 2:
            raise Unsupported("only square (pow with exponent 2) is supported")
        return self.square(input)

    def silu(self, input: _Value, inplace: bool = False) -> _Value:
        if inplace:
            raise Unsupported("in-place SiLU is not supported")
        return self.unary("silu", input)

    def cast(self, input: _Value, dtype: torch.dtype) -> _Value:
        if dtype not in _DTYPES:
            raise Unsupported("to() supports only fp32, fp16 and bf16 dtype conversions")
        return self.value(input.node, input.dims, dtype)

    def type_as(self, input: _Value, other: _Value) -> _Value:
        return self.cast(input, other.dtype)

    def attribute(self, input: _Value, name: str):
        if name == "dtype":
            return input.dtype
        if name == "shape":  # static sizes; the row dimension has none, so arithmetic on it fails to trace
            return tuple(None if a == ROWS else 1 if a is None else self.graph.sizes[a] for a in input.dims)
        raise Unsupported(f"tensor attribute {name!r} is not supported")

    def reduce(self, kind: str, input: _Value, dim: int, keepdim: bool = False, *, dtype=None) -> _Value:
        dim = _dim(dim, len(input.dims))
        axis = input.dims[dim]
        if axis == ROWS:
            raise Unsupported("reductions over the dynamic row axis are not supported")
        if type(keepdim) is not bool:
            raise Unsupported("keepdim must be static")
        if dtype is not None:
            input = self.cast(input, dtype)
        node = self.graph.reduce(input.node, axis, kind) if axis is not None else input.node
        dims = input.dims[:dim] + ((None,) if keepdim else ()) + input.dims[dim + 1:]
        return self.value(node, dims, input.dtype)

    def unsqueeze(self, input: _Value, dim: int) -> _Value:
        dim = _dim(dim, len(input.dims) + 1)
        return _Value(input.node, input.dims[:dim] + (None,) + input.dims[dim:])

    def transpose(self, input: _Value, dim0: int, dim1: int) -> _Value:
        order = list(range(len(input.dims)))
        dim0, dim1 = _dim(dim0, len(order)), _dim(dim1, len(order))
        order[dim0], order[dim1] = order[dim1], order[dim0]
        return self.permute(input, order)

    def permute(self, input: _Value, *dims) -> _Value:
        if len(dims) == 1 and isinstance(dims[0], (tuple, list)):
            dims = dims[0]
        order = tuple(_dim(d, len(input.dims)) for d in dims)
        if sorted(order) != list(range(len(input.dims))):
            raise Unsupported("permute needs each dimension exactly once")
        return self.value(input.node, tuple(input.dims[d] for d in order), input.dtype)

    def linear(self, input: _Value, weight: _Value, bias=None) -> _Value:
        if (len(input.dims) < 2 or len(weight.dims) != 2 or weight.node.op != "input"
                or ROWS in weight.dims or None in weight.dims or input.dims[-1] != weight.dims[-1]
                or weight.dims[0] in input.dims or input.dtype != weight.dtype):
            raise Unsupported("linear needs a dense [out, in] weight input and matching named input axis and dtype")
        node = self.graph.contract(input.node, weight.node, (weight.dims[-1],))
        dims = input.dims[:-1] + (weight.dims[0],)
        if bias is not None:
            if not isinstance(bias, _Value) or bias.dims != weight.dims[:1] or bias.dtype != input.dtype:
                raise Unsupported("linear bias must match the output axis and dtype")
            node = self.graph.add(node, bias.node)
        return self.value(node, dims, input.dtype)

    def output(self, result) -> None:
        outputs = {"output": result} if isinstance(result, _Value) else result
        if not isinstance(outputs, dict) or not outputs:
            raise Unsupported("return one tensor or a nonempty dictionary of named tensors")
        for name, value in outputs.items():
            if isinstance(value, _Scatter):
                if name != value.target:
                    raise Unsupported(f"return the updated state under its own name {value.target!r}")
                self.graph.output_scatter(name, value.value.node, value.index.node,
                                          accumulate=ACCUMULATE_BITS if value.accumulate else None)
                continue
            if not isinstance(name, str) or not name.isidentifier() or name in self.inputs:
                raise Unsupported("output names must be identifiers distinct from input names")
            if not isinstance(value, _Value) or not value.dims or value.dims[0] != ROWS:
                raise Unsupported("outputs must retain the leading row dimension")
            if value.node.op == "input":
                raise Unsupported("returning an input alias is not supported")
            self.graph.output(name, value.node)


def trace(fn: Callable, *, sizes: dict[str, int], inputs: dict[str, TensorSpec],
          parameters: dict[str, TensorSpec] | None = None) -> Graph:
    """Trace a pure function with explicit tensor arguments into a reusable fusion graph.

    Named axes must agree wherever torch broadcasts dimensions. ``None`` dimensions
    introduced by unsqueeze/keepdim broadcast normally. Outputs are flattened to
    ``[rows, columns]`` by the compiler, as with manually constructed graphs.
    Trace and compile once during bring-up; catch ``Unsupported`` from either step
    to keep the original implementation. No GPU or example tensors are needed.
    """
    parameters = parameters or {}
    if set(parameters) & set(inputs):
        raise Unsupported("parameter and argument names must be distinct")
    lower = _Lower(sizes, inputs | parameters)
    try:
        tracer = fx.Tracer(autowrap_functions=(align,))  # recorded as a call wherever the traced code calls it
        graph = tracer.trace(fn)
        captured = fx.GraphModule(fn if isinstance(fn, torch.nn.Module) else torch.nn.Module(), graph)
    except (fx.proxy.TraceError, TypeError, RuntimeError) as error:
        raise Unsupported(f"FX could not trace the function: {error}") from error
    placeholders = {str(n.target) for n in captured.graph.nodes if n.op == "placeholder"}
    if placeholders != set(inputs):
        raise Unsupported(f"TensorSpec names must match function arguments: {sorted(placeholders)}")
    env = {}
    for node in captured.graph.nodes:
        args = fx.map_arg(node.args, lambda n: env[n])
        kwargs = fx.map_arg(node.kwargs, lambda n: env[n])
        try:
            if node.op == "placeholder":
                env[node] = lower.placeholder(str(node.target))
            elif node.op == "get_attr" and node.target in parameters:
                if not isinstance(fn, torch.nn.Module):
                    raise Unsupported("declared parameters require a torch module")
                parameter = fn.get_parameter(str(node.target))
                spec = parameters[str(node.target)]
                if any(a not in sizes for a in spec.axes):
                    raise Unsupported("parameter dimensions must be declared static axes")
                shape = tuple(sizes[a] for a in spec.axes)
                if not isinstance(parameter, torch.nn.Parameter) or tuple(parameter.shape) != shape or parameter.dtype != spec.dtype:
                    raise Unsupported(f"parameter {node.target} does not match its declared shape and dtype")
                # a submodule's parameter, q_norm.weight, is the kernel input q_norm_weight
                env[node] = lower.placeholder(str(node.target), str(node.target).replace(".", "_"))
            elif node.op == "output":
                lower.output(args[0])
            else:
                handlers = lower.functions if node.op == "call_function" else lower.methods if node.op == "call_method" else {}
                handler = handlers.get(node.target)
                if handler is None:
                    raise Unsupported(f"unsupported {node.op}: {node.target}")
                env[node] = handler(*args, **kwargs)
        except (Unsupported, TypeError, ValueError, AttributeError, AssertionError) as error:
            raise Unsupported(f"FX node {node.name} ({node.target}): {error}") from error
    return lower.graph


__all__ = ["TensorSpec", "align", "trace"]
