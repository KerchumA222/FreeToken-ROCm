"""Recognize fusion opportunities from tensor dependencies, independent of model names."""

from .ir import ROWS, WEIGHT_DTYPES, Graph


def opportunities(graph: Graph) -> list[dict]:
    from .compile import MAX_STATIC

    live = graph.live()
    users = graph.users()
    live_ids = {node.id for node in live}
    found = []
    softmax_roots = set()
    reduction_axes = {}
    for node in live:
        if node.op == "contract" and node.args[1].dtype in WEIGHT_DTYPES:
            found.append(dict(kind="packed_contraction", root=node.id, format=node.args[1].dtype,
                              fused_prologue=node.args[0].op != "input"))
        incoming = set().union(*(reduction_axes[a.id] for a in node.args))
        if node.op == "reduce" and graph.sizes[node.attr["axis"]] > MAX_STATIC:
            axis = node.attr["axis"]
            if incoming - {axis}:
                found.append(dict(kind="reduction_axis_boundary", root=node.id, axis=axis,
                                  upstream_axes=sorted(incoming - {axis})))
            incoming.add(axis)
            leaves, pending, seen = set(), list(node.args), set()
            while pending:
                value = pending.pop()
                if value.id in seen:
                    continue
                seen.add(value.id)
                if value.op == "input":
                    if axis in value.axes and value.axes[-1] != axis and value.axes[-1] in node.axes:
                        leaves.add(value.axes[-1])
                else:
                    pending.extend(value.args)
            if leaves:
                found.append(dict(kind="strided_reduction", root=node.id, axis=axis, contiguous_axes=sorted(leaves)))
        reduction_axes[node.id] = incoming
        if node.op == "pw" and node.attr["fn"] == "div":
            numerator, denominator = node.args
            if (numerator.op == "pw" and numerator.attr["fn"] == "exp"
                    and denominator.op == "reduce" and denominator.attr["kind"] == "sum"
                    and denominator.args[0] is numerator):
                shifted = numerator.args[0]
                if shifted.op == "pw" and shifted.attr["fn"] == "sub":
                    maximum = shifted.args[1]
                    if (maximum.op == "reduce" and maximum.attr["kind"] == "max"
                            and maximum.args[0] is shifted.args[0] and maximum.attr["axis"] == denominator.attr["axis"]):
                        found.append(dict(kind="stable_softmax", root=node.id, axis=maximum.attr["axis"]))
                        softmax_roots.add(node.id)
        if node.op == "reduce" and node.attr["kind"] == "sum":
            product = node.args[0]
            if product.op == "pw" and product.attr["fn"] == "mul":
                for operand in product.args:
                    value = operand.args[0] if operand.op == "cast" else operand
                    if value.id in softmax_roots and value.args[1].attr["axis"] == node.attr["axis"]:
                        found.append(dict(kind="softmax_weighted_reduction", root=node.id, axis=node.attr["axis"]))
        if node.op == "reduce" and node.attr["kind"] == "mean":
            square = node.args[0]
            if square.op == "pw" and square.attr["fn"] == "mul" and square.args[0] is square.args[1]:
                centered = square.args[0]
                if centered.op == "pw" and centered.attr["fn"] == "sub":
                    mean = centered.args[1]
                    if (mean.op == "reduce" and mean.attr["kind"] == "mean" and mean.args[0] is centered.args[0]
                            and mean.attr["axis"] == node.attr["axis"]):
                        found.append(dict(kind="centered_variance", root=node.id, axis=node.attr["axis"]))
        if node.op == "reduce":
            scalar = not any(axis != ROWS for axis in node.axes)
            pending = list(users[node.id])
            epilogue = set()
            while pending:
                user = pending.pop()
                if user.id not in live_ids or user.id in epilogue or user.op not in ("pw", "cast", "permute", "q8"):
                    continue
                epilogue.add(user.id)
                pending.extend(users[user.id])
            if scalar or epilogue:
                found.append(dict(kind="scalar_row_reduction" if scalar else "reduction_epilogue",
                                  root=node.id, fused_users=sorted(epilogue), axis=node.attr["axis"]))
        if node.op == "pw" and node.attr["fn"] in ("minimum", "maximum") and node.args[1].op == "const":
            found.append(dict(kind="bounded_pointwise", root=node.id, bound=node.args[1].attr["value"]))
        if node.op == "q8":
            found.append(dict(kind="quantized_output_epilogue", root=node.id, producer=node.args[0].id))
    return found


__all__ = ["opportunities"]
