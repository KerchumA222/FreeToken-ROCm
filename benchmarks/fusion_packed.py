"""Compare native HIP, Triton and ggml for a packed GEMV with fused glue.

Default schedules, reused synthetic weights, graph replay. The ggml arm also
quantizes activations; generated arms retain float activations. No serving change.
"""

import argparse
import importlib.util
import json
import os
import statistics
import sys
from pathlib import Path

import torch

from freetoken.fusion import reference, tune
from freetoken.fusion.compile import KernelConfig, compile_graph, compile_variants
from freetoken.fusion.ir import Graph, WEIGHT_BYTES
from freetoken.kernel import ggml


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--shared-down', action='store_true')
    parser.add_argument('--auto-select', action='store_true')
    parser.add_argument('--prepare-only', action='store_true')
    parser.add_argument('--auto-runs', type=int, default=3)
    parser.add_argument('--baseline-compiler', type=Path, help='compare a previous compile.py on the same shared graph')
    parser.add_argument('--paired-trials', type=int, default=5)
    parser.add_argument('--native-global', action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument('--native-groups', type=int, choices=[1, 2, 4, 8], default=4)
    parser.add_argument('--native-lanes', type=int, choices=[16, 32, 64], default=32)
    parser.add_argument('--native-columns', type=int, choices=[1, 2, 4, 8], default=2)
    parser.add_argument('--copies', type=int, default=8)
    parser.add_argument('--weights', type=Path)
    parser.add_argument('--formats', nargs='+', choices=list(WEIGHT_BYTES), default=['q8_0', 'q4_1'])
    parser.add_argument('--rows', nargs='+', type=int, default=[1, 4])
    parser.add_argument('--n', type=int, default=64)
    parser.add_argument('--k', type=int, default=2560)
    parser.add_argument('--dtype', choices=['float16', 'bfloat16'], default='float16')
    parser.add_argument('--json', type=Path, required=True)
    args = parser.parse_args()
    if args.baseline_compiler and (not args.shared_down or args.auto_select):
        parser.error('--baseline-compiler requires --shared-down without --auto-select')
    if (args.auto_select and not args.shared_down) or (args.prepare_only and not args.auto_select):
        parser.error("auto-select requires shared-down; prepare-only requires auto-select")
    if args.copies < 1 or args.paired_trials < 1:
        parser.error("copies and paired-trials must be positive")
    if args.shared_down:
        if os.environ.get("FT_NATIVE_SHARED_DOWN") != "1":
            parser.error("--shared-down requires FT_NATIVE_SHARED_DOWN=1 to validate model dispatch")
        return shared_down(args)
    dtype = getattr(torch, args.dtype)
    dt = 'f16' if dtype == torch.float16 else 'bf16'
    records = []
    torch.manual_seed(127)
    for kind in args.formats:
        g = Graph({'n': args.n, 'k': args.k})
        x = g.input('x', ('m', 'k'), dt)
        activation = g.cast(g.silu(x), dt)
        weight = g.input('w', ('n', 'k'), kind)
        residual = g.input('residual', ('m', 'n'), dt)
        projected = g.cast(g.contract(activation, weight, ('k',)), dt)
        g.output('y', g.add(projected, residual), dt)
        variants = compile_variants(g, native=True)
        native, triton = variants['hip'], variants['triton']
        raw = torch.randint(0, 256, (args.n, args.k // 32, WEIGHT_BYTES[kind]), device='cuda', dtype=torch.uint8)
        scale = torch.full((args.n, args.k // 32, 1), .01, device='cuda', dtype=torch.float16)
        raw[..., :2] = scale.view(torch.uint8)
        if kind.endswith('_1'):
            raw[..., 2:4] = (-scale).view(torch.uint8)
        packed = raw.reshape(args.n, -1)
        ggml_type = {'q8_0': 8, 'q4_0': 2, 'q4_1': 3, 'q5_0': 6, 'q5_1': 7, 'iq4_nl': 20}[kind]
        for rows in args.rows:
            feed = {'x': torch.randn(rows, args.k, device='cuda', dtype=dtype), 'w': packed,
                    'residual': torch.randn(rows, args.n, device='cuda', dtype=dtype)}
            cfg = [KernelConfig(block_n=4, block_k=256, num_warps=2)]
            reference.check(g, native(feed), feed, rtol=2e-3, atol=2e-3)
            reference.check(g, triton(feed, cfg), feed, rtol=2e-3, atol=2e-3)

            def hand():
                act = torch.nn.functional.silu(feed['x'])
                return ggml.mul_mat(packed, ggml_type, act) + feed['residual']

            times = {}
            for name, fn in [('native', lambda: native(feed)), ('triton', lambda: triton(feed, cfg)), ('ggml', hand)]:
                times[name] = tune.time_us(lambda: [fn() for _ in range(16)]) / 16
            row = dict(format=kind, dtype=args.dtype, rows=rows, n=args.n, k=args.k, **times)
            records.append(row)
            args.json.write_text(json.dumps(records, indent=2) + '\n')
            print(json.dumps(row), flush=True)


@torch.inference_mode()
def shared_down(args):
    from freetoken.distributed import set_tp_info, try_get_tp_info
    if try_get_tp_info() is None:
        set_tp_info(0, 1)
    from freetoken.fusion import glue
    from freetoken.layers.linear import LinearReplicated
    from freetoken.layers.quantization.linear.base import LinearConfig
    from freetoken.layers.quantization.linear.gguf import GGUFLinearMethod
    from freetoken.layers.quantization.ggml_types import Segment, segment_param
    from freetoken.layers.quantization.requant import quantize_iq4_nl
    from freetoken.kernel.triton.activation import silu_and_mul

    dtype = getattr(torch, args.dtype)
    torch.manual_seed(221)
    payload = torch.load(args.weights, map_location='cpu', weights_only=True) if args.weights else None
    if payload:
        args.n, args.k = payload['n'], payload['k']
    layers = []
    for _ in range(args.copies):
        layer = LinearReplicated(args.k, args.n, False)
        layer.quant_method = GGUFLinearMethod(LinearConfig(args.k, args.n))
        layer._ggml_segments = [Segment(20, 0, 1, 0, args.n)]
        setattr(layer, segment_param(0), payload['w'].cuda().clone() if payload else quantize_iq4_nl(torch.randn(args.n, args.k, device='cuda') * .03))
        layers.append(layer)
    def existing(layer, feed):
        out = glue.act_mul_then_down(feed['gu'], layer, 'silu')
        return out if out is not None else layer.forward(silu_and_mul(feed['gu']))

    if args.baseline_compiler:
        spec = importlib.util.spec_from_file_location('freetoken.fusion._comparison_baseline', args.baseline_compiler)
        baseline = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = baseline
        spec.loader.exec_module(baseline)
        graph = glue.shared_down_binding(layers[0], dtype, torch.device('cuda', torch.cuda.current_device()))[0].graph
        variants = {'before': baseline.compile_graph(graph), 'generated': compile_graph(graph),
                    'split': compile_graph(graph, split_prologue=True),
                    'native': glue.native_shared_down_kernel(args.k, args.n, dtype, torch.cuda.current_device())}
        records = []
        for rows in args.rows:
            feeds = [{'gu': torch.randn(rows, 2 * args.k, device='cuda', dtype=dtype),
                      'w': getattr(layer, segment_param(0))[:args.n]} for layer in layers]
            configs = {}
            for name, compiled in variants.items():
                configs[name], _ = tune.tune_variant(compiled, feeds, start=tune.minimum_configs(compiled, rows),
                                                    batch=max(1, 64 // len(feeds)))
                for feed in feeds:
                    reference.check(graph, compiled(feed, configs[name]), feed, rtol=2e-3, atol=2e-3)
            times = {name: [] for name in (*variants, 'existing')}
            for pair in range(args.paired_trials):
                for name in (list(times) if pair % 2 == 0 else list(reversed(times))):
                    if name == 'existing':
                        call = lambda i: existing(layers[i % len(layers)], feeds[i % len(feeds)])
                    else:
                        call = lambda i: variants[name](feeds[i % len(feeds)], configs[name])
                    times[name].append(tune.time_us(lambda: [call(i) for i in range(64)]) / 64)
            records.append(dict(rows=rows, n=args.n, k=args.k, copies=args.copies, captured_calls=64,
                                gpu=torch.cuda.get_device_name(), dtype=args.dtype, paired_us=times,
                                configs={name: [vars(c) for c in cfg] for name, cfg in configs.items()},
                                tensor=payload['tensor'] if payload else 'synthetic'))
            args.json.write_text(json.dumps(records, indent=2) + '\n')
            print(json.dumps(records[-1]), flush=True)
        return

    if args.auto_select:
        from freetoken.fusion.backend import PreparedRegion
        binding = glue.shared_down_binding(layers[0], dtype, torch.device('cuda', torch.cuda.current_device()))
        region = PreparedRegion(binding[0].graph)
        examples = {rows: [{'gu': torch.randn(rows, 2 * args.k, device='cuda', dtype=dtype),
                           'w': getattr(layer, segment_param(0))[:args.n]} for layer in layers] for rows in args.rows}
        by_weight = {getattr(layer, segment_param(0)).data_ptr(): layer for layer in layers}
        def fallback(feed):
            return {'output': existing(by_weight[feed['w'].data_ptr()], feed)}
        if args.prepare_only:
            region.prepare(torch.device('cuda', torch.cuda.current_device()), examples=[f[0] for f in examples.values()])
            payload = None
        else:
            payload = region.autotune(examples, fallback, runs=args.auto_runs, pairs=args.paired_trials, log=print)
        selections = {}
        for rows, feeds in examples.items():
            chosen = region.choice(feeds[0])
            result = region(feeds[0])
            model_result = glue.native_shared_down(feeds[0]['gu'], layers[0])
            assert (model_result is not None) == (chosen is not None)
            if chosen is not None:
                torch.testing.assert_close(model_result, result['output'], rtol=0, atol=0)
                assert result is not None
                reference.check(region.graph, result, feeds[0], rtol=2e-3, atol=2e-3)
                selections[rows] = dict(key=chosen[0].key, backend='hip' if getattr(chosen[0].built[0], 'native', False) else 'triton')
            else:
                assert result is None
                selections[rows] = dict(backend='fallback')
        args.json.write_text(json.dumps(dict(measurements=payload, selections=selections, report=region.report), indent=2) + '\n')
        print(json.dumps(selections), flush=True)
        return

    native = glue.native_shared_down_kernel(args.k, args.n, dtype, torch.cuda.current_device(), args.native_columns, args.native_lanes, args.native_groups, args.native_global)
    records = []
    for rows in args.rows:
        feeds = [{'gu': torch.randn(rows, 2 * args.k, device='cuda', dtype=dtype),
                  'w': getattr(layer, segment_param(0))[:args.n]} for layer in layers]
        for feed, layer in zip(feeds, layers):
            reference.check(native.graph, native(feed), feed, rtol=2e-3, atol=2e-3)
            expected = existing(layer, feed)
            actual = native(feed)['output']
            torch.testing.assert_close(actual.float(), expected.float(), rtol=.05,
                                       atol=.05 * float(expected.abs().max()))
        configs, native_us = tune.tune_variant(native, feeds)
        times = {'native': [], 'existing': []}
        calls = {'native': lambda: [native(feed, configs) for feed in feeds],
                 'existing': lambda: [existing(layer, feed) for layer, feed in zip(layers, feeds)]}
        for trial in range(args.paired_trials):
            for name in (('native', 'existing') if trial % 2 == 0 else ('existing', 'native')):
                times[name].append(tune.time_us(calls[name]) / len(feeds))
        native_us, library_us = statistics.median(times['native']), statistics.median(times['existing'])
        tune.record(native, rows, configs, native_us)
        tune.record_library([native], rows, library_us)
        dispatched = glue.native_shared_down(feeds[0]['gu'], layers[0]) if args.native_columns == 2 and args.native_lanes == 32 and args.native_groups == 4 and args.native_global else None
        selected = tune.select_measured(native, rows) is not None
        model_choice = None
        if args.native_columns == 2 and args.native_lanes == 32 and args.native_groups == 4 and args.native_global:
            binding = glue.shared_down_binding(layers[0], dtype, feeds[0]['gu'].device)
            model_choice = binding[0].choice(feeds[0])
            assert (dispatched is not None) == (model_choice is not None)
        if dispatched is not None:
            torch.testing.assert_close(dispatched, model_choice[0](feeds[0], model_choice[1])['output'], rtol=0, atol=0)
        row = dict(rows=rows, n=args.n, k=args.k, copies=args.copies, dtype=args.dtype, columns_per_lane=args.native_columns, lanes=args.native_lanes, groups=args.native_groups, global_activation=args.native_global,
                   gpu=torch.cuda.get_device_name(), native_us=native_us, library_us=library_us,
                   selected=selected, model_selected=model_choice[0].key if model_choice else None, key=native.key, paired_us=times, tensor=payload['tensor'] if payload else 'synthetic')
        records.append(row)
        args.json.write_text(json.dumps(records, indent=2) + '\n')
        print(json.dumps(row), flush=True)


if __name__ == '__main__':
    main()
