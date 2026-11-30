"""The boundary kernels with the block input also written as q8_1 blocks, against the same kernels plus a quantize launch."""
import torch
from freetoken.fusion import reference, tune, verify
from freetoken.fusion.hc import boundary_kernels, default_configs
from freetoken.fusion.compile import KernelConfig
from freetoken.kernel import ggml

HIDDEN, HC, LOWRANK, PAD, EPS, DT = 2560, 4, 320, 12, 1e-6, torch.float16
rand = lambda *s, scale=1.0: (torch.randn(*s, device="cuda") * scale).to(DT)
print(torch.cuda.get_device_name(0))
for combine in (True, False):
    for rows in (1, 2, 4):
        torch.manual_seed(rows)
        R, y, s = rand(rows, HC * HIDDEN), rand(rows, HIDDEN), rand(rows, HC)
        feeds = []
        for _ in range(16):
            w_down = rand(LOWRANK + HC + PAD, HC * HIDDEN, scale=0.02); w_down[LOWRANK + HC:] = 0
            feeds.append({"R": R, "w_norm": rand(HC * HIDDEN, scale=0.1), "w_down": w_down, "w_up": rand(HC * HIDDEN, LOWRANK, scale=0.05)}
                         | ({"y": y, "s_prev": s} if combine else {}))
        args = (HIDDEN, HC, LOWRANK, PAD, EPS, DT, combine, True)
        plain = {"split": boundary_kernels(*args, True), "prepass": boundary_kernels(*args, False)}
        fused = {"split": boundary_kernels(*args, True, None, True), "prepass": boundary_kernels(*args, False, None, True)}
        starts = lambda vs: {n: default_configs(c) for n, c in vs.items()}
        pn, pc, _ = tune.tune(plain, feeds, rows, starts(plain), save=False, log=None)
        def q8starts():
            out = {}
            for n, c in fused.items():
                cfgs = default_configs(c); cfgs[-1] = KernelConfig(block_n=32, block_k=64, num_warps=2); out[n] = cfgs
            return out
        fn, fc, fused_us = tune.tune(fused, feeds, rows, q8starts(), save=False, log=None)
        base_us = tune.time_us(lambda: [ggml.quantize_q8_1(plain[pn](f, pc)["x"]) for f in feeds]) / len(feeds)
        plain_us = tune.time_us(lambda: [plain[pn](f, pc) for f in feeds]) / len(feeds)
        out = fused[fn](feeds[0], fc)
        reference.check(fused[fn].plan.graph, out, feeds[0])
        want = ggml.quantize_q8_1(out["x"])
        worst, frac = reference.q8_code_delta(out["xq"], want)
        head = int((out["xq"].view(rows, -1, 36)[..., :4] != want.view(rows, -1, 36)[..., :4]).sum())
        print(f"combine={combine} rows={rows}: boundary {plain_us:.2f} us, + quantize launch {base_us:.2f} us, with q8 output {fused_us:.2f} us "
              f"({base_us / fused_us:.3f}x, saves {base_us - fused_us:.2f} us); up tile {[(c.block_n, c.block_k, c.num_warps) for c in fc][-1]} "
              f"vs {[(c.block_n, c.block_k, c.num_warps) for c in pc][-1]}; codes differing {frac * want.numel():.0f} (max {worst}), header bytes {head}", flush=True)
