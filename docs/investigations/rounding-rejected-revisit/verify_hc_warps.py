"""Warp count for the current tree's hand hyper-connection kernels at prefill row counts: paired graph-replay time against the
default four warps, and how far apart the fp16 outputs are (freetoken.fusion.verify)."""
import statistics
import torch
from freetoken.fusion import verify
from freetoken.kernel.triton import hc

HIDDEN, HC, EPS = 2560, 4, 1e-6
DIM = HIDDEN * HC

def capture(fn):
    fn(); torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        out = fn()
    g.replay(); torch.cuda.synchronize()
    return g, out

def paired(ga, gb, repeats=300, trials=11):
    s = ([], [])
    for t in range(trials):
        for arm in ((0, 1) if t % 2 == 0 else (1, 0)):
            a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            a.record()
            for _ in range(repeats):
                (ga, gb)[arm].replay()
            b.record(); b.synchronize()
            s[arm].append(a.elapsed_time(b) * 1000 / repeats)
    return statistics.median(s[0]), statistics.median(s[1])

def norm(x, w, y, warps):
    hc._grouped_gemma_rmsnorm_kernel[(x.shape[0] * HC,)](x, w, y, x.stride(0), y.stride(0), DIM, HC, W_SHARED=False, EPS=EPS,
                                                         launch_pdl=False, num_warps=warps)
    return y

def combine_norm(R, blk, s, w, out, y, warps):
    hc._hc_combine_norm_kernel[(R.shape[0], HC)](blk, R, s, w, out, y, blk.stride(0), R.stride(0), s.stride(0), out.stride(0),
                                                 y.stride(0), HIDDEN, HC, W_SHARED=False, EPS=EPS, BLOCK_SIZE=512, launch_pdl=False,
                                                 num_warps=warps)
    return out, y

print(torch.cuda.get_device_name(0))
for rows in (32, 256, 512, 1024, 2048):
    torch.manual_seed(rows)
    x = torch.randn(rows, DIM, device="cuda", dtype=torch.float16)
    w = torch.randn(DIM, device="cuda", dtype=torch.float16) * 0.1
    blk = torch.randn(rows, HIDDEN, device="cuda", dtype=torch.float16)
    s = torch.randn(rows, HC, device="cuda", dtype=torch.float16)
    exact = (lambda d: d * torch.rsqrt(d.view(rows, HC, HIDDEN).square().mean(-1, keepdim=True).expand(-1, -1, HIDDEN).reshape(rows, DIM) + EPS)
             * (1 + w.double()))(x.double())
    ys = {wp: torch.empty_like(x) for wp in (1, 2, 4, 8)}
    graphs = {wp: capture(lambda wp=wp: norm(x, w, ys[wp], wp))[0] for wp in ys}
    for wp in (1, 2, 8):
        a, b = paired(graphs[4], graphs[wp])
        r = verify.rounding_report(ys[wp], ys[4], exact)
        print(f"grouped_norm rows={rows} warps={wp}: {a:.2f} -> {b:.2f} us ({a / b:.3f}x); {r['differing']}/{r['elements']} differ, "
              f"steps {r['histogram']}, correctly rounded: this {r['got_correct']}, four warps {r['want_correct']}")
    outs = {wp: (torch.empty_like(x), torch.empty_like(x)) for wp in (1, 2, 4, 8)}
    graphs = {wp: capture(lambda wp=wp: combine_norm(x, blk, s, w, *outs[wp], wp))[0] for wp in outs}
    for wp in (1, 2, 8):
        a, b = paired(graphs[4], graphs[wp])
        r = verify.rounding_report(outs[wp][1], outs[4][1])
        same = bool((outs[wp][0] == outs[4][0]).all())
        print(f"combine_norm rows={rows} warps={wp}: {a:.2f} -> {b:.2f} us ({a / b:.3f}x); residual identical {same}; norm "
              f"{r['differing']}/{r['elements']} differ, steps {r['histogram']}")
