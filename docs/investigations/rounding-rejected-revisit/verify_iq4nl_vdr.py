"""IQ4_NL down GEMV, VDR=2 against VDR=4 (FT_GGUF_IQ4NL_VDR4), archived flash-next tree: paired graph-replay time and how far apart
the outputs are in fp16 steps."""
import os, statistics, sys
import torch
from freetoken.kernel.gguf import ggml_moe_a8_vec
sys.path.insert(0, os.environ["VERIFY"])
import verify

GGML_IQ4_NL, hidden, inter, topk, experts = 20, 2560, 640, 10, 256
blocks = inter // 32
torch.manual_seed(0)
packed = torch.randint(0, 256, (experts, hidden, blocks, 18), dtype=torch.uint8, device="cuda")
packed[..., :2].copy_(torch.full((experts, hidden, blocks), 0.02, dtype=torch.float16, device="cuda").view(torch.uint8).reshape(experts, hidden, blocks, 2))
packed = packed.reshape(experts, hidden, blocks * 18)
x = torch.randn((topk, inter), dtype=torch.float16, device="cuda")
ids = torch.randperm(experts, device="cuda")[:topk].to(torch.int32)

def run(vdr4):
    os.environ["FT_GGUF_IQ4NL_VDR4"] = "1" if vdr4 else "0"
    return ggml_moe_a8_vec(x, packed, ids, 1, GGML_IQ4_NL, hidden, topk)

def capture(fn):
    fn(); torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        out = fn()
    g.replay(); torch.cuda.synchronize()
    return g, out

ga, oa = capture(lambda: run(False))
gb, ob = capture(lambda: run(True))
samples = ([], [])
for trial in range(15):
    for arm in ((0, 1) if trial % 2 == 0 else (1, 0)):
        g = (ga, gb)[arm]
        s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        s.record()
        for _ in range(500):
            g.replay()
        e.record(); e.synchronize()
        samples[arm].append(s.elapsed_time(e) * 1000 / 500)
a, b = statistics.median(samples[0]), statistics.median(samples[1])
print(f"VDR=2 {a:.2f} us, VDR=4 {b:.2f} us, {a / b:.3f}x; spread VDR=2 {min(samples[0]):.2f}-{max(samples[0]):.2f}, VDR=4 {min(samples[1]):.2f}-{max(samples[1]):.2f}")
rep = None
worst_rel = 0.0
max_abs = 0.0
multi_mag = 0.0
rms = []
for i in range(300):
    x.copy_(torch.randn_like(x) * (0.3, 1.0, 3.0)[i % 3])
    ids.copy_(torch.randperm(experts, device="cuda")[:topk].to(torch.int32))
    ga.replay(); gb.replay(); torch.cuda.synchronize()
    rep = verify.merge(rep, verify.rounding_report(ob, oa))
    d = (ob.double() - oa.double()).abs(); max_abs = max(max_abs, float(d.max())); st = verify.steps(ob, oa); rms.append(float(oa.double().square().mean().sqrt()))
    multi_mag = max(multi_mag, float(oa.abs()[st > 1].max()) if (st > 1).any() else 0.0)
    worst_rel = max(worst_rel, float(((ob.double() - oa.double()).abs() / oa.double().abs().clamp_min(1e-3)).max()))
print("max abs difference", max_abs, "largest |output| among multi-step differences", multi_mag, "output rms min/max", min(rms), max(rms))
print(rep, "worst relative difference", worst_rel, "output magnitude", float(oa.abs().max()))
