"""Are the multi-step q/k differences explained by one fp16 step of a rotary operand (cancellation in x*cos + rot*sin)?"""
import os, sys
sys.path.insert(0, os.path.join(os.environ["STAGE"], "tests"))
import torch
from freetoken.layers.norm import GemmaPlusOneRMSNorm
from freetoken.layers.rotary import RotaryEmbedding
from fusion.test_fusion_glue import _flash_kernel

def steps(a, b):
    def o(t):
        bits = t.contiguous().view(torch.int16).long()
        mag = bits & 0x7FFF
        return torch.where(bits < 0, -mag, mag)
    return (o(a) - o(b)).abs()

def ulp16(v):  # spacing of fp16 at |v|
    v = v.abs().double().clamp_min(2.0 ** -14)
    return torch.exp2(torch.floor(torch.log2(v)) - 10)

rows, hq, hk, hd, rd, P = 4, 16, 2, 256, 64, 4096
torch.manual_seed(4)
inv = 1.0 / (1e7 ** (torch.arange(0, rd, 2, dtype=torch.float32) / rd))
fr = torch.arange(P, dtype=torch.float32)[:, None] * inv[None, :]
cache = torch.cat((fr.cos(), fr.sin()), -1).cuda()
kern = _flash_kernel(rows)
rope = RotaryEmbedding(hd, rd, cache, is_neox=True)
tot = dict(n=0, diff=0, multi=0, multi_outside_rotary=0, single_outside=0, over_bound=0)
worst = 0.0
for i in range(3000):
    s = (0.5, 2.0, 6.0)[i % 3]
    qg = torch.randn(rows, hq, 2 * hd, device="cuda", dtype=torch.float16) * s
    k = torch.randn(rows, hk, hd, device="cuda", dtype=torch.float16) * s
    wq = torch.randn(hd, device="cuda", dtype=torch.float16) * (0.1, 1.0, 4.0)[i % 3]
    wk = torch.randn(hd, device="cuda", dtype=torch.float16) * (0.1, 1.0, 4.0)[i % 3]
    pos = torch.randint(0, P, (rows,), device="cuda")
    got = kern({"q": qg.flatten(1), "k": k.flatten(1), "cos_sin": cache, "positions": pos, "q_norm_weight": wq, "k_norm_weight": wk})
    qn, kn = GemmaPlusOneRMSNorm(hd, 1e-6), GemmaPlusOneRMSNorm(hd, 1e-6)
    qn.weight, kn.weight = wq, wk
    q, k2 = qg[..., :hd].contiguous(), k.clone()
    qn.forward_inplace(q); kn.forward_inplace(k2)
    qnorm, knorm = q.clone(), k2.clone()  # the library's normed operands, fp16
    ql, kl = rope.forward(pos, q.view(rows, -1), k2.view(rows, -1))
    for g, l, nrm, h in ((got["q_out"], ql, qnorm, hq), (got["k_out"], kl, knorm, hk)):
        g, l = g.view(rows, h, hd), l.view(rows, h, hd)
        d = steps(g, l)
        tot["n"] += d.numel(); tot["diff"] += int((d > 0).sum()); tot["multi"] += int((d > 1).sum())
        tot["multi_outside_rotary"] += int((d[..., rd:] > 1).sum()); tot["single_outside"] += int((d[..., rd:] == 1).sum())
        xr = nrm[..., :rd]
        partner = torch.cat((xr[..., rd // 2:], xr[..., :rd // 2]), -1)
        bound = 1.5 * (ulp16(xr) + ulp16(partner))  # one step of each operand, plus the result's own rounding
        ad = (g[..., :rd].double() - l[..., :rd].double()).abs()
        m = d[..., :rd] > 0
        tot["over_bound"] += int((ad[m] > bound[m]).sum())
        if m.any():
            worst = max(worst, float((ad[m] / bound[m]).max()))
print(tot, "worst difference / bound", round(worst, 3))
