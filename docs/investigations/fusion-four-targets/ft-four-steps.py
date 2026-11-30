"""How far apart, in fp16 steps, the generated and library results are over many random inputs at the Flash-Next shapes."""
import os, sys
sys.path.insert(0, os.path.join(os.environ["STAGE"], "tests"))
import torch
from freetoken.fusion import glue
from freetoken.fusion.compile import KernelConfig, compile_graph
from freetoken.fusion.trace import TensorSpec, trace
from freetoken.kernel import ggml
from freetoken.kernel.triton.activation import silu_and_mul
from freetoken.layers.norm import GemmaPlusOneRMSNorm
from freetoken.layers.rotary import RotaryEmbedding
from fusion.test_fusion_glue import _flash_kernel

def steps(a, b):
    def o(t):
        bits = t.contiguous().view(torch.int16).long()
        mag = bits & 0x7FFF
        return torch.where(bits < 0, -mag, mag)
    return (o(a) - o(b)).abs()

def add(hist, d):
    for v, c in zip(*[t.tolist() for t in torch.unique(d[d > 0], return_counts=True)]):
        hist[v] = hist.get(v, 0) + c

W, ROWS = 640, 4
def formula(gu):
    gate, up = gu.chunk(2, dim=-1)
    return (torch.nn.functional.silu(gate.float()) * up.float()).to(gu.dtype)
fl = compile_graph(trace(formula, sizes={"gu": 2 * W}, inputs={"gu": TensorSpec(("m", "gu"), torch.float16)}))
q8 = glue.act_mul_q8_kernel("silu", W, torch.float16)
cfg = [KernelConfig(block_k=256, num_warps=4)]
hist, n, gen_right, lib_right, neither = {}, 0, 0, 0, 0
code_hist, head, nbytes = {}, 0, 0
torch.manual_seed(0)
for i in range(12000):
    gu = torch.randn(ROWS, 2 * W, device="cuda", dtype=torch.float16) * (0.3, 1.0, 3.0, 8.0)[i % 4]
    got, lib = fl({"gu": gu})["output"], silu_and_mul(gu)
    d = steps(got, lib)
    n += d.numel()
    if d.any():
        add(hist, d)
        m = d > 0
        g64 = gu.double()
        exact = (torch.nn.functional.silu(g64[:, :W]) * g64[:, W:]).to(torch.float16)
        ge, le = (got == exact)[m], (lib == exact)[m]
        gen_right += int(ge.sum()); lib_right += int(le.sum()); neither += int((~ge & ~le).sum())
    a = q8({"gu": gu}, cfg)["xq"].view(ROWS, -1, 36)
    b = ggml.quantize_q8_1(lib).view(ROWS, -1, 36)
    nbytes += a.numel()
    head += int((a[..., :4] != b[..., :4]).sum())
    cd = (a[..., 4:].contiguous().view(torch.int8).long() - b[..., 4:].contiguous().view(torch.int8).long()).abs()
    add(code_hist, cd)
print(f"act float: {n} elements, fp16-step histogram of differences {hist}; among them generated correctly rounded {gen_right}, library {lib_right}, neither {neither}")
print(f"act q8_1: {nbytes} bytes, header bytes differing {head}, code difference histogram {code_hist}")

for rows in (1, 4):
    torch.manual_seed(rows)
    hq, hk, hd, rd, P = 16, 2, 256, 64, 4096
    inv = 1.0 / (1e7 ** (torch.arange(0, rd, 2, dtype=torch.float32) / rd))
    fr = torch.arange(P, dtype=torch.float32)[:, None] * inv[None, :]
    cache = torch.cat((fr.cos(), fr.sin()), -1).cuda()
    kern = _flash_kernel(rows)
    rope = RotaryEmbedding(hd, rd, cache, is_neox=True)
    hq_hist, hk_hist, nq, nk = {}, {}, 0, 0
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
        ql, kl = rope.forward(pos, q.view(rows, -1), k2.view(rows, -1))
        dq, dk = steps(got["q_out"], ql), steps(got["k_out"], kl)
        nq += dq.numel(); nk += dk.numel()
        add(hq_hist, dq); add(hk_hist, dk)
    print(f"qk rows={rows}: q {nq} elements, step histogram {hq_hist}; k {nk} elements, step histogram {hk_hist}")
