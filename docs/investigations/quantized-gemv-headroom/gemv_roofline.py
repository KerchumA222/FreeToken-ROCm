"""ggml's vector kernel by weight format and row count: time and effective bandwidth (packed weight bytes / time).
If four rows cost about what one row does, the kernel is waiting on memory; if they cost much more, it is decoding the weights
again for every row."""
import torch
from freetoken.fusion import tune
from freetoken.kernel import ggml
from freetoken.layers.quantization.ggml_types import pad_rows, row_bytes

SHAPES = {"attn_qkv 2560->10240": (10240, 2560), "ssm_out 6144->2560": (2560, 6144), "attn_gate 2560->6144": (6144, 2560),
          "shexp gate 2560->640": (640, 2560)}
TYPES = {"Q6_K": 14, "Q5_K": 13, "Q4_K": 12, "IQ4_XS": 23, "IQ4_NL": 20, "Q8_0": 8}
COPIES = 12
print(torch.cuda.get_device_name(0))
big = torch.empty(512 << 20, dtype=torch.uint8, device="cuda"); dst = torch.empty_like(big)
us = tune.time_us(lambda: dst.copy_(big), repeats=20)
print(f"device copy of 512 MB: {us:.0f} us, {2 * 512 * 1.048576 / us * 1e3:.0f} GB/s read+write")
del big, dst
for sname, (n, k) in SHAPES.items():
    for tname, t in TYPES.items():
        try:
            rb = row_bytes(t, k)
        except Exception:
            continue
        ws = []
        for _ in range(COPIES):
            w = torch.randint(0, 256, (n + pad_rows(t, k), rb), dtype=torch.uint8, device="cuda")
            w[n:] = 0
            ws.append(w)
        line = f"{sname:24s} {tname:7s} {n * rb / 1e6:6.2f} MB:"
        base = None
        for rows in (1, 2, 4, 8):
            if not ggml.uses_mmvq(t, rows):
                line += f"  {rows}r n/a"; continue
            x = torch.randn(rows, k, device="cuda", dtype=torch.float16)
            xq = ggml.quantize_q8_1(x)
            outs = [torch.empty(rows, n, device="cuda", dtype=torch.float16) for _ in ws]
            us = tune.time_us(lambda: [ggml.mul_mat(w[:n], t, x, out=o, xq=xq) for w, o in zip(ws, outs)]) / COPIES
            base = base or us
            line += f"  {rows}r {us:6.1f} us {n * rb / us / 1e3:4.0f} GB/s ({us / base:.2f}x)"
        print(line, flush=True)
        del ws
