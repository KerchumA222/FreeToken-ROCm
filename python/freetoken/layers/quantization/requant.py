"""Requantize packed GGUF rows to another ggml format at load, and keep the result on disk.

The decode kernels are bound by how many packed weight bytes they read, so a matrix in fewer bits is a faster matrix. These
quantizers run on the GPU from the model's own weights, a chunk of rows at a time, so any GGUF can be served in a cheaper format
without shipping a second file. ``cached_requantize`` stores the result under ``FT_REQUANT_CACHE`` (default
``~/.cache/freetoken/requant``), keyed by the tensor's shape, types and complete packed bytes: the first load of a model pays, later
loads read the file.
"""

from __future__ import annotations

from pathlib import Path

import torch

Q4_0, Q2_0_SYM = 2, 43



def quantize_q4_0(x: torch.Tensor) -> torch.Tensor:
    """``x [rows, k]`` float as ggml Q4_0 rows (blocks of 32: an fp16 scale, then 16 bytes of two nibbles), as llama.cpp's
    reference quantizer: the scale is the block's largest-magnitude value over -8."""
    rows, k = x.shape
    b = x.float().view(rows, k // 32, 32)
    peak = b.gather(-1, b.abs().argmax(-1, keepdim=True))
    d = (peak / -8.0).to(torch.float16)
    inv = torch.where(d == 0, 0.0, 1.0 / d.float())
    q = (b * inv).round().add_(8).clamp_(0, 15).to(torch.uint8)
    qs = q[..., :16] | (q[..., 16:] << 4)
    return torch.cat([d.view(torch.uint8).view(rows, k // 32, 2), qs], dim=-1).reshape(rows, -1)


def quantize_q2_0_sym(x: torch.Tensor, steps: int = 12) -> torch.Tensor:
    """``x [rows, k]`` float as FreeToken's symmetric Q2_0 rows (blocks of 64: an fp16 scale ``d``, then 2-bit codes meaning
    ``-3d, -d, d, 3d``). The scale is searched per block for the least squared error; clipping the largest values is usually
    better than spending the whole range on them."""
    rows, k = x.shape
    b = x.float().view(rows, k // 64, 64)
    amax = b.abs().amax(-1, keepdim=True)
    best_err = torch.full_like(amax, float("inf"))
    best_d = torch.zeros_like(amax, dtype=torch.float16)
    best_c = torch.zeros(b.shape, dtype=torch.uint8, device=x.device)
    for i in range(steps):
        d = (amax * (0.3 + 0.7 * i / (steps - 1)) / 3.0).to(torch.float16)
        df = d.float()
        c = torch.where(df == 0, 1.0, ((b / df + 3.0) * 0.5).round()).clamp_(0, 3)
        err = ((2.0 * c - 3.0) * df - b).square().sum(-1, keepdim=True)
        better = err < best_err
        best_err = torch.where(better, err, best_err)
        best_d = torch.where(better, d, best_d)
        best_c = torch.where(better, c.to(torch.uint8), best_c)
    c = best_c.view(rows, k // 64, 16, 4)
    qs = c[..., 0] | (c[..., 1] << 2) | (c[..., 2] << 4) | (c[..., 3] << 6)
    return torch.cat([best_d.view(torch.uint8).view(rows, k // 64, 2), qs], dim=-1).reshape(rows, -1)


IQ4_NL_VALUES = (-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113)  # ggml's kvalues_iq4nl


def quantize_iq4_nl(x: torch.Tensor, steps: int = 10) -> torch.Tensor:
    """``x [rows, k]`` float as ggml IQ4_NL rows (blocks of 32: an fp16 scale ``d``, then 16 bytes of two 4-bit indices into a
    fixed non-linear codebook, value ``d * codebook[i]``). The codebook is denser near zero, which suits weights better than
    Q4_0's even steps at the same 4.5 bits. Per block the scale is searched over both signs (the codebook is not symmetric) and
    refined once by least squares for the chosen indices."""
    rows, k = x.shape
    b = x.float().view(rows, k // 32, 32)
    code = torch.tensor(IQ4_NL_VALUES, dtype=torch.float32, device=x.device)
    mids = (code[1:] + code[:-1]) * 0.5
    amax = b.abs().amax(-1, keepdim=True)
    best_err = torch.full_like(amax, float("inf"))
    best_d = torch.zeros_like(amax, dtype=torch.float16)
    best_i = torch.full(b.shape, 8, dtype=torch.uint8, device=x.device)  # index 8 is the codebook's smallest value

    def consider(d16):
        nonlocal best_err, best_d, best_i
        d = d16.float()
        idx = torch.bucketize(torch.where(d == 0, 0.0, b / d), mids)
        err = (d * code[idx] - b).square().sum(-1, keepdim=True)
        better = err < best_err
        best_err, best_d = torch.where(better, err, best_err), torch.where(better, d16, best_d)
        best_i = torch.where(better, idx.to(torch.uint8), best_i)
        return idx

    for sign in (1.0, -1.0):
        for i in range(steps):
            d16 = (sign * amax / (92.0 + 56.0 * i / (steps - 1))).to(torch.float16)
            c = code[consider(d16)]
            consider(((b * c).sum(-1, keepdim=True) / c.square().sum(-1, keepdim=True).clamp_min(1e-30)).to(torch.float16))
    qs = best_i[..., :16] | (best_i[..., 16:] << 4)
    return torch.cat([best_d.view(torch.uint8).view(rows, k // 32, 2), qs], dim=-1).reshape(rows, -1)


IQ4_NL = 20
FORMATS = {"q4_0": Q4_0, "q2_0": Q2_0_SYM, "iq4_nl": IQ4_NL}
_QUANTIZERS = {Q4_0: (quantize_q4_0, 32), Q2_0_SYM: (quantize_q2_0_sym, 64), IQ4_NL: (quantize_iq4_nl, 32)}


def requantize(w: torch.Tensor, src_type: int, k: int, dst_type: int, chunk_rows: int = 4096) -> torch.Tensor:
    """Packed ggml rows ``w [rows, row_bytes]`` of ``src_type`` as packed rows of ``dst_type``, a chunk of rows at a time."""
    from freetoken.kernel import ggml
    from freetoken.layers.quantization.ggml_types import pad_rows, row_bytes

    quantizer, block = _QUANTIZERS[dst_type]
    if k % block:
        raise ValueError(f"width {k} is not a multiple of the target block size {block}")
    rows = w.shape[0]
    out = torch.zeros(rows + pad_rows(dst_type, k), row_bytes(dst_type, k), dtype=torch.uint8, device=w.device)
    for start in range(0, rows, chunk_rows):
        dense = ggml.dequantize(w[start : start + chunk_rows].contiguous(), src_type, k, torch.float32)
        out[start : start + dense.shape[0]] = quantizer(dense)
    return out


CACHE_ENV = "FT_REQUANT_CACHE"
_CACHE_VERSION = 2  # bump when a quantizer changes what it writes


def _cache_dir() -> Path | None:
    """Where requantized heads are kept between runs: ``FT_REQUANT_CACHE`` (``0`` or ``off`` disables), else
    ``~/.cache/freetoken/requant``."""
    import os

    value = os.environ.get(CACHE_ENV)
    if value is not None and value.lower() in ("0", "off", ""):
        return None
    return Path(value) if value else Path.home() / ".cache" / "freetoken" / "requant"


def _fingerprint(w: torch.Tensor, src_type: int, k: int, dst_type: int) -> str:
    """Hash all packed bytes in bounded chunks so edits anywhere invalidate cached weights."""
    import hashlib

    h = hashlib.sha256(f"{_CACHE_VERSION}|{src_type}|{dst_type}|{k}|{tuple(w.shape)}".encode())
    chunk_rows = max(1, (8 << 20) // max(1, w.shape[1] * w.element_size()))
    for start in range(0, w.shape[0], chunk_rows):
        h.update(w[start:start + chunk_rows].contiguous().cpu().numpy().tobytes())
    return h.hexdigest()[:32]


def cached_requantize(w: torch.Tensor, src_type: int, k: int, dst_type: int) -> torch.Tensor:
    """:func:`requantize`, kept on disk: the first load of a model pays for the requantization, later loads read the file."""
    import os

    from freetoken.layers.quantization.ggml_types import pad_rows, row_bytes

    directory = _cache_dir()
    if directory is None:
        return requantize(w, src_type, k, dst_type)
    path = directory / f"{_fingerprint(w, src_type, k, dst_type)}.bin"
    shape = (w.shape[0] + pad_rows(dst_type, k), row_bytes(dst_type, k))
    if path.exists() and path.stat().st_size == shape[0] * shape[1]:
        import numpy as np

        return torch.from_numpy(np.fromfile(path, dtype=np.uint8).reshape(shape)).to(w.device)
    out = requantize(w, src_type, k, dst_type)
    try:
        directory.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(f".{os.getpid()}.tmp")
        out.cpu().numpy().tofile(tmp)
        os.replace(tmp, path)
    except OSError:  # a read-only or full cache directory costs the next load its shortcut, nothing else
        pass
    return out


__all__ = ["CACHE_ENV", "FORMATS", "IQ4_NL", "Q2_0_SYM", "Q4_0", "cached_requantize", "quantize_iq4_nl", "quantize_q2_0_sym",
           "quantize_q4_0", "requantize"]
