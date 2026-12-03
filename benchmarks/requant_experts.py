"""Requantize a MoE GGUF's routed experts to a smaller ggml type with an importance matrix from captured expert inputs.

Built for the two-bank Flash-Next (Coder experts at Q2_0, the other 256 per layer at 1-bit gate/up): the source is the full
IQ3_S build, the importance matrix comes from ``FT_MOE_CAPTURE`` (``moe/capture.py``) on that build.

    python benchmarks/requant_experts.py imatrix CAPTURE_DIR OUT.pt
    python benchmarks/requant_experts.py probe SRC.gguf IMATRIX.pt CAPTURE_DIR --layer 0 --experts 3,77 [--ref Q2_0.gguf]

The ggml quantize / dequantize routines come from a small shared library built from the vendored ``ggml-quants.c`` (``--qlib``):

    gcc -O3 -fPIC -march=native -c -I csrc/ggml/include -I csrc/ggml/src -I csrc/ggml csrc/ggml/src/ggml-quants.c
    gcc -shared -o libqtool.so ggml-quants.o stubs.o -lm   # stubs: ggml_abort, ggml_type_size, ggml_row_size, ggml_type_name
"""

from __future__ import annotations

import argparse
import ctypes
import glob
import os
import re
import time
from pathlib import Path

import numpy as np
import torch

# ggml type ids (csrc/ggml/include/ggml.h) and their dequantize routines
TYPES = {
    "Q2_0": (42, "dequantize_row_q2_0"), "IQ1_S": (19, "dequantize_row_iq1_s"), "IQ1_M": (29, "dequantize_row_iq1_m"),
    "IQ2_S": (22, "dequantize_row_iq2_s"), "IQ3_XXS": (18, "dequantize_row_iq3_xxs"), "IQ3_S": (21, "dequantize_row_iq3_s"),
    "IQ4_XS": (23, "dequantize_row_iq4_xs"), "IQ4_NL": (20, "dequantize_row_iq4_nl"),
}
NAME_OF = {tid: name for name, (tid, _) in TYPES.items()}
QUANTIZE = {"IQ1_M": "quantize_iq1_m", "IQ1_S": "quantize_iq1_s"}
BLOCK_BYTES = {"IQ1_M": 56, "IQ1_S": 50}  # per 256 weights


class QLib:
    def __init__(self, path: str):
        self.lib = ctypes.CDLL(path)
        for name, (_, fn) in TYPES.items():
            f = getattr(self.lib, fn)
            f.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int64]
            f.restype = None
        for fn in QUANTIZE.values():
            f = getattr(self.lib, fn)
            f.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int64, ctypes.c_int64, ctypes.c_void_p]
            f.restype = ctypes.c_size_t
        self.lib.iq2xs_init_impl.argtypes = [ctypes.c_int]
        for t in ("IQ1_M", "IQ1_S"):
            self.lib.iq2xs_init_impl(TYPES[t][0])

    def dequantize(self, type_name: str, raw: np.ndarray, n: int) -> np.ndarray:
        out = np.empty(n, dtype=np.float32)
        raw = np.ascontiguousarray(raw)
        getattr(self.lib, TYPES[type_name][1])(raw.ctypes.data, out.ctypes.data, n)
        return out

    def quantize(self, type_name: str, w: np.ndarray, imatrix: np.ndarray | None) -> np.ndarray:
        rows, k = w.shape
        w = np.ascontiguousarray(w, dtype=np.float32)
        out = np.empty(rows * k // 256 * BLOCK_BYTES[type_name], dtype=np.uint8)
        im = None if imatrix is None else np.ascontiguousarray(imatrix, dtype=np.float32)
        n = getattr(self.lib, QUANTIZE[type_name])(w.ctypes.data, out.ctypes.data, rows, k, None if im is None else im.ctypes.data)
        assert n == out.nbytes, (n, out.nbytes)
        return out


def load_capture(capture: str, layer: int) -> tuple[torch.Tensor, torch.Tensor]:
    parts = sorted(glob.glob(f"{capture}/layer{layer}.*.pt"), key=lambda p: int(re.search(r"\.(\d+)\.pt$", p).group(1)))
    data = [torch.load(p) for p in parts]
    return torch.cat([d["x"] for d in data]).float(), torch.cat([d["ids"] for d in data]).long()


def cmd_imatrix(args) -> None:
    layers = sorted({int(re.search(r"layer(\d+)\.", os.path.basename(p)).group(1)) for p in glob.glob(f"{args.capture}/layer*.pt")})
    out = {}
    for layer in layers:
        x, ids = load_capture(args.capture, layer)
        n_exp = args.experts
        sq = torch.zeros(n_exp, x.shape[1])
        cnt = torch.zeros(n_exp)
        x2 = x.square()
        for j in range(ids.shape[1]):
            sq.index_add_(0, ids[:, j], x2)
            cnt.index_add_(0, ids[:, j], torch.ones(ids.shape[0]))
        out[layer] = {"sum": sq, "count": cnt, "layer_mean": x2.mean(0)}
        print(f"layer {layer}: {x.shape[0]} rows, experts seen {(cnt > 0).sum().item()}/{n_exp}, median rows/expert {cnt.median().item():.0f}")
    torch.save(out, args.out)


def expert_matrix(qlib: QLib, info, expert: int) -> np.ndarray:
    """``[rows, K]`` float32 of one expert of a stacked ``[E, rows, K]`` GGUF tensor."""
    k, rows, experts = info.ne
    raw = info.data()
    slab = raw.nbytes // experts
    flat = raw.reshape(-1).view(np.uint8)[expert * slab : (expert + 1) * slab]
    return qlib.dequantize(NAME_OF[info.ggml_type], flat, rows * k).reshape(rows, k)


def importance(im: dict, expert: int) -> np.ndarray:
    """Mean ``x**2`` per input channel over the rows routed to ``expert``; the layer's mean for an expert the capture never saw."""
    c = im["count"][expert].item()
    return (im["sum"][expert] / c).numpy() if c >= 8 else im["layer_mean"].numpy()


def cmd_probe(args) -> None:
    from freetoken.models.gguf.reader import gguf_tensor_index

    qlib = QLib(args.qlib)
    src = gguf_tensor_index(args.src)
    ref = gguf_tensor_index(args.ref) if args.ref else None
    im = torch.load(args.imatrix)[args.layer]
    x, ids = load_capture(args.capture, args.layer)
    for e in (int(v) for v in args.experts.split(",")):
        rows = (ids == e).any(1)
        xe = x[rows] if rows.sum() >= 4 else x[:64]
        print(f"expert {e}: {int(rows.sum())} captured rows")
        for part in ("gate", "up"):
            info = src[f"blk.{args.layer}.ffn_{part}_exps.weight"]
            w = expert_matrix(qlib, info, e)
            y = xe @ torch.from_numpy(w).T
            line = f"  {part} ({NAME_OF[info.ggml_type]} source):"
            for t in ("IQ1_M", "IQ1_S"):
                for use_im in (True, False):
                    t0 = time.perf_counter()
                    q = qlib.quantize(t, w, importance(im, e) if use_im else None) if (use_im or t == "IQ1_M") else None
                    if q is None:
                        continue
                    dt = time.perf_counter() - t0
                    wq = qlib.dequantize(t, q, w.size).reshape(w.shape)
                    err = ((xe @ torch.from_numpy(wq).T - y).norm() / y.norm()).item()
                    line += f" {t}{'+im' if use_im else ''} {err:.3f} ({dt * 1e3:.0f} ms)"
            if ref is not None:
                rinfo = ref[f"blk.{args.layer}.ffn_{part}_exps.weight"]
                wr = expert_matrix(qlib, rinfo, e)
                err = ((xe @ torch.from_numpy(wr).T - y).norm() / y.norm()).item()
                line += f" | released {NAME_OF[rinfo.ggml_type]} {err:.3f}"
            print(line)


# ----- build: a two-bank GGUF ------------------------------------------------------------------------------------------------
# The base (Coder dense + bank 0 experts, e.g. the live hybrid) keeps every tensor; the router becomes the full model's
# (one row per expert of both banks); bank 1 is added as blk.N.ffn_{gate,up,down}_exps.b1.weight; the bank of each router
# row is the metadata freetoken.expert_bank0 / freetoken.expert_bank1 (per layer, ascending; layer-major int32 arrays).

GGUF_UINT32, GGUF_STRING, GGUF_ARRAY, GGUF_INT32 = 4, 8, 9, 5
_worker: dict = {}


def _string(text: str) -> bytes:
    import struct

    raw = text.encode()
    return struct.pack("<Q", len(raw)) + raw


def _init_worker(qlib_path: str, src: str, imatrix: str) -> None:
    from freetoken.models.gguf.reader import gguf_tensor_index

    _worker["qlib"] = QLib(qlib_path)
    _worker["src"] = gguf_tensor_index(src)
    _worker["im"] = torch.load(imatrix)
    torch.set_num_threads(1)


def _quantize_expert(job) -> bytes:
    layer, part, expert, qtype = job
    info = _worker["src"][f"blk.{layer}.ffn_{part}_exps.weight"]
    w = expert_matrix(_worker["qlib"], info, expert)
    return _worker["qlib"].quantize(qtype, w, importance(_worker["im"][layer], expert)).tobytes()


def cmd_build(args) -> None:
    import json
    import multiprocessing as mp
    import struct

    from freetoken.third_party.gguf.gguf_reader import GGUFReader

    base = GGUFReader(args.base)
    full = GGUFReader(args.full)
    full_t = {t.name: t for t in full.tensors}
    keep = {int(k): sorted(int(e) for e in v) for k, v in json.load(open(args.keep))["layers"].items()}
    layers = sorted(keep)
    n_full = int(full_t[f"blk.{layers[0]}.ffn_gate_inp.weight"].shape[-1])
    other = {layer: sorted(set(range(n_full)) - set(keep[layer])) for layer in layers}
    align = base.alignment
    qtype = args.type
    # metadata: the base's, expert_count = the router's rows, the two bank maps
    meta, n_kv = [], 0
    for key, field in base.fields.items():
        if key.startswith("GGUF."):
            continue
        if key.endswith(".expert_count"):
            meta.append(_string(key) + struct.pack("<II", GGUF_UINT32, n_full))
        elif key == "general.name":
            meta.append(_string(key) + struct.pack("<I", GGUF_STRING) + _string(args.name))
        else:
            meta.append(b"".join(np.asarray(p).tobytes() for p in field.parts))
        n_kv += 1
    for bank, ids in (("freetoken.expert_bank0", keep), ("freetoken.expert_bank1", other)):
        flat = np.asarray([e for layer in layers for e in ids[layer]], dtype=np.int32)
        meta.append(_string(bank) + struct.pack("<IIQ", GGUF_ARRAY, GGUF_INT32, flat.size) + flat.tobytes())
        n_kv += 1
    # tensors: (name, type, shape, pieces); a piece is (file, offset, nbytes) or ("gen", layer, part)
    plans = []
    for t in base.tensors:
        m = re.match(r"^blk\.(\d+)\.ffn_gate_inp\.weight$", t.name)
        if m:
            f = full_t[t.name]
            plans.append((t.name, int(f.tensor_type), [int(x) for x in f.shape], [(1, int(f.data_offset), int(f.n_bytes))]))
        else:
            plans.append((t.name, int(t.tensor_type), [int(x) for x in t.shape], [(0, int(t.data_offset), int(t.n_bytes))]))
    k_gu = None
    for layer in layers:
        for part in ("gate", "up"):
            f = full_t[f"blk.{layer}.ffn_{part}_exps.weight"]
            k, rows = int(f.shape[0]), int(f.shape[1])
            k_gu = k
            nbytes = len(other[layer]) * rows * k // 256 * BLOCK_BYTES[qtype]
            plans.append((f"blk.{layer}.ffn_{part}_exps.b1.weight", TYPES[qtype][0], [k, rows, len(other[layer])], [("gen", layer, part, nbytes)]))
        f = full_t[f"blk.{layer}.ffn_down_exps.weight"]
        slab = int(f.n_bytes) // n_full
        plans.append((f"blk.{layer}.ffn_down_exps.b1.weight", int(f.tensor_type), [int(f.shape[0]), int(f.shape[1]), len(other[layer])],
                      [(1, int(f.data_offset) + e * slab, slab) for e in other[layer]]))
    assert k_gu % 256 == 0, f"{qtype} needs rows of a multiple of 256 weights, gate/up have {k_gu}"
    infos, offset = [], 0
    for name, ttype, shape, pieces in plans:
        infos.append(_string(name) + struct.pack("<I", len(shape)) + b"".join(struct.pack("<Q", d) for d in shape) + struct.pack("<IQ", ttype, offset))
        offset += sum(p[-1] for p in pieces)
        offset += (align - offset % align) % align
    header = b"GGUF" + struct.pack("<IQQ", 3, len(plans), n_kv) + b"".join(meta) + b"".join(infos)
    header += b"\0" * ((align - len(header) % align) % align)
    tmp = args.out + ".part"
    sources = [open(args.base, "rb"), open(args.full, "rb")]
    t0 = time.perf_counter()
    with mp.get_context("fork").Pool(args.jobs, initializer=_init_worker, initargs=(args.qlib, args.src, args.imatrix)) as pool, open(tmp, "wb") as out:
        out.write(header)
        for i, (name, _, _, pieces) in enumerate(plans):
            written = 0
            for piece in pieces:
                if piece[0] == "gen":
                    _, layer, part, nbytes = piece
                    for blob in pool.imap(_quantize_expert, [(layer, part, e, qtype) for e in other[layer]], chunksize=4):
                        out.write(blob)
                        written += len(blob)
                    assert written == nbytes, (name, written, nbytes)
                    print(f"  {name} ({time.perf_counter() - t0:.0f} s)", flush=True)
                else:
                    fileno, at, n = piece
                    fin = sources[fileno]
                    fin.seek(at)
                    left = n
                    while left:
                        chunk = fin.read(min(left, 64 << 20))
                        assert chunk, f"{name}: short read"
                        out.write(chunk)
                        left -= len(chunk)
                    written += n
            out.write(b"\0" * ((align - written % align) % align))
    os.replace(tmp, args.out)
    print(f"wrote {args.out} ({os.path.getsize(args.out) / 2**30:.2f} GiB) in {time.perf_counter() - t0:.0f} s")


def cmd_rebase(args) -> None:
    """A two-bank GGUF with another bank 0: BASE's tensors (dense + bank-0 experts, e.g. the Coder at its own quant) under
    TWOBANK's router, bank maps and bank-1 tensors, copied as they are (no requantization)."""
    import struct

    from freetoken.third_party.gguf.gguf_reader import GGUFReader

    base, tb = GGUFReader(args.base), GGUFReader(args.twobank)
    base_t, tb_t = {t.name: t for t in base.tensors}, {t.name: t for t in tb.tensors}

    def from_tb(name: str) -> bool:
        return name.endswith(".b1.weight") or name.endswith(".ffn_gate_inp.weight")

    missing = sorted(n for n in tb_t if not from_tb(n) and n not in base_t)
    extra = sorted(n for n in base_t if n not in tb_t)
    assert not missing and not extra, f"tensor sets differ: missing from base {missing[:5]}, not in two-bank {extra[:5]}"
    f = tb.fields["freetoken.expert_bank0"]
    bank0 = np.asarray([int(f.parts[i][0]) for i in f.data], dtype=np.int64)
    # bank 0 of BASE must be the same experts in the same order: its router rows equal the full router's at bank-0 ids
    layer = 0
    while f"blk.{layer}.ffn_gate_inp.weight" in base_t:
        rb = np.asarray(base_t[f"blk.{layer}.ffn_gate_inp.weight"].data)
        rf = np.asarray(tb_t[f"blk.{layer}.ffn_gate_inp.weight"].data)
        n0 = rb.shape[0]
        ids = bank0[layer * n0 : (layer + 1) * n0]
        err = np.abs(rb.astype(np.float32) - rf[ids].astype(np.float32)).max()
        assert err <= args.router_tol, f"layer {layer}: base router rows differ from the two-bank router at bank-0 ids (max {err})"
        for part in ("gate", "up", "down"):
            a, b = base_t[f"blk.{layer}.ffn_{part}_exps.weight"], tb_t[f"blk.{layer}.ffn_{part}_exps.weight"]
            assert list(a.shape) == list(b.shape), (a.name, a.shape, b.shape)
        layer += 1
    print(f"{layer} layers: base bank 0 matches the two-bank bank 0 (router rows within {args.router_tol})")
    if args.check:
        return
    meta, n_kv = [], 0
    for key, field in tb.fields.items():
        if key.startswith("GGUF."):
            continue
        if key == "general.name":
            meta.append(_string(key) + struct.pack("<I", GGUF_STRING) + _string(args.name))
        else:
            meta.append(b"".join(np.asarray(p).tobytes() for p in field.parts))
        n_kv += 1
    align = tb.alignment
    plans = []
    for t in tb.tensors:
        src, fileno = (t, 1) if from_tb(t.name) else (base_t[t.name], 0)
        plans.append((t.name, int(src.tensor_type), [int(x) for x in src.shape], fileno, int(src.data_offset), int(src.n_bytes)))
    infos, offset = [], 0
    for name, ttype, shape, _, _, n in plans:
        infos.append(_string(name) + struct.pack("<I", len(shape)) + b"".join(struct.pack("<Q", d) for d in shape) + struct.pack("<IQ", ttype, offset))
        offset += n + (align - n % align) % align
    header = b"GGUF" + struct.pack("<IQQ", 3, len(plans), n_kv) + b"".join(meta) + b"".join(infos)
    header += b"\0" * ((align - len(header) % align) % align)
    tmp = args.out + ".part"
    sources = [open(args.base, "rb"), open(args.twobank, "rb")]
    t0 = time.perf_counter()
    with open(tmp, "wb") as out:
        out.write(header)
        for name, _, _, fileno, at, n in plans:
            fin = sources[fileno]
            fin.seek(at)
            left = n
            while left:
                chunk = fin.read(min(left, 64 << 20))
                assert chunk, f"{name}: short read"
                out.write(chunk)
                left -= len(chunk)
            out.write(b"\0" * ((align - n % align) % align))
    os.replace(tmp, args.out)
    print(f"wrote {args.out} ({os.path.getsize(args.out) / 2**30:.2f} GiB) in {time.perf_counter() - t0:.0f} s")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--qlib", default=os.path.expanduser("~/hetero/qlib/libqtool.so"))
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("imatrix")
    p.add_argument("capture")
    p.add_argument("out")
    p.add_argument("--experts", type=int, default=512)
    p.set_defaults(fn=cmd_imatrix)
    p = sub.add_parser("probe")
    p.add_argument("src")
    p.add_argument("imatrix")
    p.add_argument("capture")
    p.add_argument("--layer", type=int, default=0)
    p.add_argument("--experts", default="0,1")
    p.add_argument("--ref")
    p.set_defaults(fn=cmd_probe)
    p = sub.add_parser("build", help="a two-bank GGUF: BASE's tensors, FULL's router and bank-1 down rows, bank-1 gate/up requantized from SRC")
    p.add_argument("base")
    p.add_argument("full")
    p.add_argument("src")
    p.add_argument("imatrix")
    p.add_argument("out")
    p.add_argument("--keep", required=True, help="bank 0's experts per layer (the base's), JSON {\"layers\": {\"0\": [ids]}}")
    p.add_argument("--type", default="IQ1_M", choices=sorted(QUANTIZE))
    p.add_argument("--name", default="Qwen3.8-Flash-Next two-bank")
    p.add_argument("--jobs", type=int, default=18)
    p.set_defaults(fn=cmd_build)
    p = sub.add_parser("rebase", help="a two-bank GGUF with BASE's dense + bank-0 tensors and TWOBANK's router, bank maps and bank 1")
    p.add_argument("base")
    p.add_argument("twobank")
    p.add_argument("out")
    p.add_argument("--name", default="Qwen3.8-Flash-Next two-bank")
    p.add_argument("--router-tol", type=float, default=0.0)
    p.add_argument("--check", action="store_true", help="only check that BASE's bank 0 matches")
    p.set_defaults(fn=cmd_rebase)
    args = ap.parse_args()
    args.fn(args)


if __name__ == "__main__":
    main()
