"""Cut a MoE GGUF shard down to a chosen set of experts per layer.

Built to make a Q2_0 Flash-Next Coder from the full Q2_0 build: it keeps the
256 experts per layer that ISTA-DASLab's Coder kept (the list in
docs/investigations/flash-next-coder-experts.json) and drops the rest.

Every tensor with an expert dimension is sliced along it: the three
``ffn_*_exps`` weights (experts are the outermost dimension, so each expert is
one contiguous slab) and the router ``ffn_gate_inp`` (one row per expert).
Everything else is copied byte for byte, and so is the metadata, except
``<arch>.expert_count`` and ``general.name``. Split metadata is left alone, so
the output takes the place of shard 1 next to an unchanged shard 2.

    python benchmarks/slice_coder_experts.py IN.gguf OUT.gguf \
        --keep docs/investigations/flash-next-coder-experts.json \
        --name "Qwen3.8-Flash-Next GSQ-RCO Coder Q2_0"

With ``--experts-from FULL.gguf``, IN is a build that already has the kept
experts (the Coder), and only the routed expert weights (``ffn_*_exps``) come
from FULL, sliced to the keep list. Everything else, the router included, stays
IN's: for example the Coder's dense and shared-expert weights with Q2_0 routed
experts.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import struct
import sys

import numpy as np

from freetoken.third_party.gguf.gguf_reader import GGUFReader

EXPERT_TENSOR = re.compile(r"^blk\.(\d+)\.(ffn_(?:gate|up|down)_exps|ffn_gate_inp)\.weight$")
GGUF_STRING = 8
GGUF_UINT32 = 4


def _string(text: str) -> bytes:
    raw = text.encode()
    return struct.pack("<Q", len(raw)) + raw


def _field_bytes(field) -> bytes:
    return b"".join(np.asarray(part).tobytes() for part in field.parts)


def _metadata(reader: GGUFReader, expert_count: int, name: str | None) -> tuple[bytes, int]:
    out = []
    count_key = None
    for key, field in reader.fields.items():
        if key.startswith("GGUF."):
            continue
        if key.endswith(".expert_count"):
            if [int(t) for t in field.types] != [GGUF_UINT32]:
                raise SystemExit(f"{key} is not uint32: {field.types}")
            count_key = key
            out.append(_string(key) + struct.pack("<II", GGUF_UINT32, expert_count))
        elif key == "general.name" and name is not None:
            out.append(_string(key) + struct.pack("<I", GGUF_STRING) + _string(name))
        else:
            out.append(_field_bytes(field))
    if count_key is None:
        raise SystemExit("no <arch>.expert_count key in the input")
    return b"".join(out), len(out)


def _pad(n: int, align: int) -> int:
    return (align - n % align) % align


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("src")
    ap.add_argument("dst")
    ap.add_argument("--keep", required=True, help='JSON with {"layers": {"0": [expert ids], ...}}')
    ap.add_argument("--name", help="new general.name")
    ap.add_argument("--experts-from", help="take the routed expert weights from this build instead (sliced)")
    args = ap.parse_args()

    keep = {int(k): sorted(int(e) for e in v) for k, v in json.load(open(args.keep))["layers"].items()}
    counts = {len(v) for v in keep.values()}
    if len(counts) != 1:
        raise SystemExit(f"layers keep different expert counts: {sorted(counts)}")
    kept = counts.pop()

    reader = GGUFReader(args.src)
    align = reader.alignment
    meta, n_kv = _metadata(reader, kept, args.name)

    donor = {}
    if args.experts_from:
        donor = {t.name: t for t in GGUFReader(args.experts_from).tensors if "_exps." in t.name}

    plans = []  # (name, type, new shape, [(file, src offset, nbytes), ...])
    for t in reader.tensors:
        fileno = 0
        if args.experts_from and EXPERT_TENSOR.match(t.name):
            if "_exps." not in t.name:
                plans.append((t.name, int(t.tensor_type), [int(x) for x in t.shape],
                              [(0, int(t.data_offset), int(t.n_bytes))]))
                continue
            base_shape = [int(x) for x in t.shape]
            t = donor[t.name]
            fileno = 1
            if [int(x) for x in t.shape][:-1] != base_shape[:-1] or base_shape[-1] != kept:
                raise SystemExit(f"{t.name}: donor shape {list(t.shape)} does not fit base {base_shape}")
        shape = [int(x) for x in t.shape]
        src = int(t.data_offset)
        size = int(t.n_bytes)
        m = EXPERT_TENSOR.match(t.name)
        if m and (fileno == 1 or not args.experts_from):
            layer = int(m.group(1))
            if layer not in keep:
                raise SystemExit(f"{t.name}: no keep list for layer {layer}")
            total = shape[-1]
            if size % total:
                raise SystemExit(f"{t.name}: {size} bytes do not split into {total} experts")
            slab = size // total
            ids = keep[layer]
            if ids[-1] >= total:
                raise SystemExit(f"{t.name}: expert id {ids[-1]} out of range {total}")
            pieces = [(fileno, src + e * slab, slab) for e in ids]
            shape = shape[:-1] + [kept]
        else:
            pieces = [(fileno, src, size)]
        plans.append((t.name, int(t.tensor_type), shape, pieces))

    sliced = sum(1 for p in plans if len(p[3]) > 1)
    print(f"{len(plans)} tensors, {sliced} sliced to {kept} experts", file=sys.stderr)

    infos = []
    offset = 0
    for name, ttype, shape, pieces in plans:
        info = _string(name) + struct.pack("<I", len(shape))
        info += b"".join(struct.pack("<Q", d) for d in shape)
        info += struct.pack("<IQ", ttype, offset)
        infos.append(info)
        offset += sum(n for _, _, n in pieces)
        offset += _pad(offset, align)

    header = b"GGUF" + struct.pack("<IQQ", 3, len(plans), n_kv) + meta + b"".join(infos)
    header += b"\0" * _pad(len(header), align)

    tmp = args.dst + ".part"
    sources = [open(args.src, "rb")] + ([open(args.experts_from, "rb")] if args.experts_from else [])
    with open(tmp, "wb") as fout:
        fout.write(header)
        for i, (name, _, _, pieces) in enumerate(plans):
            written = 0
            for fileno, at, n in pieces:
                fin = sources[fileno]
                fin.seek(at)
                left = n
                while left:
                    chunk = fin.read(min(left, 64 << 20))
                    if not chunk:
                        raise SystemExit(f"{name}: short read")
                    fout.write(chunk)
                    left -= len(chunk)
                written += n
            fout.write(b"\0" * _pad(written, align))
            if i % 100 == 0:
                print(f"  {i}/{len(plans)} {name}", file=sys.stderr)
    os.replace(tmp, args.dst)
    print(f"wrote {args.dst} ({os.path.getsize(args.dst) / 2**30:.2f} GiB)", file=sys.stderr)


if __name__ == "__main__":
    main()
