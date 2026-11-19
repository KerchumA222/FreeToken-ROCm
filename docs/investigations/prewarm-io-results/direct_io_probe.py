"""Read selected unaligned GGUF expert extents with O_DIRECT bounce buffers."""

import mmap
import os
from concurrent.futures import ThreadPoolExecutor

from freetoken.models.gguf.reader import iter_gguf_tensors
from freetoken.moe.disk_store import GgufExpertStore

MODEL = (
    "/home/ajkerchum/models/Qwen3.8-Flash-Next-GSQ-RCO-Coder-GGUF/IQ1_M/"
    "Qwen3.8-Flash-Next-GSQ-RCO-IQ1_M-00001-of-00002.gguf"
)

types = {"gate": {}, "up": {}, "down": {}}
for tensor in iter_gguf_tensors(MODEL):
    if not tensor.name.startswith("blk."):
        continue
    _, layer, suffix = tensor.name.split(".", 2)
    for role in types:
        if suffix == f"ffn_{role}_exps.weight":
            types[role][int(layer)] = int(tensor.ggml_type)
            break

store = GgufExpertStore(
    MODEL, 256, {"gate_up": types["gate"], "down": types["down"]}, 48
)
jobs = [
    (bank, layer, expert, extent)
    for bank in store.banks
    for layer, expert in ((0, 0), (1, 1), (24, 128), (47, 255))
    for extent in store.extents(bank, layer, expert)
]
alignment = 512


def check(item):
    bank, layer, expert, extent = item
    start = extent.offset // alignment * alignment
    head = extent.offset - start
    end = (extent.offset + extent.nbytes + alignment - 1) // alignment * alignment
    size = end - start
    buf = mmap.mmap(-1, size)
    view = memoryview(buf)
    fd = os.open(extent.path, os.O_RDONLY | os.O_DIRECT)
    done = calls = 0
    try:
        while done < size:
            got = os.preadv(fd, [view[done:]], start + done)
            if got <= 0 or got % alignment:
                raise OSError(f"short/unaligned direct read {got} at {start + done}")
            done += got
            calls += 1
        actual = bytes(view[head : head + extent.nbytes])
        ref_fd = os.open(extent.path, os.O_RDONLY)
        try:
            expected = os.pread(ref_fd, extent.nbytes, extent.offset)
        finally:
            os.close(ref_fd)
        if len(expected) != extent.nbytes or actual != expected:
            raise AssertionError(f"byte mismatch {bank} layer={layer} expert={expert}")
        return extent.nbytes, calls
    finally:
        os.close(fd)
        view.release()
        buf.close()


with ThreadPoolExecutor(max_workers=8) as pool:
    results = list(pool.map(check, jobs))
print(
    f"filesystem=ext4 alignment={alignment} workers=8 extents={len(jobs)} "
    f"bytes={sum(n for n, _ in results)} direct_calls={sum(c for _, c in results)} "
    f"exact_matches={len(results)}/{len(jobs)} short_reads=0"
)
store.close()
