"""Weights of a DeepSeek V4.1 DFly2 drafter (AngelSpec ``DS-V4.1-Flash-DFly2-B6``).

The checkpoint ships bf16 dense tensors and FP4 routed experts as e2m1 nibble pairs (``weight`` int8
``[N, K / 2]``, low nibble first) with one e8m0 scale per 32 values (``scale`` ``[N, K / 32]``).
``convert`` rewrites the experts once into ggml MXFP4 blocks, the layout ``mxfp4_gemv`` reads (17 bytes
per 32 values: the e8m0 byte, then 16 bytes holding values 0-15 in the low nibbles and 16-31 in the
high ones), in one flat file next to the checkpoint. The e8m0 byte carries over unchanged: ggml's codes
are twice the e2m1 values and its scale is ``2 ** (e - 128)``, so both decode to ``e2m1 * 2 ** (e - 127)``.

``DFly2Weights`` reads the dense tensors from the safetensors shards and serves each expert matrix as
packed bytes from that file, kept in a VRAM LRU cache (``FT_DRAFT_PACKED_CACHE_GIB``, default 1).

    python -m freetoken.speculative.dfly2_weights <checkpoint dir>
"""

from __future__ import annotations

import json
import os
import sys
from collections import OrderedDict

import numpy as np
import torch

EXPERT_FILE = "experts.mxfp4"
EXPERT_INDEX = "experts.json"
PROJS = ("w1", "w3", "w2")  # gate, up, down


def repack_e2m1_to_mxfp4(weight: np.ndarray, scale: np.ndarray) -> np.ndarray:
    """``[N, K / 2]`` e2m1 nibble pairs plus ``[N, K / 32]`` e8m0 scales to ggml MXFP4 rows ``[N, K / 32 * 17]``."""
    weight = np.ascontiguousarray(weight).view(np.uint8)
    scale = np.ascontiguousarray(scale).view(np.uint8)
    n, half = weight.shape
    k = half * 2
    if k % 32 or scale.shape != (n, k // 32):
        raise ValueError(f"FP4 weight {weight.shape} and scale {scale.shape} do not match 32-value blocks")
    codes = np.empty((n, k), dtype=np.uint8)
    codes[:, 0::2] = weight & 0x0F
    codes[:, 1::2] = weight >> 4
    blocks = codes.reshape(n, k // 32, 32)
    packed = blocks[..., :16] | (blocks[..., 16:] << 4)
    return np.concatenate([scale[..., None], packed], axis=-1).reshape(n, k // 32 * 17)


def _layout(directory: str) -> tuple[dict, dict]:
    with open(os.path.join(directory, "config.json")) as f:
        config = json.load(f)
    with open(os.path.join(directory, "model.safetensors.index.json")) as f:
        weight_map = json.load(f)["weight_map"]
    return config, weight_map


def _n_layers(weight_map: dict) -> int:
    return 1 + max(int(k.split(".")[2]) for k in weight_map if k.startswith("model.layers."))


def _n_experts(weight_map: dict) -> int:
    return 1 + max(int(k.split(".")[5]) for k in weight_map if ".ffn.experts." in k)


def convert(directory: str) -> str:
    """Write ``experts.mxfp4`` and ``experts.json`` into ``directory``; returns the index path."""
    from safetensors import safe_open

    _, weight_map = _layout(directory)
    layers, experts = _n_layers(weight_map), _n_experts(weight_map)
    handles: dict[str, object] = {}

    def tensor(key: str) -> np.ndarray:
        name = weight_map[key]
        if name not in handles:
            handles[name] = safe_open(os.path.join(directory, name), framework="pt")
        return handles[name].get_tensor(key).view(torch.uint8).numpy()

    index = {"layers": layers, "experts": experts, "projs": {}}
    offset = 0
    tmp = os.path.join(directory, EXPERT_FILE + ".tmp")
    with open(tmp, "wb") as out:
        for layer in range(layers):
            for proj in PROJS:
                entries = []
                for e in range(experts):
                    prefix = f"model.layers.{layer}.ffn.experts.{e}.{proj}"
                    rows = repack_e2m1_to_mxfp4(tensor(prefix + ".weight"), tensor(prefix + ".scale"))
                    out.write(rows.tobytes())
                    entries.append(offset)
                    offset += rows.nbytes
                index["projs"][f"{layer}.{proj}"] = {"rows": int(rows.shape[0]), "row_bytes": int(rows.shape[1]), "offsets": entries}
            print(f"layer {layer}: {offset / 2**30:.2f} GiB written", flush=True)
    os.replace(tmp, os.path.join(directory, EXPERT_FILE))
    path = os.path.join(directory, EXPERT_INDEX)
    with open(path, "w") as f:
        json.dump(index, f)
    return path


class DFly2Weights:
    """Dense tensors on ``device`` in ``dtype`` (fp32 tensors stay fp32) and packed MXFP4 experts behind a VRAM LRU."""

    def __init__(self, directory: str, device: torch.device, dtype: torch.dtype):
        from safetensors import safe_open

        self.directory = directory
        self.device = torch.device(device)
        self.dtype = dtype
        self.config, self.weight_map = _layout(directory)
        index_path = os.path.join(directory, EXPERT_INDEX)
        if not os.path.exists(index_path):
            raise FileNotFoundError(f"{index_path} is missing: run python -m freetoken.speculative.dfly2_weights {directory}")
        with open(index_path) as f:
            self.index = json.load(f)
        self.n_layers, self.n_experts = int(self.index["layers"]), int(self.index["experts"])
        self.experts = np.memmap(os.path.join(directory, EXPERT_FILE), dtype=np.uint8, mode="r")
        self._open = safe_open
        self._handles: dict[str, object] = {}
        self.dense: dict[str, torch.Tensor] = {}
        self.packed_cache: OrderedDict[tuple[int, str, int], torch.Tensor] = OrderedDict()
        self.packed_cache_bytes = 0
        self.packed_cache_limit = int(float(os.environ.get("FT_DRAFT_PACKED_CACHE_GIB", "1")) * 2**30)
        self.packed_hits = self.packed_misses = 0

    def _raw(self, key: str) -> torch.Tensor:
        name = self.weight_map[key]
        if name not in self._handles:
            self._handles[name] = self._open(os.path.join(self.directory, name), framework="pt")
        return self._handles[name].get_tensor(key)

    def get(self, name: str) -> torch.Tensor:
        """``model.<name>`` on the device; bf16 tensors in the compute dtype, fp32 ones as fp32."""
        hit = self.dense.get(name)
        if hit is not None:
            return hit
        t = self._raw("model." + name)
        t = t.to(device=self.device, dtype=torch.float32 if t.dtype == torch.float32 else self.dtype)
        self.dense[name] = t
        return t

    def load_dense(self) -> int:
        """Load every non-expert tensor; returns their bytes on the device."""
        total = 0
        for key in self.weight_map:
            if ".ffn.experts." not in key:
                total += self.get(key[len("model."):]).nbytes
        return total

    def packed_expert(self, layer: int, proj: str, expert: int) -> torch.Tensor:
        key = (layer, proj, expert)
        hit = self.packed_cache.get(key)
        if hit is not None:
            self.packed_cache.move_to_end(key)
            self.packed_hits += 1
            return hit
        self.packed_misses += 1
        entry = self.index["projs"][f"{layer}.{proj}"]
        rows, row_bytes = entry["rows"], entry["row_bytes"]
        start = entry["offsets"][expert]
        raw = np.asarray(self.experts[start : start + rows * row_bytes]).reshape(rows, row_bytes)
        packed = torch.from_numpy(raw).to(self.device, non_blocking=False)
        if self.device.type == "cuda" and packed.nbytes <= self.packed_cache_limit:
            self.packed_cache[key] = packed
            self.packed_cache_bytes += packed.nbytes
            while self.packed_cache_bytes > self.packed_cache_limit:
                _, old = self.packed_cache.popitem(last=False)
                self.packed_cache_bytes -= old.nbytes
        return packed


if __name__ == "__main__":
    print(convert(sys.argv[1]))
