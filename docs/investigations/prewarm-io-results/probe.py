import os
import time
from freetoken.models.gguf.reader import iter_gguf_tensors
from freetoken.moe.disk_store import GgufExpertStore
from freetoken.moe.host_tier import PartitionedHostCache

model = "/home/ajkerchum/models/Qwen3.8-Flash-Next-GSQ-RCO-Coder-GGUF/IQ1_M/Qwen3.8-Flash-Next-GSQ-RCO-IQ1_M-00001-of-00002.gguf"
num_experts, num_layers = 256, 48
types = {"gate": {}, "up": {}, "down": {}}
for tensor in iter_gguf_tensors(model):
    if not tensor.name.startswith("blk."):
        continue
    _, layer_text, suffix = tensor.name.split(".", 2)
    for role in types:
        if suffix == f"ffn_{role}_exps.weight":
            types[role][int(layer_text)] = int(tensor.ggml_type)
            break
assert all(len(types[r]) == num_layers for r in types), {r: len(v) for r, v in types.items()}
assert types["gate"] == types["up"]
store = GgufExpertStore(model, num_experts, {"gate_up": types["gate"], "down": types["down"]}, num_layers)
tier = PartitionedHostCache(store, num_experts, 9500)
print(f"pid={os.getpid()} dontneed={os.environ.get('FT_TIER_PREWARM_DONTNEED')} experts={num_experts} layers={num_layers} workers=8 packed=1 pin=1 slots={tier.capacity} pool_bytes={tier.pool_bytes}", flush=True)
t0 = time.perf_counter()
print(f"prewarmed_experts={tier.prewarm()} elapsed_s={time.perf_counter() - t0:.3f}", flush=True)
tier.close()
store.close()
