from __future__ import annotations

import copy
from dataclasses import dataclass, field, replace
from functools import cached_property
from typing import TYPE_CHECKING, Any, List, Mapping

import torch
from freetoken.distributed import DistributedInfo
from freetoken.env import ENV
from freetoken.kvcache.format import KVFormat, resolve_kv_format
from freetoken.layers.quantization import online_kinds, set_quant_config
from freetoken.mm.config import ENCODER_SECTIONS, MultimodalConfig
from freetoken.models.register import EncoderSpec, ModelSpec, _load_attr, checkpoint_quant_config, get_model_spec
from freetoken.utils import cached_load_hf_config, float_dtype_name, init_logger

if TYPE_CHECKING:
    from freetoken.models import ModelConfig
    from freetoken.models.config import SlotStateSpec

logger = init_logger(__name__)

MAMBA_SSM_CACHE_DTYPES = ("float32", "bfloat16", "float16")



# speculative algorithms served by the in-tree drafters (speculative/), outside freetoken.spec's SpecRunner
DRAFTER_ALGORITHMS = ("mtp", "dflash2", "dspark", "ngram", "dfly2")


def in_tree_mtp(config) -> bool:
    """``--speculative-algorithm mtp`` served by the in-tree drafter (speculative/mtp.py): the family registers an
    in-tree MTP head (``ModelSpec.mtp``). Other families' mtp drafts (``spec_drafts``, e.g. Gemma-4's assistant) run
    through freetoken.spec. Duck-typed for test fakes without a model spec."""
    flag = getattr(config, "in_tree_mtp", None)
    return flag if isinstance(flag, bool) else getattr(config, "speculative_algorithm", None) == "mtp"
# --kv-cache-dtype values served by the in-tree pools (outside kvcache.format.KVFormat); "model" is the old name of "auto"
IN_TREE_KV_DTYPES = ("model", "turboquant_4bit_nc")

@dataclass(frozen=True)
class EngineConfig:
    model_path: str
    tp_info: DistributedInfo
    dtype: torch.dtype
    # --hf-overrides: applied to the checkpoint config the model is built from (cached_load_hf_config)
    hf_overrides: Mapping[str, Any] = field(default_factory=dict)
    max_running_req: int = 4
    attention_backend: str = "auto"
    # --kv-cache-dtype: "auto" stores K and V in the compute dtype
    kv_cache_dtype: str = "auto"
    # --indexer-kv-dtype: "auto" keeps the indexer key cache in the compute dtype
    indexer_kv_dtype: str = "auto"
    # --mamba-ssm-cache-dtype: storage dtype of the linear-attention recurrent state; None takes FREETOKEN_MAMBA_SSM_DTYPE (default float32)
    mamba_ssm_cache_dtype: str | None = None
    moe_strategy: str = "auto"
    # old name of moe_strategy; __post_init__ folds it in
    moe_backend: str | None = field(default=None, repr=False)
    # --quant-backend: layer[.kind]=kernel entries, comma separated
    quant_backend: str | None = None
    # PLE table backend: "disk" (default) reads rows from the checkpoint files per fill, "pinned" preloads the table into page-locked host RAM.
    ple_backend: str = "disk"
    # --embed-weights: "gpu" (default) keeps the input embedding tables in VRAM; "host" keeps the untied ones in pinned host RAM, read zero-copy by the lookup.
    embed_weights: str = "gpu"
    # --online-quant: a QuantKind the layers this checkpoint stores bf16 are converted to at load (df11)
    online_quant: str | None = None
    # --online-quant-modules: checkpoint module names / globs that limit --online-quant to those modules
    online_quant_modules: tuple[str, ...] = ()
    # DeepSeek-V4.1 Decoder SWA Bounded Replay: "bounded" (default) runs the decoder layers on each
    # prompt's last window; "exact" runs them on every token.
    swa_decoder_replay: str = "bounded"
    # Expert-bank host load (--expert-load): auto|serial|parallel. "auto" reads scattered
    # experts in parallel but falls back to serial when free RAM can't cover the banks + the
    # parallel reader's extra (non-reclaimable) whole-shard buffer; "serial" forces the
    # low-memory reclaimable read; "parallel" forces the fast read.
    expert_load: str = "auto"
    moe_cache_size: int = 0
    moe_cache_rate: float | None = None
    moe_cache_auto: bool = False
    # --moe-cache-mem: slot-cache budget in bytes, turned into a slot count once the expert banks are loaded
    moe_cache_mem: int | None = None
    # --moe-cache-scope: unified (one LRU pool per expert quant) or per-layer (one pool per layer)
    moe_cache_scope: str = "unified"
    # --moe-cache-split: how pools share the slots; equal or profile:<path> (by expert use from a profile file)
    moe_cache_split: str = "equal"
    kv_reserve_tokens: int = 8192  # KV floor for --moe-cache-auto; small by design (MoE-priority)
    moe_cache_policy: str = "lru"
    moe_prefill_overlap: bool = True
    # Prefill hit/miss split: serve cache-resident experts D2D during prefill
    # prefetch instead of re-streaming the full layer over PCIe. Needs CUDA >= 13.0
    # (cudaMemcpyBatchAsync) or HIP (hipMemcpyBatchAsync);
    # no-op unless moe_cache_size > 2 * num_experts.
    moe_prefill_hit_d2d: bool = False
    # --moe-disk-tier: GGUF experts stay in their files behind a bounded pinned host cache of moe_host_cache_mem bytes (None = auto)
    moe_disk_tier: bool = False
    moe_host_cache_mem: int | None = None
    moe_collect_stats: bool = False  # capture decode miss-rate counters into the cuda graph
    # CPU MoE backend (--moe-strategy cpu): number of CPU worker threads computing
    # the decode experts. 0 = auto (physical cores). Ignored by other backends.
    moe_cpu_threads: int = 0
    # Hybrid CPU/GPU decode (--moe-strategy offload only): which MoE layers decode on
    # the CPU executor instead of the GPU offload/PCIe path. Spec is an explicit id
    # list ("3,7,11"), a count ("8" -> 8 layers evenly strided across depth), or a
    # fraction ("0.5"). None/"" = all layers on GPU (plain offload). --moe-strategy cpu
    # already means all layers on CPU and ignores this.
    moe_cpu_layers: str | None = None
    # Hybrid MoE backend (--moe-strategy hybrid): max experts fetched over PCIe per
    # (layer, decode step); the rest of that step's misses are computed on the CPU.
    # -1 (default) = auto: fetch the benched pcie_bw/cpu_bw fraction of each step's
    # misses so the PCIe fetch and the CPU compute finish together (perfect overlap);
    # falls back to a fixed cap of 1 without a usable `ft bench bw` profile.
    moe_hybrid_max_fetch: int = -1
    # Hybrid with locked layers (banks the pin quota could not take, OS-locked instead): a locked layer keeps GPU
    # slots of its own pools and fetches this share of each decode step's misses through pinned staging; the rest
    # are computed on the CPU. -1 (default) = auto: per layer from its `ft bench bw` row (bench_profile.locked_fetch_fraction),
    # a fixed cap of 1 without one. 0 = locked layers decode on the CPU only. moe_locked_max_fetch caps the fetches per
    # (layer, step) and sizes the staging (that many rows of the widest expert, per bank).
    moe_locked_fetch: float = -1.0
    moe_locked_max_fetch: int = 8
    # --moe-host-pool, where --tp > 1 splits the routed experts: "rank" keeps a host bank and a CPU pool per rank;
    # "numa" keeps one host bank per NUMA node (the slices of the node's GPUs, bound to the node and shared by them) and
    # one CPU pool there.
    moe_host_pool: str = "rank"
    cuda_graph_bs: List[int] | None = None
    cuda_graph_max_bs: int | None = None
    page_size: int = 1
    memory_ratio: float = 0.9
    # Hybrid GDN models default to the HybridRadixCache (cross-request GDN-state prefix reuse);
    # `--cache-type naive` opts out. linear_state_cache_ratio sizes the GDN snapshot cache as
    # ceil(ratio * max_running_req) extra slots.
    linear_state_cache_ratio: float = 2.0
    # Window/full ratio for the SWA radix cache (`--cache-type radix` on SWA models) and the DSV4
    # window tier: the DEFAULT window-pool size = max(working-set floor, ratio x full-pool tokens).
    # < 1.0 trades retained window-prefix capacity for memory savings; must be in (0, 1]. It is the
    # DSV4 window/full ratio directly. Used only when swa_num_pages_override is None (a runtime
    # rebuild can pin an absolute window instead). None: the model's own default, else 0.2.
    swa_full_tokens_ratio: float | None = None
    # Absolute window-pool size in the pool's own pages (usable, dummy excluded); None -> use the
    # ratio default above. A runtime cache rebuild sets this (num_swa_pages) to pin the window
    # regardless of the full anchor; the ratio is the startup default and the fallback.
    swa_num_pages_override: int | None = None
    distributed_timeout: float = 60.0
    use_dummy_weight: bool = False
    use_pynccl: bool = True
    # speculative decoding through freetoken.spec (SpecRunner): draft tokens per step, 0 = the proposer's default
    speculative_num_steps: int = 0
    speculative_token_map: str | None = None
    # the proposer's states on the target's linear-state slots, resolved by _adjust_config
    spec_slot_states: tuple[SlotStateSpec, ...] = ()
    max_seq_len_override: int | None = None
    num_page_override: int | None = None  # if not None, will override the number of pages
    # KV capacity in tokens; resolved into num_page_override by _adjust_config once page_size
    # is final. Mutually exclusive with num_page_override.
    num_token_override: int | None = None
    # Runtime knobs of the multimodal path; the architecture side (vision_config, mrope) lives in ModelConfig.
    mm: MultimodalConfig = field(default_factory=MultimodalConfig)
    # Speculative decoding: MTP uses an embedded/sidecar nextn head; DFlash2 uses a
    # separate Hugging Face block drafter; any other name is a freetoken.spec proposer. None = off.
    speculative_algorithm: str | None = None
    speculative_num_draft_tokens: int = 1
    speculative_draft_model_path: str | None = None
    speculative_draft_device: str = "gpu"
    # --loop-adapter: a qwen4_exp loop adapter (directory or ckpt .safetensors); requests then run its core up to
    # loop_passes_max times, the count picked per request from its reasoning effort (loop_effort_map)
    loop_adapter: str | None = None
    # --loop-max-passes: the most core passes a request gets (sizes the per-pass caches); 0 = the adapter's max_trained_passes
    loop_max_passes: int = 0
    # --loop-effort-map: "effort=passes,..." over the built-in map; None reads FREETOKEN_LOOP_EFFORT_MAP
    loop_effort_map: str | None = None
    # --loop-effort-render: "effort=effort,..." the template renders instead of a served effort (after the passes are
    # picked: xhigh=high runs high reasoning at xhigh's passes); None reads FREETOKEN_LOOP_EFFORT_RENDER
    loop_effort_render: str | None = None

    @property
    def kv_format(self) -> KVFormat:
        # the in-tree turboquant_4bit_nc pools encode their own rows; KVFormat sees an unquantized cache
        return resolve_kv_format("auto" if self.kv_cache_dtype in IN_TREE_KV_DTYPES else self.kv_cache_dtype)

    @property
    def ssm_state_dtype(self) -> torch.dtype:
        return getattr(torch, self.mamba_ssm_cache_dtype)

    def __post_init__(self):
        object.__setattr__(self, "indexer_kv_dtype", float_dtype_name(self.indexer_kv_dtype))
        ssm_dtype = self.mamba_ssm_cache_dtype if self.mamba_ssm_cache_dtype is not None else str(ENV.MAMBA_SSM_DTYPE).strip() or "float32"
        object.__setattr__(self, "mamba_ssm_cache_dtype", float_dtype_name(ssm_dtype))
        if self.mamba_ssm_cache_dtype not in MAMBA_SSM_CACHE_DTYPES:
            raise ValueError(
                f"--mamba-ssm-cache-dtype / FREETOKEN_MAMBA_SSM_DTYPE must be one of {MAMBA_SSM_CACHE_DTYPES}, got {self.mamba_ssm_cache_dtype!r}"
            )
        if not (self.moe_locked_fetch == -1 or 0.0 <= self.moe_locked_fetch <= 1.0):
            raise ValueError(f"moe_locked_fetch must be -1 (auto) or in [0, 1], got {self.moe_locked_fetch}")
        if self.moe_locked_fetch > 0 and round(self.moe_locked_fetch * (1 << 16)) == 0:
            # the ensure kernel takes the share in Q16: this one rounds to 0 and the layers would never fetch
            raise ValueError(f"moe_locked_fetch {self.moe_locked_fetch} rounds to 0 in Q16; pass 0 to keep locked layers CPU-only")
        if self.moe_locked_max_fetch < 1:
            raise ValueError(f"moe_locked_max_fetch must be at least 1, got {self.moe_locked_max_fetch}")
        if self.speculative_algorithm is not None:
            if self.speculative_algorithm not in DRAFTER_ALGORITHMS:
                from freetoken.spec import PROPOSERS

                if self.speculative_algorithm not in PROPOSERS.supported_names():
                    raise ValueError(
                        f"--speculative-algorithm {self.speculative_algorithm!r}: expected one of "
                        f"{', '.join(repr(a) for a in (*DRAFTER_ALGORITHMS, *PROPOSERS.supported_names()))}"
                    )
            if self.speculative_draft_device not in ("gpu", "cpu"):
                raise ValueError("--speculative-draft-device must be gpu or cpu")
            if self.speculative_draft_device == "cpu" and self.speculative_algorithm == "dflash2":
                raise NotImplementedError("CPU DFlash2 drafting is not implemented")
            if self.speculative_num_draft_tokens < 1:
                raise ValueError("--speculative-num-draft-tokens must be >= 1")
            if self.speculative_algorithm == "dflash2":
                if not self.speculative_draft_model_path:
                    raise ValueError("--speculative-algorithm dflash2 requires --speculative-draft-model-path")
                if self.speculative_num_draft_tokens > 7:
                    raise ValueError("Flint-DFlash2 supports at most 7 draft tokens per step")
            if self.speculative_algorithm == "ngram" and self.speculative_num_draft_tokens > 7:
                # a verify of more than 8 rows leaves the small-GEMV decode kernels (9 rows measured 3x slower than 7)
                raise ValueError("--speculative-algorithm ngram supports at most 7 draft tokens per step")
            if self.speculative_algorithm in ("dspark", "dfly2") and not self.speculative_draft_model_path:
                raise ValueError(f"--speculative-algorithm {self.speculative_algorithm} requires --speculative-draft-model-path")
        if self.loop_max_passes < 0:
            raise ValueError(f"--loop-max-passes must be at least 1 (0 = the adapter's), got {self.loop_max_passes}")
        if self.loop_max_passes and not self.loop_adapter:
            raise ValueError("--loop-max-passes needs --loop-adapter")
        self.loop_effort_table  # a malformed map fails at startup, not on the first request
        self.loop_effort_render_table
        if self.online_quant_modules and not self.online_quant:
            raise ValueError("--online-quant-modules names the modules --online-quant converts; pass --online-quant too")
        if self.online_quant is not None and self.online_quant not in (known := sorted(str(k) for k in online_kinds())):
            raise ValueError(f"online_quant {self.online_quant!r} has no online method; known: {known}")
        if isinstance(self.online_quant_modules, str):
            raise TypeError("online_quant_modules takes a tuple of module names or globs, not a string")
        if self.moe_backend is None:
            return
        if self.moe_strategy != "auto":
            raise ValueError("moe_backend is the old name of moe_strategy; pass only moe_strategy")
        logger.warning("EngineConfig.moe_backend is deprecated; use moe_strategy")
        object.__setattr__(self, "moe_strategy", self.moe_backend)
        object.__setattr__(self, "moe_backend", None)

    @cached_property
    def hf_config(self):
        return cached_load_hf_config(self.model_path, self.hf_overrides)

    @cached_property
    def model_spec(self) -> ModelSpec:
        return get_model_spec(self.hf_config.architectures[0])

    @cached_property
    def active_encoders(self) -> tuple[EncoderSpec, ...]:
        """The encoder towers this process builds: the family registers them, the checkpoint config carries their section, --mm-disable did not name them."""
        active = []
        for e in self.model_spec.encoders:
            section = getattr(self.hf_config, e.config_key, None)
            if section is None or e.kind in self.mm.disabled_encoders:
                continue
            reason = e.unserved(section) if e.unserved is not None else None
            if reason is not None:
                logger.warning(f"{e.kind} input is not served on this checkpoint: {reason}")
                continue
            active.append(e)
        return tuple(active)

    @cached_property
    def served_modalities(self) -> frozenset[str]:
        """Modalities this process accepts."""
        return frozenset(m for e in self.active_encoders for m in e.modalities)

    @cached_property
    def model_config(self) -> ModelConfig:
        # the parser sees no section for a tower this process does not build (for the vision tower that also means 1-D rope)
        hf_config = copy.copy(self.hf_config)
        built = {e.config_key for e in self.active_encoders}
        for key in set(ENCODER_SECTIONS) | {e.config_key for e in self.model_spec.encoders}:
            if key not in built and getattr(hf_config, key, None) is not None:
                setattr(hf_config, key, None)
        spec = self.model_spec
        quant = checkpoint_quant_config(
            self.model_path, hf_config, spec, online=self.online_quant, online_modules=self.online_quant_modules
        )
        set_quant_config(quant)
        model_config = _load_attr(spec.module, spec.parse_config)(hf_config)
        model_config = replace(model_config, quant=quant)
        if self.in_tree_mtp and self.speculative_draft_device != "cpu":
            from freetoken.speculative.mtp import with_draft_layer

            model_config = with_draft_layer(model_config)
        if self.loop_adapter:
            from freetoken.models.qwen4_exp.config import with_loop_layers

            # after the draft block: the loop's cache ids start past it
            model_config = with_loop_layers(model_config, self.loop_adapter_config, self.loop_passes_max)
        return model_config

    @cached_property
    def loop_adapter_config(self):
        """The --loop-adapter's LoopAdapterConfig (None without one)."""
        if not self.loop_adapter:
            return None
        from freetoken.models.qwen4_exp.loop_adapter import read_loop_adapter_config

        return read_loop_adapter_config(self.loop_adapter)

    @property
    def loop_passes_max(self) -> int:
        """The most core passes a request runs: 1 without a loop adapter."""
        if not self.loop_adapter:
            return 1
        return self.loop_max_passes or self.loop_adapter_config.max_trained_passes

    @cached_property
    def loop_effort_table(self) -> dict[str, int]:
        """Reasoning effort -> core passes (--loop-effort-map, else FREETOKEN_LOOP_EFFORT_MAP, over the built-in map)."""
        import os

        from freetoken.tokenizer.effort import parse_loop_effort_map

        spec = self.loop_effort_map if self.loop_effort_map is not None else os.environ.get("FREETOKEN_LOOP_EFFORT_MAP")
        return parse_loop_effort_map(spec)

    @cached_property
    def loop_effort_render_table(self) -> dict[str, str]:
        """Served effort -> rendered effort (--loop-effort-render, else FREETOKEN_LOOP_EFFORT_RENDER); empty by default."""
        import os

        from freetoken.tokenizer.effort import parse_loop_effort_render

        spec = self.loop_effort_render if self.loop_effort_render is not None else os.environ.get("FREETOKEN_LOOP_EFFORT_RENDER")
        return parse_loop_effort_render(spec)

    @property
    def loop_graph_passes(self) -> tuple[int, ...]:
        """The pass counts CUDA graphs are captured for: 1, every count the effort map gives and the most passes, clamped
        to ``1..loop_passes_max``; just (1,) without a loop adapter."""
        top = self.loop_passes_max
        if top <= 1:
            return (1,)
        return tuple(sorted({1, top, *(max(1, min(t, top)) for t in self.loop_effort_table.values())}))

    @cached_property
    def mtp_source(self):
        """Where the MTP draft head's weights live (``speculative.mtp.MtpSource``), None when speculation is off."""
        if not self.in_tree_mtp:
            return None
        from freetoken.speculative.mtp import locate_mtp_head

        return locate_mtp_head(self)

    @property
    def max_seq_len(self) -> int:
        if self.max_seq_len_override is not None:
            return self.max_seq_len_override
        return self.model_config.rotary_config.table_positions

    @property
    def max_forward_len(self) -> int:
        return self.max_seq_len

    @property
    def decode_rows_per_req(self) -> int:
        """Query rows each running request takes per decode step; every per-request decode allowance derives from it."""
        return self.speculative_num_steps + 1 if self.uses_spec_runner else 1

    @property
    def verify_rows_per_req(self) -> int:
        """Rows one request takes in a decode forward: the in-tree drafters verify an anchor plus their drafts in one batch, which ``decode_rows_per_req`` does not count."""
        if self.speculative_algorithm is None:
            return 1
        if self.uses_spec_runner:
            return self.decode_rows_per_req
        return int(self.speculative_num_draft_tokens) + 1

    @property
    def uses_spec_runner(self) -> bool:
        """Speculation through freetoken.spec's SpecRunner; the in-tree drafters (DRAFTER_ALGORITHMS) verify on their own."""
        if self.speculative_algorithm in DRAFTER_ALGORITHMS and self.speculative_algorithm != "mtp":
            return False
        return self.speculative_algorithm is not None and not self.in_tree_mtp

    @property
    def in_tree_mtp(self) -> bool:
        """mtp on a family with an in-tree MTP head (``ModelSpec.mtp``); see :func:`in_tree_mtp`."""
        if self.speculative_algorithm != "mtp":
            return False
        try:
            return getattr(self.model_spec, "mtp", None) is not None
        except (AttributeError, KeyError, ValueError, TypeError):
            return True

    @property
    def slot_states(self) -> tuple[SlotStateSpec, ...]:
        """Every per-request state the linear-state pool holds: the model's own, then the proposer's."""
        return self.model_config.slot_states + self.spec_slot_states

    @property
    def distributed_addr(self) -> str:
        return "tcp://127.0.0.1:2333"
