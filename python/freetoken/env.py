from __future__ import annotations

import os
from functools import partial
from typing import Callable, Generic, TypeVar


class BaseEnv:
    def _init(self, name: str) -> None:
        raise NotImplementedError


T = TypeVar("T")


class EnvVar(BaseEnv, Generic[T]):
    def __init__(self, default_value: T, fn: Callable[[str], T]):
        self.value = default_value
        self.fn = fn
        super().__init__()

    def _init(self, name: str) -> None:
        env_value = os.getenv(name)
        if env_value is not None:
            try:
                self.value = self.fn(env_value)
            except Exception:
                pass

    def __bool__(self):
        return self.value

    def __str__(self):
        return str(self.value)


_TO_BOOL = lambda x: x.lower() in ("1", "true", "yes")


def _PARSE_MEM_BYTES(mem: str) -> int:
    mem = mem.strip().upper()
    if not mem[-1].isalpha():
        return int(mem)
    if mem.endswith("B"):
        mem = mem[:-1]
    UNIT_MAP = {"K": 1024, "M": 1024**2, "G": 1024**3}
    return int(float(mem[:-1]) * UNIT_MAP[mem[-1]])


ENV_PREFIX = "FREETOKEN_"
EnvInt = partial(EnvVar[int], fn=int)
EnvFloat = partial(EnvVar[float], fn=float)
EnvBool = partial(EnvVar[bool], fn=_TO_BOOL)
EnvOption = partial(EnvVar[bool | None], fn=_TO_BOOL, default_value=None)
EnvMem = partial(EnvVar[int], fn=_PARSE_MEM_BYTES)
EnvStr = partial(EnvVar[str], fn=str)


class EnvClassSingleton:
    _instance: EnvClassSingleton | None = None

    # shell
    SHELL_MAX_TOKENS = EnvInt(2048)
    # None = unset -> resolved from the model's generation_config.json sampling defaults
    # (sglang's sampling_defaults='model'); set the env var to override.
    SHELL_TOP_K = EnvInt(None)
    SHELL_TOP_P = EnvFloat(None)
    SHELL_TEMPERATURE = EnvFloat(None)
    # Server default temperature for requests that send none; None = the model's recommended one (generation_config or
    # GGUF general.sampling.temp). top_k/top_p stay the model's.
    DEFAULT_TEMPERATURE = EnvFloat(None)

    # backend runtime
    FLASHINFER_USE_TENSOR_CORES = EnvOption()
    DISABLE_OVERLAP_SCHEDULING = EnvBool(False)
    PYNCCL_MAX_BUFFER_SIZE = EnvMem(1024**3)
    # PyNCCL symmetric window: 1 = always register, 0 = never register, unset = auto (full NVLink only)
    PYNCCL_SYMMETRIC = EnvOption()
    # GatedDeltaNet recurrent (SSM) state dtype: float32 (default) | bfloat16 | float16; --mamba-ssm-cache-dtype overrides it.
    # fp32 matches the Qwen3.x configs (mamba_ssm_dtype); fp16/bf16 halves the GDN state
    # pool at some precision cost on the long recurrence (mirrors SGLang's mamba_ssm_dtype).
    MAMBA_SSM_DTYPE = EnvStr("float32")
    # DFlash taps of Qwen3.8-Flash-Next / Qwen4 targets: 1 = via the next layer's attention mix, 0 = stream mean, unset = by model
    DFLASH_TAP_VIA_ATTN_MIX = EnvOption()
    # aux-stream branches in captured graphs (shared expert, QSA indexer): 1 = parallel, 0 = serial, unset = serial on ROCm, parallel elsewhere
    AUX_STREAM_PARALLEL = EnvOption()
    # Triton top-k / top-p sampling launch: cooperative | plain | single; unset = plain on ROCm, cooperative elsewhere.
    # plain assumes one sampling process per GPU: two processes spinning on partial grids can hang each other.
    SAMPLING_LAUNCH = EnvStr("")
    # MTP verification controls used for correctness checks.
    SPEC_SEQUENTIAL_VERIFY = EnvBool(False)
    SPEC_FORCE_REJECT = EnvBool(False)
    # Speculate on sampled (non-greedy) requests too: each verify row samples on its own, so a draft
    # survives with the target's probability for it and a rejection draws from the rest (lossless).
    SPEC_SAMPLED = EnvBool(False)
    # Lossy, opt-in: a verify row keeps the draft whenever the target gives it at least this probability.
    SPEC_ACCEPT_MIN_P = EnvFloat(None)
    # Opt-in adaptive draft depth: a chain stops growing after the first draft the head gave less than this probability.
    SPEC_DRAFT_MIN_P = EnvFloat(None)
    # Opt-in: drafts 1..k-1 are always verified; draft k joins only when the draft head's joint probability for drafts 1..k
    # (each from the shortlist head when there is one) is at least this. Ignored when SPEC_DRAFT_MIN_P is set.
    SPEC_LAST_MIN_P = EnvFloat(None)
    # --speculative-algorithm ngram: the shortest and longest history n-gram the drafter matches (the longest match wins).
    SPEC_NGRAM_MIN = EnvInt(3)
    SPEC_NGRAM_MAX = EnvInt(12)
    # --speculative-algorithm ngram: a match of n tokens drafts at most SLOPE * (n - 1) tokens (a short match is a weak signal and each verified row is costly).
    SPEC_NGRAM_SLOPE = EnvInt(2)
    # --speculative-algorithm ngram: a verify step costs BASE + PER_DRAFT * drafts plain decode steps (measured on DeepSeek V4.1 on an RX 6800:
    # 3 rows 174 ms, 5 rows 236, 7 rows 307, against ~80 ms for a plain step, because the eager verify has no CUDA graph); a request whose
    # verifies keep committing fewer tokens than that stops drafting for a growing number of steps.
    SPEC_NGRAM_COST_BASE = EnvFloat(1.35)
    SPEC_NGRAM_COST_PER_DRAFT = EnvFloat(0.41)
    # Opt-in: capture the MTP verify (forward, greedy sample, draft head) into CUDA graphs per draft depth and request count,
    # up to the decode graphs' batch (--cuda-graph-max-bs); a verify of more requests runs eagerly.
    SPEC_VERIFY_GRAPH = EnvBool(False)
    # Opt-in: draft depth cap per batch size, a comma list for 1, 2, ... requests (the last entry covers larger batches),
    # e.g. "3,1": a lone request verifies up to 3 drafts, two at once 1 each (a wide verify costs more than its drafts win).
    SPEC_DEPTH_BY_BATCH = EnvStr("")
    # Opt-in: --moe-disk-tier decode (and the MTP verify) runs under CUDA graphs; each MoE layer's expert misses are admitted by a host thread through stream memops.
    DISK_TIER_GRAPH = EnvBool(False)
    # Opt-in: on HIP, decode-sized (<= 4 rows) dense linears run as a Triton GEMV instead of rocBLAS GEMM tiles.
    SMALL_GEMV = EnvBool(False)
    # Resolve simultaneous stop-string matches by earliest output position; off preserves upstream list order.
    EARLIEST_STOP_MATCH = EnvBool(False)
    # Opt-in: stop a request once its last this many tokens (0 = off) are one unit of up to 256 tokens repeated at least 8
    # times; the reply ends like a spent output budget ("length"). 256 is a tested value (scheduler/repetition.py).
    LOOP_STOP_TOKENS = EnvInt(0)
    # With LOOP_STOP_TOKENS: a streamed /v1/chat/completions ends with a server_error chunk instead, so that clients
    # such as Pi sample the turn again (a looping thinking block cut off by "length" ends Pi's run).
    LOOP_STOP_RETRY = EnvBool(False)
    QWEN35_ROUTER_GEMV = EnvBool(False)
    # Opt-in: on HIP, decode-sized (<= 4 rows) Qwen3.5/3.6 and Flash-Next MoE layers compute the router logits and the shared-expert gate in one Triton GEMV launch.
    FUSED_ROUTER = EnvBool(False)
    # Opt-in: a single-request MTP verify runs each GDN layer's rows through one multi-token conv update and one
    # recurrent kernel that writes the rollback snapshots itself, instead of a decode step and two copies per row.
    GDN_FUSED_VERIFY = EnvBool(False)
    # Opt-in: requests that all set a top_k (<= 256) sample over torch.topk's candidates instead of the fused
    # cooperative-launch kernels, which on ROCm wait for every other stream's work (~10% of a decode step).
    TOPK_SAMPLER = EnvBool(False)
    # Opt-in: QSA prefill (>= 256 rows) runs as tiled batched GEMMs over the union of each tile's selected pages instead of
    # one sparse-kernel program per row; same attention, ~3x faster on RDNA2, with a byte-capped scratch.
    QSA_GEMM_PREFILL = EnvBool(False)
    # Opt-in: the GDN prefill conv reads its input and writes its output token-major (a strided view) instead of
    # transposing [total, conv_dim] to channels-first and back; the transposed copies ran at ~2.5 GB/s on RDNA2.
    GDN_CONV_CHANNEL_LAST = EnvBool(False)
    # Opt-in: prefill-sized dense linears time x @ W^T against (W @ x^T)^T once per shape, and GGUF linears from 256
    # rows also try dequantize-then-GEMM against MMQ; each shape keeps the fastest (rocBLAS tiles vary ~5x on RDNA2).
    PREFILL_GEMM_PICK = EnvBool(False)
    # Opt-in: the reasoning effort ("low"/"medium"/"high"/...) a /v1/messages request runs at when it names none
    # (output_config.effort); unset keeps the chat template's own default (xhigh for Qwen3.8-Flash-Next).
    ANTHROPIC_DEFAULT_EFFORT = EnvStr("")
    # Opt-in: a --moe-disk-tier prefill chunk that routes to most experts reads and copies the next MoE layer's experts
    # (on a worker thread and a side stream) while the current layer computes, instead of staging each layer synchronously.
    DISK_TIER_PREFILL_AHEAD = EnvBool(False)
    # Opt-in thinking budget (tokens; 0 = off): past FREETOKEN_THINKING_BUDGET_RAMP of it the </think> logit gets a bias
    # growing quadratically to FREETOKEN_THINKING_BUDGET_BIAS, and at the budget </think> is forced. A request's own
    # smaller budget (Anthropic thinking.budget_tokens, OpenAI chat thinking_budget) wins.
    THINKING_BUDGET = EnvInt(0)
    THINKING_BUDGET_RAMP = EnvFloat(0.75)
    THINKING_BUDGET_BIAS = EnvFloat(10.0)
    # Opt-in: TurboQuant KV decode runs its dot products in fp16 (bf16 is emulated on RDNA2) with 8 warps, ~512 keys per
    # split, and a speculative verify's rows of one request share each key pass (one dequantization for all rows).
    TURBOQUANT_DECODE_FAST = EnvBool(False)
    # Opt-in: on HIP, the QSA sparse kernel's prefill launch (more than 512 row-head programs) uses narrow 16-key tiles, one split
    # and four warps instead of the GB300-tuned 64-key tiles; RDNA2 has no matrix units, where that launch is 2-3x slower.
    QSA_AMD_PREFILL_TUNING = EnvBool(False)
    # Offload MoE cache with several slot pools of different slot sizes: size the cache so the split pools'
    # real bytes fill the planned MoE budget, instead of dividing it by the mean slot size over layers
    # (which under a non-uniform --moe-cache-split leaves slots unused or overshoots the budget).
    MOE_EXACT_SLOT_FIT = EnvBool(False)

    def __new__(cls):
        # single instance
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance

    def __init__(self) -> None:
        for attr_name in dir(self):
            if attr_name.startswith("_"):
                continue
            attr_value = getattr(self, attr_name)
            assert isinstance(attr_value, BaseEnv)
            attr_value._init(f"{ENV_PREFIX}{attr_name}")


ENV = EnvClassSingleton()
