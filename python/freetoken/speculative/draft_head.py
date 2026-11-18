"""A cheaper output head for speculative drafts.

A draft only has to guess the token the target will pick; a wrong guess costs one rejected draft, never a wrong answer. The
target's own LM head is the most expensive single kernel of a draft step, because it reads the whole packed output matrix to
choose one token (Qwen3.8 Flash-Next: 521 MB of Q6_K, about 1 ms on an RX 6800, memory bound). Two things make it cheaper:

- **A lower-bit copy.** The head's rows are requantized at load (``q4_0``, ``q2_0``) and the draft reads that copy. It comes
  from the model's own weights, so any GGUF works; nothing draft-specific has to ship with it. The copy is kept on disk
  (``FT_REQUANT_CACHE``, default ``~/.cache/freetoken/requant``), so only the first load of a model requantizes.
- **A vocabulary shortlist.** The packed matrix is one row per token, so a subset of tokens is a row gather of the packed bytes:
  no requantization, exact logits for the tokens kept. The draft is the argmax over the shortlist, mapped back to token ids. A
  token outside it can never be drafted, which shows up as a lower acceptance rate and nothing else.

A fixed shortlist misses the words a conversation is about (``debounce``, ``market``), which then recur. So the shortlist can
also learn: ``top16384+4096`` keeps 16384 fixed tokens and 4096 slots that are refilled, oldest first, with every token the
draft head is fed, which is every prompt token and every generated one.

``FT_MTP_DRAFT_HEAD`` selects one: ``q4_0``, ``q2_0``, ``top32768``, ``top16384+4096``, or a fixed shortlist of a lower-bit
copy as ``top32768:q4_0``. The fixed tokens are the first ids of the vocabulary (BPE ids are roughly frequency ordered, which
measured as good as a corpus ranking), or the head of ``FT_MTP_DRAFT_RANK``, a ``torch.save``d 1-D tensor of token ids, most
useful first. Unset, drafts use the target's head as before.
"""

from __future__ import annotations

import torch

from freetoken.layers.quantization.requant import (  # noqa: E402,F401  the quantizers live with the other GGUF weight code
    CACHE_ENV, FORMATS as _FORMATS, Q2_0_SYM, Q4_0, cached_requantize, quantize_q2_0_sym, quantize_q4_0, requantize,
)


class DraftHead:
    """``tokens(x)``: the greedy draft at each row of ``x [rows, k]`` from a cheaper copy of the head's packed rows."""

    def __init__(self, w: torch.Tensor, ggml_type: int, k: int, spec: str, rank: torch.Tensor | None = None) -> None:
        from freetoken.layers.quantization.ggml_types import pad_rows

        self.spec, self.k, self.ggml_type, self.lut = spec, k, ggml_type, None
        self.fixed = self.dynamic = 0
        vocab = w.shape[0]
        for part in spec.split(":"):
            if part.startswith("top"):
                fixed, _, dynamic = part[3:].partition("+")
                self.fixed, self.dynamic = int(fixed), int(dynamic or 0)
                order = torch.arange(vocab) if rank is None else rank
                ids = order[: self.fixed + self.dynamic].to(device=w.device, dtype=torch.int64)
                if (ids.numel() != self.fixed + self.dynamic or self.fixed <= 0 or int(ids.min()) < 0 or int(ids.max()) >= vocab
                        or ids.unique().numel() != ids.numel()):
                    raise ValueError("a shortlist needs that many distinct token ids inside the vocabulary")
                if self.dynamic:
                    # the learned slots start as the next tokens of the ranking, so every slot always holds a real token
                    self.source = w
                    self.slot_of = torch.full((vocab,), -1, dtype=torch.int64, device=w.device)
                    self.slot_of[ids] = torch.arange(ids.numel(), device=w.device)
                    self.head = torch.zeros((), dtype=torch.int64, device=w.device)
                    self.lut = ids.clone()
                else:
                    self.lut = ids.to(torch.int32)
                w = w.index_select(0, ids)
            elif part in _FORMATS:
                if self.dynamic:
                    raise ValueError("a learning shortlist copies the head's own rows; it cannot also be requantized")
                w = cached_requantize(w, self.ggml_type, k, _FORMATS[part])
                self.ggml_type = _FORMATS[part]
            else:
                raise ValueError(f"unknown draft head {part!r}: use q4_0, q2_0, top<N>, top<N>+<learned> or top<N>:<format>")
        self.rows = self.lut.numel() if self.lut is not None else w.shape[0] - pad_rows(self.ggml_type, k)
        if w.shape[0] == self.rows and pad_rows(self.ggml_type, k):
            w = torch.cat([w, w.new_zeros(pad_rows(self.ggml_type, k), w.shape[1])])
        self.w = w.contiguous()

    @property
    def megabytes(self) -> float:
        return self.w.numel() / 1e6

    def observe(self, tokens: torch.Tensor) -> None:
        """Insert unseen tokens in order, preserving distinct slots even when a batch repeats a token.

        GPU updates use ordered kernels with fixed launch shapes for graph capture.
        """
        if not self.dynamic:
            return
        ids = tokens.reshape(-1)[-self.dynamic :].to(torch.int64)
        if ids.is_cuda:
            for chunk in ids.split(_KERNEL_MAX_TOKENS):
                _observe_launch(self, chunk.contiguous())
            return
        start = int(self.head)
        for i, token in enumerate(ids.tolist()):
            if 0 <= token < self.slot_of.numel() and int(self.slot_of[token]) < 0:
                target = self.fixed + (start + i) % self.dynamic
                self.slot_of[self.lut[target]] = -1
                self.w[target].copy_(self.source[token])
                self.lut[target] = token
                self.slot_of[token] = target
        self.head += ids.numel()

    def logits(self, x: torch.Tensor) -> torch.Tensor:
        from freetoken.kernel import ggml

        return ggml.mul_mat(self.w[: self.rows], self.ggml_type, x)

    def tokens(self, x: torch.Tensor) -> torch.Tensor:
        best = self.logits(x).argmax(dim=-1)
        return (self.lut[best] if self.lut is not None else best).to(torch.int32)

    def tokens_and_conf(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """The drafts and each one's softmax probability over the shortlist (an upper bound on its full-vocabulary one)."""
        logits = self.logits(x).float()
        top, best = logits.max(dim=-1)
        token = (self.lut[best] if self.lut is not None else best).to(torch.int32)
        return token, torch.exp(top - torch.logsumexp(logits, dim=-1))


_KERNEL_MAX_TOKENS = 64
_observe_kernel = None


def _observe_launch(head: "DraftHead", ids: torch.Tensor) -> None:
    """:meth:`DraftHead.observe` as one single-program kernel: the tokens are taken in order, so two copies of a new token in one
    call share a slot (the tensor version may give each its own)."""
    global _observe_kernel
    if _observe_kernel is None:
        import triton
        import triton.language as tl

        @triton.jit
        def kernel(ids_ptr, slot_ptr, lut_ptr, head_ptr, w_ptr, src_ptr, N, FIXED: tl.constexpr, DYN: tl.constexpr,
                   RB: tl.constexpr, VOCAB: tl.constexpr, BLOCK: tl.constexpr):
            start = tl.load(head_ptr)
            offs = tl.arange(0, BLOCK)
            for i in range(N):
                token = tl.load(ids_ptr + i)
                if (token >= 0) & (token < VOCAB):
                    if tl.load(slot_ptr + token) < 0:
                        target = FIXED + (start + i) % DYN
                        tl.store(slot_ptr + tl.load(lut_ptr + target), -1)
                        for b in range(0, RB, BLOCK):
                            mask = b + offs < RB
                            tl.store(w_ptr + target * RB + b + offs, tl.load(src_ptr + token * RB + b + offs, mask=mask), mask=mask)
                        tl.store(lut_ptr + target, token)
                        tl.store(slot_ptr + token, target)
            tl.store(head_ptr, start + N)

        _observe_kernel = kernel
    rb = head.w.shape[1]
    _observe_kernel[(1,)](ids, head.slot_of, head.lut, head.head.view(1), head.w, head.source, ids.numel(), FIXED=head.fixed,
                          DYN=head.dynamic, RB=rb, VOCAB=head.slot_of.numel(), BLOCK=1024, num_warps=4)


def head_weight(lm) -> tuple[torch.Tensor, int, int] | None:
    """``(packed rows, ggml type, width)`` of an untied GGUF LM head held as one packed segment, or ``None``."""
    from freetoken.layers.quantization.ggml_types import is_quantized, segment_param

    segments = getattr(lm, "_ggml_segments", None)
    if getattr(lm, "tied_embedding", None) is not None or segments is None or len(segments) != 1 or not is_quantized(segments[0].ggml_type):
        return None
    if getattr(lm, "bias", None) is not None or getattr(lm, "ggml_scale", None) is not None:
        return None
    w = getattr(lm, segment_param(0))[: segments[0].rows]
    return w, int(segments[0].ggml_type), int(lm.quant_method.cfg.in_features)


def load_rank(path: str | None) -> torch.Tensor | None:
    return None if not path else torch.load(path, map_location="cpu").to(torch.int64).flatten()


class DraftShadow:
    """Diagnostics: run candidate heads beside the target's and count how often each drafts the same token. The counters and a
    ring of the target head's draft tokens live on the GPU, so this works inside captured graphs; a thread saves them."""

    RING = 1 << 18

    def __init__(self, heads: list[DraftHead], path: str, device: torch.device) -> None:
        self.heads, self.path = heads, path
        self.agree = torch.zeros(len(heads), dtype=torch.int64, device=device)
        self.total = torch.zeros((), dtype=torch.int64, device=device)
        self.ring = torch.full((self.RING,), -1, dtype=torch.int32, device=device)
        # per draft and head: [agrees, the head's best logit, its lead over the runner-up], to see whether a miss can be predicted
        self.conf = torch.zeros((self.RING, len(heads), 3), dtype=torch.float16, device=device)
        import threading

        threading.Thread(target=self._dump_loop, daemon=True).start()

    def learn(self, tokens: torch.Tensor) -> None:
        for head in self.heads:
            head.observe(tokens)

    def observe(self, x: torch.Tensor, token: torch.Tensor) -> None:
        n = token.numel()
        self.ring.index_copy_(0, (self.total + torch.arange(n, device=token.device)) % self.RING, token.to(torch.int32).view(-1))
        slots = (self.total + torch.arange(n, device=token.device)) % self.RING
        for i, head in enumerate(self.heads):
            top = head.logits(x).float().topk(2, dim=-1)
            best = top.indices[:, 0]
            same = (head.lut[best] if head.lut is not None else best).view(-1) == token.view(-1)
            self.agree[i] += same.sum()
            self.conf[:, i].index_copy_(0, slots, torch.stack([same.float(), top.values[:, 0], top.values[:, 0] - top.values[:, 1]], -1).to(self.conf.dtype))
        self.total += n

    def _dump_loop(self) -> None:
        import time

        while True:
            time.sleep(5)
            try:
                torch.save({"specs": [h.spec for h in self.heads], "megabytes": [h.megabytes for h in self.heads],
                            "agree": self.agree.cpu(), "total": self.total.cpu(), "ring": self.ring.cpu(), "conf": self.conf.cpu()}, self.path + ".tmp")
                import os

                os.replace(self.path + ".tmp", self.path)
            except Exception as exc:  # diagnostics only
                with open(self.path + ".err", "w") as handle:
                    handle.write(repr(exc))


__all__ = ["DraftHead", "DraftShadow", "cached_requantize", "head_weight", "load_rank", "quantize_q2_0_sym", "quantize_q4_0", "requantize"]
