"""DSV41 KV compressor: ``compress_ratio`` consecutive tokens -> one latent (reference ``Compressor``).

* ratio 1 (the CED decoder source): a plain bf16 projection + RMSNorm, one latent per token.
* ratio > 1 (the encoder sources): ``wkv`` / ``wgate`` promoted to fp32, a softmax over the group's
  gate scores pools the group's ``wkv`` rows; the trailing partial group is carried across chunks
  and decode steps in the pool's compress-state ring (per window page, so a page-aligned radix hit
  resumes it by value -- see ``DSV41SparseAttnBackend`` for the addressing).

Returns the latent BEFORE RoPE: the indexer key is projected from the unrotated latent, the
attention layer rotates and quantizes it afterwards.
"""

from __future__ import annotations

import os

import torch
import torch.nn.functional as F
from freetoken.core import get_global_ctx
from freetoken.layers import BaseOP, LinearReplicated, RMSNorm

from .args import DeepseekV41Args


class Compressor(BaseOP):
    def __init__(self, args: DeepseekV41Args, layer_id: int, ratio: int, *, quant_config=None, prefix: str = ""):
        assert ratio >= 1
        self.layer_id = layer_id
        self.ratio = ratio
        self.dim = args.dim
        self.head_dim = args.head_dim
        self.window = args.window_size
        if ratio > 1:
            # fp32 like the reference (the softmax pooling runs in fp32); the checkpoint ships bf16
            self.wkv = torch.empty(args.head_dim, args.dim, dtype=torch.float32)
            self.wgate = torch.empty(args.head_dim, args.dim, dtype=torch.float32)
        else:
            self.wkv = LinearReplicated(args.dim, args.head_dim, has_bias=False, quant_config=quant_config, prefix=f"{prefix}.wkv")
        self.norm = RMSNorm(args.head_dim, args.norm_eps)

    @property
    def attn(self):
        return get_global_ctx().attn_backend

    def _project(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """fp32 ``wkv`` / ``wgate`` projections."""
        xf = x.float()
        return F.linear(xf, self.wkv), F.linear(xf, self.wgate)

    # ----- prefill -----------------------------------------------------------------------
    def needs_tail_carry(self, start_pos: int) -> bool:
        """Whether a prefill from ``start_pos`` resumes a partial group (never at a page-aligned start)."""
        return self.ratio > 1 and start_pos % self.ratio != 0

    def forward_prefill(
        self, x: torch.Tensor, start_pos: int, window_slots: torch.Tensor, tail_window_slot: int | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Compress the tokens ``[start_pos, start_pos + n)`` of one request.

        ``window_slots`` are the tokens' window slots (the ring block of each window page carries the
        partial group); ``tail_window_slot`` is the previous token's slot, needed only when
        ``needs_tail_carry(start_pos)``. Returns ``(latent [G, head_dim] bf16 pre-RoPE, group_starts [G]
        int64)`` for every group that completed in this call.
        """
        n = x.shape[0]
        device = x.device
        if self.ratio == 1:
            latent = self.norm.forward(self.wkv.forward(x))
            return latent, torch.arange(start_pos, start_pos + n, device=device)

        ratio, d = self.ratio, self.head_dim
        kv, score = self._project(x)
        # the partial group in progress at start_pos: its rows live in the previous token's ring block
        offset = start_pos % ratio
        if offset:
            assert tail_window_slot is not None, "resuming mid-group needs the previous token's window slot"
            carry = self.attn.read_carry(self.layer_id, tail_window_slot)  # [ratio, 2d]
            kv = torch.cat([carry[:offset, :d], kv], dim=0)
            score = torch.cat([carry[:offset, d:], score], dim=0)
        total = kv.shape[0]
        groups = total // ratio
        remainder = total % ratio
        cut = groups * ratio
        if groups:
            kv_g = kv[:cut].view(groups, ratio, d)
            score_g = score[:cut].view(groups, ratio, d)
            pooled = (kv_g * score_g.softmax(dim=1)).sum(dim=1)
            latent = self.norm.forward(pooled.to(x.dtype))
        else:
            latent = x.new_empty(0, d)
        group_starts = (start_pos - offset) + ratio * torch.arange(groups, device=device)
        # ring: the reset block at every page boundary crossed (a page holds whole groups), and the
        # in-progress tail (the remainder rows) on the last page so decode / the next chunk resume
        end = start_pos + n
        self.attn.write_boundary_carries(self.layer_id, lo=start_pos, hi=end, window_slots=window_slots)
        if end % self.window != 0:
            block = self._carry_block(kv[cut:], score[cut:], remainder)
            self.attn.write_carry(self.layer_id, int(window_slots[-1].item()), block)
        return latent, group_starts

    def _carry_block(self, kv_tail: torch.Tensor, score_tail: torch.Tensor, filled: int) -> torch.Tensor:
        ratio, d = self.ratio, self.head_dim
        ks = kv_tail.new_zeros(ratio, d)
        ss = kv_tail.new_full((ratio, d), float("-inf"))
        if filled:
            ks[:filled] = kv_tail
            ss[:filled] = score_tail
        return torch.cat([ks, ss], dim=-1)

    # ----- decode ------------------------------------------------------------------------
    def forward_decode(self, x: torch.Tensor, pos: torch.Tensor, prev_window_slots: torch.Tensor, window_slots: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """One token per row. Returns ``(latent [B, head_dim] bf16 pre-RoPE, completed [B] bool)``;
        a row whose group did not complete carries a meaningless latent the caller discards."""
        B = x.shape[0]
        if self.ratio == 1:
            latent = self.norm.forward(self.wkv.forward(x))
            return latent, torch.ones(B, dtype=torch.bool, device=x.device)

        from freetoken.kernel.triton.dsv4.compress import gated_pool

        ratio, d = self.ratio, self.head_dim
        kv, score = self._project(x)
        idx = (pos % ratio).view(B, 1, 1).expand(B, 1, d)
        # A verify batch carries k + 1 consecutive positions of each request, rows step-major: a row's carry
        # is the block the previous position wrote, so the rows run in step order, one write before the next read.
        spec = get_global_ctx().batch.spec
        n = spec.num_reqs if spec is not None and B == (spec.k + 1) * spec.num_reqs else B
        ks_steps, ss_steps = [], []
        for lo in range(0, B, n):
            rows = slice(lo, lo + n)
            block = self.attn.read_carry_blocks(self.layer_id, prev_window_slots[rows])  # [n, ratio, 2d]
            k_step = block[..., :d].clone().scatter_(1, idx[rows], kv[rows].unsqueeze(1))
            s_step = block[..., d:].clone().scatter_(1, idx[rows], score[rows].unsqueeze(1))
            self.attn.write_carry_blocks(self.layer_id, window_slots[rows], torch.cat([k_step, s_step], dim=-1))
            ks_steps.append(k_step)
            ss_steps.append(s_step)
        ks, ss = torch.cat(ks_steps), torch.cat(ss_steps)
        completed = (pos + 1) % ratio == 0
        fused = self._fused_pool_norm(ks, ss, x.dtype)
        if fused is not None:
            return fused, completed
        pooled = gated_pool(ks, ss, x.dtype).view(B, d)
        return self.norm.forward(pooled), completed

    def _fused_pool_norm(self, ks: torch.Tensor, ss: torch.Tensor, out_dtype: torch.dtype) -> torch.Tensor | None:
        """FT_DSV41_FUSE_POOL=1: the gated pool and the latent norm as generated kernels (fusion.glue); kernel-level parity only,
        so it is opt-in until an end-to-end run validates it."""
        if os.environ.get("FT_DSV41_FUSE_POOL", "0") != "1" or not ks.is_cuda or not (ks.is_contiguous() and ss.is_contiguous()):
            return None
        from freetoken.fusion import glue, tune
        from freetoken.fusion.compile import KernelConfig

        B, ratio, d = ks.shape
        w = self.norm.weight
        kernel = glue.softmax_pool_norm_kernel(ratio, d, float(self.norm.eps), ks.dtype, out_dtype, w.dtype)
        if kernel is None:
            return None
        choice = tune.select((kernel,), B, glue.DEFAULT_MAX_ROWS, [KernelConfig(block_n=16, num_warps=8)] * len(kernel.built),
                             ks.device.index)
        if choice is None:
            return None
        return choice[0]({"kv": ks.view(B, -1), "score": ss.view(B, -1), "w": w}, choice[1])["output"]


__all__ = ["Compressor"]
