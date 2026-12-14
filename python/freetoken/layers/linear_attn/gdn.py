from __future__ import annotations

import os

import torch
import torch.nn.functional as F
from freetoken.core import get_global_ctx
from freetoken.distributed import ShardPart, ShardSpec, get_parallel
from freetoken.env import ENV
from freetoken.kernel.causal_conv1d import causal_conv1d_decode, causal_conv1d_varlen, causal_conv1d_verify
from freetoken.layers import BaseOP, GatedRMSNorm, LinearRowParallel
from freetoken.layers.linear import _LinearTPImpl
from freetoken.layers.quantization import QuantConfig
from freetoken.utils import div_even

# FT_GDN_FUSE=graph (default): at decode sizes the output norm, re-tiling and q8_1 quantize run as one generated kernel
# (freetoken.fusion.gdn); 0: the separate launches
_GDN_FUSE = os.environ.get("FT_GDN_FUSE", "graph")
_FUSE_MAX_ROWS = 8
# FT_GDN_SNAP_KERNEL=0: a fused verify builds its conv snapshots with torch (index_select + cat + stack + index_copy) instead of
# kernel/triton/gdn_snap.py (one launch)
_SNAP_KERNEL = os.environ.get("FT_GDN_SNAP_KERNEL", "1") != "0"
_FUSE_CONV_SNAP = os.environ.get("FT_GDN_FUSE_CONV_SNAP", "0") == "1"


class _DepthwiseConv1d(BaseOP):
    """Holds the depthwise conv weight ``[conv_dim, 1, K]`` (key ``conv1d.weight``)."""

    def __init__(self, conv_dim: int, kernel: int):
        self.weight = torch.empty(conv_dim, 1, kernel)


class _GDNInProj(_LinearTPImpl):
    """Fused GDN input projection: the quant method sees one output part per checkpoint tensor, TP cuts each of ``segments`` by head."""

    split_axis = 0

    def __init__(self, input_size: int, output_sizes: list[int], segments: list[int], *, quant_config=None, prefix: str = ""):
        group = get_parallel().tp
        local_sizes = [div_even(rows, group.size) for rows in output_sizes]
        super().__init__(
            input_size, sum(output_sizes), input_size, sum(local_sizes), has_bias=False,
            output_sizes=local_sizes, quant_config=quant_config, prefix=prefix,
            group=group, segments=tuple(ShardPart(rows) for rows in segments),
        )


class GatedDeltaNet(BaseOP):
    """GatedDeltaNet op using the vendored flash-linear-attention triton kernels
    (``freetoken.kernel.fla``) for the recurrence and a per-request
    recurrent + conv state held in ``ctx.linear_state_pool`` (keyed by ``Req.table_idx``).

    Parameter names match HF (``in_proj_qkv``/``in_proj_z``/``in_proj_b``/``in_proj_a``/
    ``conv1d``/``A_log``/``dt_bias``/``norm``/``out_proj``). Handles prefill (incl. chunked
    continuation) and single-token decode; state is fresh when ``req.cached_len == 0``.

    ``output_gate`` is the gate activation name from ``LinearGatedDeltaGroupConfig``
    ("sigmoid" for Qwen3.8-Flash-Next).
    """

    def __init__(
        self, hidden_size, num_k_heads, num_v_heads, head_k_dim, head_v_dim,
        conv_kernel_size, rms_norm_eps, layer_id, output_gate: str = "silu",
        *, quant_config: QuantConfig | None = None, prefix: str = "", out_heads_tiled: bool = False,
    ):
        self.layer_id = layer_id
        tp = get_parallel().tp
        full_key_dim, full_value_dim, full_v_heads = num_k_heads * head_k_dim, num_v_heads * head_v_dim, num_v_heads
        num_k_heads = div_even(num_k_heads, tp.size)
        num_v_heads = div_even(num_v_heads, tp.size)
        self._out_heads_tiled = out_heads_tiled
        # The fla chunk/decode kernels read+write the recurrent state and the per-chunk h as
        # [V, K] while the LinearStatePool declares it [K, V]; these coincide (and the
        # hybrid-radix snapshot scatter h[h_row]->slot is a plain copy) only when the two head
        # dims are equal. Qwen3.5/3.6/3.8 satisfy this (128/128); guard any future config.
        assert head_k_dim == head_v_dim, (
            f"GatedDeltaNet requires head_k_dim == head_v_dim, got {head_k_dim} != {head_v_dim}"
        )
        self.num_k_heads = num_k_heads
        self.num_v_heads = num_v_heads
        self.head_k_dim = head_k_dim
        self.head_v_dim = head_v_dim
        self.key_dim = num_k_heads * head_k_dim
        self.value_dim = num_v_heads * head_v_dim
        self.conv_dim = 2 * self.key_dim + self.value_dim
        self.conv_kernel_size = conv_kernel_size
        # quantized checkpoints quantize qkv|z but not b|a, so the fusion splits into a qkvz GEMM and a ba GEMM with their own schemes (matches sglang / vLLM)
        self._split_in_proj = (
            quant_config is not None and quant_config.scheme_for(f"{prefix}.in_proj_qkvz") is not None
        )

        self._in_proj_split = [self.conv_dim, self.value_dim, num_v_heads, num_v_heads]
        # q, k and v each split by head inside the one conv stream
        qkv_segments = [full_key_dim, full_key_dim, full_value_dim]
        full_conv_dim = sum(qkv_segments)
        if self._split_in_proj:
            self.in_proj_qkvz = _GDNInProj(
                hidden_size, [full_conv_dim, full_value_dim], [*qkv_segments, full_value_dim],
                quant_config=quant_config, prefix=f"{prefix}.in_proj_qkvz",
            )
            self.in_proj_ba = _GDNInProj(
                hidden_size, [full_v_heads, full_v_heads], [full_v_heads, full_v_heads],
                quant_config=quant_config, prefix=f"{prefix}.in_proj_ba",
            )
        else:
            # Fused input projection (one GEMM instead of four): qkv | z | b | a.
            self.in_proj = _GDNInProj(
                hidden_size, [full_conv_dim, full_value_dim, full_v_heads, full_v_heads],
                [*qkv_segments, full_value_dim, full_v_heads, full_v_heads],
                quant_config=quant_config, prefix=f"{prefix}.in_proj",
            )
        self.conv1d = _DepthwiseConv1d(self.conv_dim, conv_kernel_size)
        self.conv1d.register_shard("weight", ShardSpec(0, tuple(ShardPart(rows) for rows in qkv_segments)))
        # Recurrence-gating params kept in fp32 (exp/softplus is precision-sensitive,
        # and the fla kernel reads them as fp32) -- matches HF/sglang, and avoids a
        # per-call .float() upcast before the decode kernel. The weight loader exempts
        # *.A_log / *.dt_bias from the model-dtype downcast.
        self.dt_bias = torch.empty(num_v_heads, dtype=torch.float32)
        self.A_log = torch.empty(num_v_heads, dtype=torch.float32)
        self.register_shard("dt_bias", ShardSpec(0))
        self.register_shard("A_log", ShardSpec(0))
        self.norm = GatedRMSNorm(head_v_dim, eps=rms_norm_eps, activation=output_gate)
        self.out_proj = LinearRowParallel(
            full_value_dim, hidden_size, has_bias=False,
            quant_config=quant_config, prefix=f"{prefix}.out_proj",
        )

    def _gate_params(self, a: torch.Tensor, b: torch.Tensor):
        beta = b.sigmoid()
        g = -self.A_log.exp() * F.softplus(a.float() + self.dt_bias)
        return g, beta

    def _conv_weight(self) -> torch.Tensor:
        return self.conv1d.weight.squeeze(1)  # [conv_dim, kernel] for the fused kernel

    def _conv_prefill(self, conv_in, pool, li, cu_seqlens, cache_indices, has_initial_state) -> torch.Tensor:
        """Varlen causal conv (fused sgl_kernel) with silu; reads/updates each request's
        conv state in place by ``cache_indices`` slot. ``conv_in`` [total, conv_dim].
        ``cu_seqlens`` / ``cache_indices`` / ``has_initial_state`` come from FLAMetadata."""
        # [conv_dim, total]; channel-last keeps it a view of the token-major input
        x = conv_in.t() if ENV.GDN_CONV_CHANNEL_LAST else conv_in.transpose(0, 1).contiguous()
        out = causal_conv1d_varlen(x, self._conv_weight(), pool.conv_states[li],
                                   cu_seqlens, cache_indices, has_initial_state)
        return out.transpose(0, 1)  # [total, conv_dim]

    def _conv_decode(self, conv_in: torch.Tensor, table_idx: torch.Tensor, pool, li: int) -> torch.Tensor:
        """Single-token causal conv update (fused sgl_kernel) by ``table_idx`` slot;
        updates conv state in place, no host loop -> CUDA-graph capturable.
        ``conv_in`` [B, conv_dim] -> silu(conv) [B, conv_dim]."""
        return causal_conv1d_decode(conv_in, pool.conv_states[li], self._conv_weight(), table_idx)

    def _conv_verify(self, conv_in: torch.Tensor, fla, pool, li: int) -> torch.Tensor:
        """Causal conv over a verify batch's rows: rolls the live conv state as if every row were accepted and parks each row's window in ``fla.verify_scratch``."""
        total = conv_in.shape[0]
        bs = fla.cu_seqlens.numel() - 1
        # free views both ways: the conv reads any strides and writes token-major output
        x = conv_in.reshape(bs, total // bs, -1).transpose(1, 2)
        out = causal_conv1d_verify(x, pool.conv_states[li], self._conv_weight(), fla.cache_indices, fla.verify_scratch.conv_window[li])
        return out.transpose(1, 2).reshape(total, -1)

    def _write_track_snapshot(self, pool, li: int, conv_in: torch.Tensor,
                              h: torch.Tensor, fla) -> None:
        """Snapshot this layer's recurrent + conv state at the chunk-aligned track boundary
        into a donatable pool slot, on the forward stream (hybrid-radix extra_buffer path).
        SSM: ``recurrent_states[li, dst] = h[0, h_row]`` -- a DIRECT copy (h is [V,K], the
        state pool is [K,V]; they coincide because GDN requires head_k_dim == head_v_dim).
        Conv: the last (kernel-1) raw conv-input timesteps ending at the boundary."""
        rec = pool.recurrent_states[li]
        rec.index_copy_(0, fla.track_dst, h[0, fla.track_h_row].to(rec.dtype))
        cv = pool.conv_states[li]
        # conv_in [total, conv_dim]; gather the (kernel-1) window per tracked req.
        conv_win = conv_in[fla.track_conv_src].transpose(-1, -2).contiguous()  # [nt, conv_dim, K-1]
        cv.index_copy_(0, fla.track_dst, conv_win.to(cv.dtype))

    def _decode_kernel(self, q, k, v, a, b, state_source, indices, cu_seqlens) -> torch.Tensor:
        """Fused fla decode kernel: gating + in-kernel l2norm + recurrent update + per-request state read/write-by-index, all
        in one kernel (no gather/scatter, no clone, no external l2norm). q/k stay at num_k_heads (the kernel handles GQA)."""
        from freetoken.kernel.fla import fused_sigmoid_gating_delta_rule_update

        return fused_sigmoid_gating_delta_rule_update(
            A_log=self.A_log, a=a, dt_bias=self.dt_bias,  # already fp32 (stored fp32)
            softplus_beta=1.0, softplus_threshold=20.0,
            q=q, k=k, v=v, b=b,
            initial_state_source=state_source,
            initial_state_indices=indices,  # already int32 (built int32 by build_fla_metadata)
            scale=self.head_k_dim ** -0.5, use_qk_l2norm_in_kernel=True, cu_seqlens=cu_seqlens,
        )[0]  # [B, num_v, V]

    def _decode_rows(self, conv_in, a, b, idx, pool, li, cu_seqlens, dtype) -> torch.Tensor:
        """One token per request through the decode conv + recurrence, updating slots ``idx`` in place."""
        mixed = self._conv_decode(conv_in, idx, pool, li)  # [B, conv_dim]
        B = mixed.shape[0]
        qf, kf, vf = torch.split(mixed, [self.key_dim, self.key_dim, self.value_dim], dim=-1)
        q = qf.reshape(1, B, self.num_k_heads, self.head_k_dim).to(dtype)
        k = kf.reshape(1, B, self.num_k_heads, self.head_k_dim).to(dtype)
        v = vf.reshape(1, B, self.num_v_heads, self.head_v_dim).to(dtype)
        return self._decode_kernel(q, k, v, a, b, pool.recurrent_states[li], idx, cu_seqlens)

    def _verify(self, conv_in, a, b, pool, li, fla, spec, dtype) -> torch.Tensor:
        """A speculative verify: rows are step-major, ``B`` requests per step, each step through the
        decode kernels exactly as a plain decode step would run it. The state after each of the first
        ``k`` steps is copied to that step's snapshot slots, so a partial accept restores it."""
        B = spec.num_reqs
        if ENV.GDN_FUSED_VERIFY and spec.step is None and spec.k >= 1:
            return self._verify_fused(conv_in, a, b, pool, li, fla, spec, dtype)
        steps = range(spec.k + 1) if spec.step is None else (spec.step,)
        cu = fla.cu_seqlens[: B + 1]
        rec, conv = pool.recurrent_states[li], pool.conv_states[li]
        outs = []
        for i, s in enumerate(steps):
            rows = slice(i * B, (i + 1) * B)
            idx = fla.cache_indices[rows]
            outs.append(self._decode_rows(conv_in[rows], a[rows], b[rows], idx, pool, li, cu, dtype))
            if s < spec.k:
                dst = spec.snap_slots[s]
                rec.index_copy_(0, dst, rec.index_select(0, idx))
                conv.index_copy_(0, dst, conv.index_select(0, idx))
        return outs[0] if len(outs) == 1 else torch.cat(outs, dim=0)

    @staticmethod
    def _verify_slots(spec, fla, k: int, B: int, rows: int, base: int):
        """``(dst, first, cu_seqlens)`` of a fused verify, the same for every GDN layer of the forward: made by the first layer and
        kept on ``spec`` (three to four launches per layer otherwise). ``dst``: the snapshot slots step-major, like the conv
        windows stacked for them; ``first``: request i's snapshots start at ``spec_slot(first[i])``; ``cu_seqlens``: a verify's
        rows are decode rows, so ``[0, 1, .., B]`` becomes ``rows`` apart."""
        # a graph capture follows an eager forward of the same batch: the graph must make its own (from the static slot
        # buffers it replays with), never read the eager ones, which are freed after the capture and hold that step's slots
        key = (id(spec.snap_slots), k, id(fla), base, torch.cuda.is_current_stream_capturing())
        made = getattr(spec, "_gdn_verify_slots", None)
        if made is None or made[0] != key:
            made = spec._gdn_verify_slots = (key, torch.cat(spec.snap_slots[:k]), (spec.snap_slots[0] - base).to(torch.int32),
                                             fla.cu_seqlens[: B + 1] * rows)
        return made[1:]

    def _verify_fused(self, conv_in, a, b, pool, li, fla, spec, dtype) -> torch.Tensor:
        """``_verify`` in a fixed number of launches (FREETOKEN_GDN_FUSED_VERIFY): each request's ``k + 1`` rows
        through one conv update, then one varlen recurrence over every request's rows that writes the state
        after each of the first ``k`` rows straight into that request's snapshot slots and leaves the state after
        all ``k + 1`` in the live slot. The conv snapshots are the window before the verify shifted by ``s + 1`` rows.

        Request ``i``'s snapshot slots are contiguous (``spec_slot(i * K + s)``), so the kernel only needs each
        request's first slot, taken from ``snap_slots[0]`` on the device (graph-safe, no ``K`` on the host)."""
        from freetoken.kernel.fla import fused_sigmoid_gating_delta_rule_update

        k, B = spec.k, spec.num_reqs
        rows = k + 1
        idx = fla.cache_indices[:B]
        rec, conv = pool.recurrent_states[li], pool.conv_states[li]
        base = pool.spec_slot(0)
        state_len = self._conv_weight().shape[-1] - 1
        # rows are step-major (row s * B + i); the conv and the varlen recurrence want each request's rows together
        x = conv_in.view(rows, B, self.conv_dim).permute(1, 2, 0)  # [B, conv_dim, rows], strided
        dst, first, cu = self._verify_slots(spec, fla, k, B, rows, base)
        if _SNAP_KERNEL and _FUSE_CONV_SNAP and torch.version.hip is not None and conv_in.is_cuda:
            from freetoken.kernel.triton.causal_conv1d_triton import causal_conv1d_verify as conv_with_snapshots

            mixed = conv_with_snapshots(x, conv, self._conv_weight(), idx, None, snapshot_slots=dst)
            mixed = mixed.transpose(1, 2).reshape(B * rows, self.conv_dim)
        elif _SNAP_KERNEL and conv_in.is_cuda and conv_in.stride(1) == 1:
            # the conv snapshots straight from the live window and the verify rows, before the conv rolls them in place
            from freetoken.kernel.triton.gdn_snap import write_conv_snapshots

            write_conv_snapshots(conv, conv_in, idx, dst, k, B, state_len)
            mixed = self._conv_decode(x, idx, pool, li).transpose(1, 2).reshape(B * rows, self.conv_dim)  # request-major
        else:
            prior = conv.index_select(0, idx)[..., :state_len]  # the window before this verify (the kernel keeps it first)
            window = torch.cat([prior, x], dim=-1)  # built before the conv, which may update its input in place
            mixed = self._conv_decode(x, idx, pool, li).transpose(1, 2).reshape(B * rows, self.conv_dim)  # request-major
            conv[:, :, :state_len].index_copy_(
                0, dst, torch.stack([window[:, :, s + 1 : s + 1 + state_len] for s in range(k)]).flatten(0, 1).to(conv.dtype)
            )
        qf, kf, vf = torch.split(mixed, [self.key_dim, self.key_dim, self.value_dim], dim=-1)
        q = qf.reshape(1, B * rows, self.num_k_heads, self.head_k_dim).to(dtype)
        kk = kf.reshape(1, B * rows, self.num_k_heads, self.head_k_dim).to(dtype)
        v = vf.reshape(1, B * rows, self.num_v_heads, self.head_v_dim).to(dtype)

        def by_request(t):
            return t.view(rows, B, -1).transpose(0, 1).reshape(B * rows, -1)

        out = fused_sigmoid_gating_delta_rule_update(
            A_log=self.A_log, a=by_request(a), dt_bias=self.dt_bias, softplus_beta=1.0, softplus_threshold=20.0,
            q=q, k=kk, v=v, b=by_request(b),
            initial_state_source=rec, initial_state_indices=idx,
            scale=self.head_k_dim ** -0.5, use_qk_l2norm_in_kernel=True,
            cu_seqlens=cu,
            intermediate_states_buffer=rec[base : base + pool.num_spec_slots].unsqueeze(1),  # one step per slot
            intermediate_state_indices=first, intermediate_steps=k,
        )[0]  # [B * rows, num_v, V], request-major
        return out.view(B, rows, *out.shape[1:]).transpose(0, 1).reshape(rows * B, *out.shape[1:])

    def _fused_tail(self, core_out: torch.Tensor, z: torch.Tensor, total: int) -> torch.Tensor | None:
        """Gated norm, head re-tiling and the q8_1 quantize in one generated kernel, straight into ``out_proj``'s vector GEMV.

        ``None`` when that does not apply (FT_GDN_FUSE=0, a prefill-sized batch, an ``out_proj`` that is not all vector-kernel GGUF)."""
        if _GDN_FUSE != "graph" or not core_out.is_cuda or total > _FUSE_MAX_ROWS:
            return None
        if core_out.dtype != z.dtype or core_out.dtype not in (torch.float16, torch.bfloat16) or self.head_v_dim % 32:
            return None
        if self.norm.weight.dtype != core_out.dtype or self.num_v_heads % self.num_k_heads:
            return None
        from freetoken.kernel import ggml
        from freetoken.layers.quantization.ggml_types import is_quantized
        from freetoken.layers.quantization.linear.gguf import GGUFLinearMethod

        proj = self.out_proj
        if not isinstance(getattr(proj, "quant_method", None), GGUFLinearMethod) or not all(
            is_quantized(s.ggml_type) and ggml.uses_mmvq(s.ggml_type, total) for s in proj._ggml_segments
        ):
            return None
        from freetoken.fusion.gdn import tail_configs, tail_kernel

        kernel = tail_kernel(self.num_k_heads, self.num_v_heads // self.num_k_heads, self.head_v_dim, float(self.norm.eps),
                             core_out.dtype, self.norm.activation, self._out_heads_tiled)
        core = core_out.reshape(total, -1)
        z2 = z.reshape(total, -1)
        if core.stride(1) != 1 or z2.stride(1) != 1:
            return None
        xq = kernel({"core": core, "z": z2, "w": self.norm.weight}, tail_configs(kernel, total, core.device.index))["xq"]
        # the vector GEMV reads only the blocks; the float input gives it the shape and dtype
        return proj.quant_method.kernel.apply(proj, core.new_empty(total, self.value_dim), xq=xq)

    def forward(self, hidden_states: torch.Tensor, cache_layer_id: int | None = None) -> torch.Tensor:
        """``cache_layer_id``: the state-pool layer this call reads and writes, when it is not ``layer_id`` (a looped model's
        later passes of this layer keep their own state under cache-only ids)."""
        ctx = get_global_ctx()
        batch = ctx.batch
        pool = ctx.linear_state_pool
        total = hidden_states.shape[0]
        dtype = hidden_states.dtype

        # Per-forward GDN metadata (cu_seqlens / cache_indices / continuation flags),
        # built once and shared by all GDN layers. The scheduler/graph set it; build it
        # lazily here (cached on the batch) for direct-op callers (tests).
        fla = batch.fla_metadata
        if fla is None:
            from freetoken.attention.linear import build_fla_metadata

            fla = build_fla_metadata(batch, hidden_states.device, pool)
            batch.fla_metadata = fla

        if self._split_in_proj:
            qkvz = self.in_proj_qkvz.forward(hidden_states)
            conv_in, z = torch.split(qkvz, [self.conv_dim, self.value_dim], dim=-1)
            ba = self.in_proj_ba.forward(hidden_states)
            b, a = torch.split(ba, [self.num_v_heads, self.num_v_heads], dim=-1)
        else:
            proj = self.in_proj.forward(hidden_states)
            conv_in, z, b, a = torch.split(proj, self._in_proj_split, dim=-1)
        z = z.reshape(total, self.num_v_heads, self.head_v_dim)
        li = pool.local_index(self.layer_id if cache_layer_id is None else cache_layer_id)

        spec = getattr(batch, "spec", None)
        if spec is not None:
            core_out = self._verify(conv_in, a, b, pool, li, fla, spec, dtype)
        elif batch.is_decode:
            core_out = self._decode_rows(conv_in, a, b, fla.cache_indices, pool, li, fla.cu_seqlens, dtype)
        elif batch.phase == "verify":
            # Fused fla decode kernel: gating + in-kernel l2norm + recurrent update +
            # per-request state read/write-by-index, all in one kernel (no gather/scatter,
            # no clone, no external l2norm). q/k stay at num_k_heads (kernel handles GQA).
            # A verify only reads the live state and stashes each row's inputs; LinearVerifyScratch.commit replays the accepted rows into it.
            from freetoken.kernel.fla import fused_sigmoid_gating_delta_rule_update

            verify = batch.phase == "verify"
            if verify:
                mixed = self._conv_verify(conv_in, fla, pool, li)
            else:
                mixed = self._conv_decode(conv_in, fla.cache_indices, pool, li)  # [B, conv_dim]
            qf, kf, vf = torch.split(mixed, [self.key_dim, self.key_dim, self.value_dim], dim=-1)
            q = qf.reshape(1, total, self.num_k_heads, self.head_k_dim).to(dtype)
            k = kf.reshape(1, total, self.num_k_heads, self.head_k_dim).to(dtype)
            v = vf.reshape(1, total, self.num_v_heads, self.head_v_dim).to(dtype)
            core_out = fused_sigmoid_gating_delta_rule_update(
                A_log=self.A_log, a=a, dt_bias=self.dt_bias,  # already fp32 (stored fp32)
                softplus_beta=1.0, softplus_threshold=20.0,
                q=q, k=k, v=v, b=b,
                initial_state_source=pool.recurrent_states[li],
                initial_state_indices=fla.cache_indices,  # already int32 (built int32 by build_fla_metadata)
                scale=self.head_k_dim ** -0.5, use_qk_l2norm_in_kernel=True, cu_seqlens=fla.cu_seqlens,
                disable_state_update=verify, input_stash=fla.verify_scratch.input_stash(li) if verify else None,
            )[0]  # [total, num_v, V]
        else:
            from freetoken.kernel.fla import chunk_gated_delta_rule

            mixed = self._conv_prefill(
                conv_in, pool, li, fla.cu_seqlens, fla.cache_indices, fla.has_initial_state)
            # fla chunk handles GQA in-kernel: q/k stay at num_k_heads, v at num_v_heads.
            qf, kf, vf = torch.split(mixed, [self.key_dim, self.key_dim, self.value_dim], dim=-1)
            q = qf.reshape(1, total, self.num_k_heads, self.head_k_dim).to(dtype)
            k = kf.reshape(1, total, self.num_k_heads, self.head_k_dim).to(dtype)
            v = vf.reshape(1, total, self.num_v_heads, self.head_v_dim).to(dtype)
            g, beta = self._gate_params(a, b)
            g = g.reshape(1, total, self.num_v_heads)
            beta = beta.float().reshape(1, total, self.num_v_heads)
            # The chunk kernel reads + writes back initial_state[cache_indices] in place;
            # fresh sequences (cached_len==0) must start from a zeroed slot.
            if fla.fresh_state_indices is not None:
                pool.recurrent_states[li].index_fill_(0, fla.fresh_state_indices, 0.0)
            o, _, h = chunk_gated_delta_rule(
                q=q, k=k, v=v, g=g, beta=beta, scale=self.head_k_dim ** -0.5,
                initial_state=pool.recurrent_states[li], initial_state_indices=fla.cache_indices.to(torch.int32),
                cu_seqlens=fla.cu_seqlens.to(torch.int64), head_first=False,
                use_qk_l2norm_in_kernel=True,
            )
            core_out = o[0]  # [total, num_v_heads, head_v_dim]
            if fla.track_dst is not None:
                self._write_track_snapshot(pool, li, conv_in, h, fla)

        fused = self._fused_tail(core_out, z, total)
        if fused is not None:
            return fused
        core_out = core_out.reshape(-1, self.head_v_dim)
        z = z.reshape(-1, self.head_v_dim)
        out = self.norm.forward(core_out, z).reshape(total, -1)
        if self._out_heads_tiled:
            # grouped value heads (k-head major) -> tiled (k-head minor), the column order of a GGUF ssm_out
            r = self.num_v_heads // self.num_k_heads
            out = out.view(total, self.num_k_heads, r, self.head_v_dim).transpose(1, 2).reshape(total, -1)
        return self.out_proj.forward(out)


__all__ = ["GatedDeltaNet"]
