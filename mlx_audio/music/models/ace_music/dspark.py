# Copyright © 2026 Neywa Labs Inc.
# Native zero-dependency DSpark speculative decoding for ACE Music V1 Flash on Apple Silicon.

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import mlx.core as mx
import mlx.nn as nn

from mlx_audio.lm.models.base import create_attention_mask, create_ssm_mask
from mlx_audio.lm.models.gated_delta import compute_g, gated_delta_update
from mlx_audio.lm.models.rope_utils import initialize_rope

from .sampling import truncate_probs


# ---------------------------------------------------------------------------
# Register-resident deferred-commit Metal GDN kernel (1 state read + 1 write/round)
# ---------------------------------------------------------------------------

_DEFERRED_GDN_SOURCE = r"""
    auto hv_idx = thread_position_in_grid.z;
    auto hk_idx = hv_idx / (Hv / Hk);
    constexpr int n_per_t = Dk / 32;
    auto dk_idx = thread_position_in_threadgroup.x;
    auto dv_idx = thread_position_in_grid.y;

    auto i_state = state_in + (hv_idx * Dv + dv_idx) * Dk;
    const int P = n_pending[0];

    float state[n_per_t];
    for (int i = 0; i < n_per_t; ++i) {
      state[i] = static_cast<float>(i_state[n_per_t * dk_idx + i]);
    }

    // 1. Fold P pending accepted tokens from previous round into state, write once.
    for (int t = 0; t < P; ++t) {
      auto k_ = kp + (t * Hk + hk_idx) * Dk;
      auto v_ = vp + (t * Hv + hv_idx) * Dv;
      float kv_mem = 0.0f;
      for (int i = 0; i < n_per_t; ++i) {
        auto s_idx = n_per_t * dk_idx + i;
        state[i] = state[i] * gp[t * Hv + hv_idx];
        kv_mem += state[i] * k_[s_idx];
      }
      kv_mem = simd_sum(kv_mem);
      auto delta = (v_[dv_idx] - kv_mem) * betap[t * Hv + hv_idx];
      for (int i = 0; i < n_per_t; ++i) {
        state[i] = state[i] + k_[n_per_t * dk_idx + i] * delta;
      }
    }
    if (P > 0) {
      auto o_state = state_out + (hv_idx * Dv + dv_idx) * Dk;
      for (int i = 0; i < n_per_t; ++i) {
        o_state[n_per_t * dk_idx + i] = static_cast<StT>(state[i]);
      }
    }

    // 2. Walk W verify tokens in the same registers, emitting y[0..W-1].
    for (int t = 0; t < W; ++t) {
      auto q_ = q + (t * Hk + hk_idx) * Dk;
      auto k_ = k + (t * Hk + hk_idx) * Dk;
      auto v_ = v + (t * Hv + hv_idx) * Dv;
      float kv_mem = 0.0f;
      for (int i = 0; i < n_per_t; ++i) {
        auto s_idx = n_per_t * dk_idx + i;
        state[i] = state[i] * g[t * Hv + hv_idx];
        kv_mem += state[i] * k_[s_idx];
      }
      kv_mem = simd_sum(kv_mem);
      auto delta = (v_[dv_idx] - kv_mem) * beta[t * Hv + hv_idx];

      float out = 0.0f;
      for (int i = 0; i < n_per_t; ++i) {
        auto s_idx = n_per_t * dk_idx + i;
        state[i] = state[i] + k_[s_idx] * delta;
        out += state[i] * q_[s_idx];
      }
      out = simd_sum(out);
      if (thread_index_in_simdgroup == 0) {
        y[(t * Hv + hv_idx) * Dv + dv_idx] = static_cast<InT>(out);
      }
    }
"""

_DEFERRED_GDN_KERNEL = None


def _get_deferred_gdn_kernel():
    global _DEFERRED_GDN_KERNEL
    if _DEFERRED_GDN_KERNEL is None:
        _DEFERRED_GDN_KERNEL = mx.fast.metal_kernel(
            name="ace_dspark_deferred_gdn",
            input_names=[
                "kp", "vp", "gp", "betap",
                "q", "k", "v", "g", "beta",
                "state_in", "n_pending",
            ],
            output_names=["y", "state_out"],
            source=_DEFERRED_GDN_SOURCE,
        )
    return _DEFERRED_GDN_KERNEL


def deferred_gdn_verify(q, k, v, a, b, A_log, dt_bias, state, pending=None):
    """Run GDN verify for W tokens, optionally folding P pending accepted tokens first.

    Returns ``(y [1, W, Hv, Dv], new_base_state)`` where ``new_base_state`` is the state
    after the P pending tokens (or ``state`` unchanged if ``pending is None``).
    """
    _, w, hk, dk = k.shape
    hv, dv = v.shape[2:]
    g = compute_g(A_log, a, dt_bias)
    beta = mx.sigmoid(b)
    if (
        mx.metal.is_available()
        and mx.default_device() == mx.gpu
        and state is not None
        and q.shape[0] == 1
        and g.ndim == 3
        and dk % 32 == 0
    ):
        if pending is None:
            n_p = 0
            kp = mx.zeros((1, 1, hk, dk), dtype=k.dtype)
            vp = mx.zeros((1, 1, hv, dv), dtype=v.dtype)
            gp = mx.zeros((1, 1, hv), dtype=g.dtype)
            betap = mx.zeros((1, 1, hv), dtype=beta.dtype)
        else:
            kp, vp, ap, bp = pending
            n_p = int(kp.shape[1])
            gp = compute_g(A_log, ap, dt_bias)
            betap = mx.sigmoid(bp)
        y, s_out = _get_deferred_gdn_kernel()(
            inputs=[kp, vp, gp, betap, q, k, v, g, beta, state, mx.array([n_p], dtype=mx.int32)],
            template=[
                ("InT", q.dtype),
                ("StT", state.dtype),
                ("Dk", dk),
                ("Dv", dv),
                ("Hk", hk),
                ("Hv", hv),
                ("W", w),
            ],
            grid=(32, dv, hv),
            threadgroup=(32, 4, 1),
            output_shapes=[(1, w, hv, dv), state.shape],
            output_dtypes=[q.dtype, state.dtype],
        )
        return y, (state if n_p == 0 else s_out)

    base = state
    if pending is not None:
        kp, vp, ap, bp = pending
        _, base = gated_delta_update(kp, kp, vp, ap, bp, A_log, dt_bias, base, use_kernel=False)
    y, _ = gated_delta_update(q, k, v, a, b, A_log, dt_bias, base, use_kernel=False)
    return y, base


# ---------------------------------------------------------------------------
# DSpark 5-layer Qwen3 Cross-Attention Drafter + Vanilla Markov Head
# ---------------------------------------------------------------------------

@dataclass
class DSparkConfig:
    hidden_size: int = 2048
    intermediate_size: int = 6144
    num_hidden_layers: int = 5
    num_attention_heads: int = 8
    num_key_value_heads: int = 2
    head_dim: int = 256
    rms_norm_eps: float = 1e-6
    rope_theta: float = 10_000_000.0
    vocab_size: int = 280845
    block_size: int = 8
    mask_token_id: int = 248077
    markov_rank: int = 256
    target_layer_ids: tuple[int, ...] = (1, 6, 23, 26, 29)

    @classmethod
    def from_dir(cls, path: Path, loop_depth: int = 2) -> "DSparkConfig":
        raw = json.loads((Path(path) / "config.json").read_text())
        by_depth = raw.get("target_layer_ids_by_depth") or {}
        taps = by_depth.get(str(loop_depth)) or raw["target_layer_ids"]
        rp = raw.get("rope_parameters") or {}
        return cls(
            hidden_size=raw["hidden_size"],
            intermediate_size=raw["intermediate_size"],
            num_hidden_layers=raw["num_hidden_layers"],
            num_attention_heads=raw["num_attention_heads"],
            num_key_value_heads=raw["num_key_value_heads"],
            head_dim=raw.get("head_dim", raw["hidden_size"] // raw["num_attention_heads"]),
            rms_norm_eps=raw.get("rms_norm_eps", 1e-6),
            rope_theta=float(rp.get("rope_theta", raw.get("rope_theta", 10_000_000.0))),
            vocab_size=raw["vocab_size"],
            block_size=raw["block_size"],
            mask_token_id=raw["mask_token_id"],
            markov_rank=raw.get("markov_rank", 256),
            target_layer_ids=tuple(int(i) for i in taps),
        )


class CtxCache:
    """Preallocated zero-copy K/V cache for DSpark cross-attention context."""

    __slots__ = ("_k", "_v", "_n")
    STEP = 4096
    BLOCK_ROOM = 32

    def __init__(self):
        self._k = None
        self._v = None
        self._n = 0

    def _reserve(self, need: int, k: mx.array, v: mx.array):
        if self._k is not None and need <= self._k.shape[2]:
            return
        size = -(-(need + self.BLOCK_ROOM) // self.STEP) * self.STEP
        B, H, _, Dk = k.shape
        nk = mx.zeros((B, H, size, Dk), dtype=k.dtype)
        nv = mx.zeros((B, H, size, v.shape[3]), dtype=v.dtype)
        if self._n:
            nk[..., : self._n, :] = self._k[..., : self._n, :]
            nv[..., : self._n, :] = self._v[..., : self._n, :]
        self._k, self._v = nk, nv

    def append(self, k: mx.array, v: mx.array):
        s = k.shape[2]
        self._reserve(self._n + s, k, v)
        self._k[..., self._n : self._n + s, :] = k
        self._v[..., self._n : self._n + s, :] = v
        self._n += s

    def with_block(self, k_blk: mx.array, v_blk: mx.array):
        q = k_blk.shape[2]
        self._reserve(self._n + q, k_blk, v_blk)
        self._k[..., self._n : self._n + q, :] = k_blk
        self._v[..., self._n : self._n + q, :] = v_blk
        end = self._n + q
        return self._k[..., :end, :], self._v[..., :end, :]

    @property
    def length(self) -> int:
        return self._n


def _concat_linears(mods: list[nn.Module]) -> nn.Module:
    first = mods[0]
    if isinstance(first, nn.QuantizedLinear):
        in_dims = first.weight.shape[1] * 32 // first.bits
        out_dims = sum(m.weight.shape[0] for m in mods)
        fused = nn.QuantizedLinear(
            in_dims, out_dims, bias=False,
            group_size=first.group_size, bits=first.bits, mode=first.mode,
        )
        fused.weight = mx.concatenate([m.weight for m in mods], axis=0)
        fused.scales = mx.concatenate([m.scales for m in mods], axis=0)
        fused.biases = mx.concatenate([m.biases for m in mods], axis=0)
        return fused
    out_dims = sum(m.weight.shape[0] for m in mods)
    fused = nn.Linear(first.weight.shape[1], out_dims, bias=False)
    fused.weight = mx.concatenate([m.weight for m in mods], axis=0)
    return fused


class DSparkAttention(nn.Module):
    def __init__(self, cfg: DSparkConfig):
        super().__init__()
        self.n_heads = cfg.num_attention_heads
        self.n_kv_heads = cfg.num_key_value_heads
        self.head_dim = cfg.head_dim
        self.scale = cfg.head_dim ** -0.5
        h = cfg.hidden_size
        self.q_proj = nn.Linear(h, self.n_heads * self.head_dim, bias=False)
        self.k_proj = nn.Linear(h, self.n_kv_heads * self.head_dim, bias=False)
        self.v_proj = nn.Linear(h, self.n_kv_heads * self.head_dim, bias=False)
        self.o_proj = nn.Linear(self.n_heads * self.head_dim, h, bias=False)
        self.q_norm = nn.RMSNorm(self.head_dim, eps=cfg.rms_norm_eps)
        self.k_norm = nn.RMSNorm(self.head_dim, eps=cfg.rms_norm_eps)
        self.rope = initialize_rope(self.head_dim, base=cfg.rope_theta, traditional=False)

    def project_kv(self, x: mx.array, offset: int):
        B, S, _ = x.shape
        if hasattr(self, "_fused_kv"):
            kp, vp = mx.split(self._fused_kv(x), [self.n_kv_heads * self.head_dim], axis=-1)
        else:
            kp, vp = self.k_proj(x), self.v_proj(x)
        k = self.k_norm(
            kp.reshape(B, S, self.n_kv_heads, self.head_dim)
        ).transpose(0, 2, 1, 3)
        v = vp.reshape(B, S, self.n_kv_heads, self.head_dim).transpose(0, 2, 1, 3)
        return self.rope(k, offset=offset), v

    def attend(self, x: mx.array, offset: int, cache: CtxCache) -> mx.array:
        B, S, _ = x.shape
        if hasattr(self, "_fused_qkv"):
            qp, kp, vp = mx.split(self._fused_qkv(x), self._fused_qkv_splits, axis=-1)
            q = self.q_norm(qp.reshape(B, S, self.n_heads, self.head_dim)).transpose(0, 2, 1, 3)
            k_blk = self.k_norm(kp.reshape(B, S, self.n_kv_heads, self.head_dim)).transpose(0, 2, 1, 3)
            v_blk = vp.reshape(B, S, self.n_kv_heads, self.head_dim).transpose(0, 2, 1, 3)
        else:
            q = self.q_norm(
                self.q_proj(x).reshape(B, S, self.n_heads, self.head_dim)
            ).transpose(0, 2, 1, 3)
            k_blk = self.k_norm(
                self.k_proj(x).reshape(B, S, self.n_kv_heads, self.head_dim)
            ).transpose(0, 2, 1, 3)
            v_blk = self.v_proj(x).reshape(B, S, self.n_kv_heads, self.head_dim).transpose(0, 2, 1, 3)
        q = self.rope(q, offset=offset)
        k_blk = self.rope(k_blk, offset=offset)
        k, v = cache.with_block(k_blk, v_blk)
        out = mx.fast.scaled_dot_product_attention(q, k, v, scale=self.scale)
        return self.o_proj(out.transpose(0, 2, 1, 3).reshape(B, S, -1))


class DSparkMLP(nn.Module):
    def __init__(self, cfg: DSparkConfig):
        super().__init__()
        self.gate_proj = nn.Linear(cfg.hidden_size, cfg.intermediate_size, bias=False)
        self.up_proj = nn.Linear(cfg.hidden_size, cfg.intermediate_size, bias=False)
        self.down_proj = nn.Linear(cfg.intermediate_size, cfg.hidden_size, bias=False)

    def __call__(self, x: mx.array) -> mx.array:
        if hasattr(self, "_fused_gu"):
            g, u = mx.split(self._fused_gu(x), 2, axis=-1)
            return self.down_proj(nn.silu(g) * u)
        return self.down_proj(nn.silu(self.gate_proj(x)) * self.up_proj(x))


class DSparkLayer(nn.Module):
    def __init__(self, cfg: DSparkConfig):
        super().__init__()
        self.input_layernorm = nn.RMSNorm(cfg.hidden_size, eps=cfg.rms_norm_eps)
        self.self_attn = DSparkAttention(cfg)
        self.post_attention_layernorm = nn.RMSNorm(cfg.hidden_size, eps=cfg.rms_norm_eps)
        self.mlp = DSparkMLP(cfg)

    def __call__(self, x: mx.array, offset: int, cache: CtxCache) -> mx.array:
        h = x + self.self_attn.attend(self.input_layernorm(x), offset, cache)
        return h + self.mlp(self.post_attention_layernorm(h))


class MarkovHead(nn.Module):
    def __init__(self, cfg: DSparkConfig):
        super().__init__()
        self.markov_w1 = nn.Embedding(cfg.vocab_size, cfg.markov_rank)
        self.markov_w2 = nn.Linear(cfg.markov_rank, cfg.vocab_size, bias=False)

    def step_bias(self, prev_target_ids: mx.array, w2=None) -> mx.array:
        proj = self.markov_w2 if w2 is None else w2
        return proj(self.markov_w1(prev_target_ids))


def _slice_linear_rows(linear: nn.Module, index: mx.array) -> nn.Module:
    if hasattr(linear, "scales"):
        inputs = linear.weight.shape[1] * 32 // linear.bits
        out = nn.QuantizedLinear(
            inputs,
            int(index.shape[0]),
            bias=False,
            group_size=linear.group_size,
            bits=linear.bits,
            mode=linear.mode,
        )
        out.weight = linear.weight[index]
        out.scales = linear.scales[index]
        out.biases = linear.biases[index]
    else:
        out = nn.Linear(linear.weight.shape[1], int(index.shape[0]), bias=False)
        out.weight = linear.weight[index]
    mx.eval(out.parameters())
    return out


class DSparkDrafter(nn.Module):
    def __init__(self, cfg: DSparkConfig, *, share_embed_head: bool = True, external_embed: bool = False):
        super().__init__()
        self.config = cfg
        self.block_size = cfg.block_size
        self.mask_token_id = cfg.mask_token_id
        self.share_embed_head = share_embed_head
        self.embed_tokens = None if external_embed else nn.Embedding(cfg.vocab_size, cfg.hidden_size)
        self.fc = nn.Linear(len(cfg.target_layer_ids) * cfg.hidden_size, cfg.hidden_size, bias=False)
        self.hidden_norm = nn.RMSNorm(cfg.hidden_size, eps=cfg.rms_norm_eps)
        self.layers = [DSparkLayer(cfg) for _ in range(cfg.num_hidden_layers)]
        self.norm = nn.RMSNorm(cfg.hidden_size, eps=cfg.rms_norm_eps)
        self.lm_head = None if (share_embed_head or external_embed) else nn.Linear(cfg.hidden_size, cfg.vocab_size, bias=False)
        self.markov_head = MarkovHead(cfg) if cfg.markov_rank > 0 else None
        self._bound_head = None
        self._stage_heads: dict[tuple[int, ...], tuple[nn.Module | None, nn.Module | None]] = {}

    @classmethod
    def load(
        cls,
        drafter_dir: Path,
        *,
        loop_depth: int = 2,
        bits: int = 4,
        target_embed: nn.Module | None = None,
    ) -> "DSparkDrafter":
        drafter_dir = Path(drafter_dir)
        cfg = DSparkConfig.from_dir(drafter_dir, loop_depth=loop_depth)
        weights = mx.load(str(drafter_dir / "model.safetensors"))
        for k in [k for k in weights if k.startswith("confidence_head.")]:
            weights.pop(k)

        # Share embed_tokens and lm_head when identical; when target_embed is provided and
        # matches ACE's tied vocabulary, reuse target's quantized Head directly (saves ~560 MB).
        share = (
            "embed_tokens.weight" in weights
            and "lm_head.weight" in weights
            and bool(mx.array_equal(weights["embed_tokens.weight"], weights["lm_head.weight"]))
        )
        external_embed = False
        if target_embed is not None and share:
            t_vocab = int(target_embed.weight.shape[0])
            if t_vocab == cfg.vocab_size:
                weights.pop("embed_tokens.weight")
                weights.pop("lm_head.weight")
                external_embed = True
        elif share:
            weights.pop("lm_head.weight")

        model = cls(cfg, share_embed_head=share, external_embed=external_embed)
        model.load_weights(list(weights.items()), strict=True)
        del weights
        if bits != 16:
            nn.quantize(model, group_size=64, bits=bits, mode="affine")

        # Fuse projections on the 5 drafter layers and drop the replaced copies.
        for layer in model.layers:
            attn = layer.self_attn
            q_out = attn.n_heads * attn.head_dim
            kv_out = attn.n_kv_heads * attn.head_dim
            attn._fused_qkv = _concat_linears([attn.q_proj, attn.k_proj, attn.v_proj])
            attn._fused_qkv_splits = [q_out, q_out + kv_out]
            attn._fused_kv = _concat_linears([attn.k_proj, attn.v_proj])
            del attn.q_proj, attn.k_proj, attn.v_proj
            layer.mlp._fused_gu = _concat_linears([layer.mlp.gate_proj, layer.mlp.up_proj])
            del layer.mlp.gate_proj, layer.mlp.up_proj

        if external_embed:
            model._bound_head = target_embed
        model.eval()
        mx.eval(model.parameters())
        for layer in model.layers:
            mx.eval(
                layer.self_attn._fused_qkv.parameters(),
                layer.self_attn._fused_kv.parameters(),
                layer.mlp._fused_gu.parameters(),
            )
        return model

    def make_ctx_cache(self) -> list[CtxCache]:
        return [CtxCache() for _ in self.layers]

    def project_context(self, target_hidden_cat: mx.array, ctx_offset: int) -> list[tuple[mx.array, mx.array]]:
        fused = self.hidden_norm(self.fc(target_hidden_cat))
        return [layer.self_attn.project_kv(fused, ctx_offset) for layer in self.layers]

    def update_context(self, target_hidden_cat: mx.array, ctx_offset: int, ctx_caches: list[CtxCache]):
        for (k, v), cache in zip(self.project_context(target_hidden_cat, ctx_offset), ctx_caches):
            cache.append(k, v)

    def commit_context(self, projected_kvs: list[tuple[mx.array, mx.array]], keep: int, ctx_caches: list[CtxCache]):
        for (k, v), cache in zip(projected_kvs, ctx_caches):
            cache.append(k[:, :, :keep, :], v[:, :, :keep, :])

    def backbone(self, block_ids: mx.array, block_offset: int, ctx_caches: list[CtxCache]) -> mx.array:
        h = self._bound_head(block_ids) if self._bound_head is not None else self.embed_tokens(block_ids)
        for layer, cache in zip(self.layers, ctx_caches):
            h = layer(h, block_offset, cache)
        return self.norm(h)

    def get_stage_heads(self, stage_ids: mx.array):
        key = (int(stage_ids.shape[0]), int(stage_ids[0].item()), int(stage_ids[-1].item()))
        cached = self._stage_heads.get(key)
        if cached is not None:
            return cached
        if self._bound_head is not None:
            # Reuse the target's already-sliced Head._rows dynamically at compute_logits time.
            head = None
        elif self.lm_head is not None:
            head = _slice_linear_rows(self.lm_head, stage_ids)
        else:
            tbl = self.embed_tokens
            if hasattr(tbl, "scales"):
                inputs = tbl.weight.shape[1] * 32 // tbl.bits
                head = nn.QuantizedLinear(
                    inputs,
                    int(stage_ids.shape[0]),
                    bias=False,
                    group_size=tbl.group_size,
                    bits=tbl.bits,
                    mode=tbl.mode,
                )
                head.weight = tbl.weight[stage_ids]
                head.scales = tbl.scales[stage_ids]
                head.biases = tbl.biases[stage_ids]
            else:
                head = nn.Linear(tbl.weight.shape[1], int(stage_ids.shape[0]), bias=False)
                head.weight = tbl.weight[stage_ids]
            mx.eval(head.parameters())
        mw2 = (
            _slice_linear_rows(self.markov_head.markov_w2, stage_ids)
            if self.markov_head is not None
            else None
        )
        self._stage_heads[key] = (head, mw2)
        return head, mw2

    def compute_logits(
        self,
        hidden: mx.array,
        stage_head: nn.Module | None = None,
        *,
        stage_sliced: bool = False,
    ) -> mx.array:
        if stage_head is not None:
            return stage_head(hidden)
        if self._bound_head is not None:
            if stage_sliced:
                _, parts, _ = self._bound_head._rows
                if len(parts) == 1:
                    return hidden @ parts[0].T
                return mx.quantized_matmul(
                    hidden,
                    parts[0],
                    scales=parts[1],
                    biases=parts[2],
                    transpose=True,
                    group_size=self._bound_head.table.group_size,
                    bits=self._bound_head.table.bits,
                    mode=self._bound_head.table.mode,
                )
            return self._bound_head.as_linear(hidden)
        if self.lm_head is not None:
            return self.lm_head(hidden)
        return self.embed_tokens.as_linear(hidden)


# ---------------------------------------------------------------------------
# In-graph windowed repetition penalty + lossless speculative sampling
# ---------------------------------------------------------------------------

def penalize_rows(
    logits: mx.array,
    history: list[int],
    draft: mx.array | None,
    penalty: float,
    window: int,
    first: int = 0,
) -> mx.array:
    """Count-based windowed repetition penalty on ``logits [rows, V]`` without host sync."""
    rows = logits.shape[0]
    drafted = first + rows - 1
    if not window or penalty == 1.0:
        return logits
    parts = []
    if history:
        parts.append(mx.array(history, dtype=mx.int32))
    if draft is not None and drafted > 0:
        parts.append(draft[:drafted].astype(mx.int32))
    if not parts:
        return logits
    tokens = parts[0] if len(parts) == 1 else mx.concatenate(parts)
    count = tokens.shape[0]
    pos = mx.arange(count)[None, :]
    end = (len(history) + first + mx.arange(rows))[:, None]
    visible = ((pos < end) & (pos >= end - window)).astype(mx.float32)
    same = (tokens[:, None] == tokens[None, :]).astype(mx.float32)
    occurrences = visible @ same
    multiplier = mx.power(mx.array(penalty, dtype=mx.float32), occurrences)
    index = mx.broadcast_to(tokens[None, :], (rows, count))
    logits_f32 = logits.astype(mx.float32)
    values = mx.take_along_axis(logits_f32, index, axis=-1)
    scaled = mx.where(values < 0, values * multiplier, values / multiplier)
    return mx.put_along_axis(logits_f32, index, scaled, axis=-1)


def _sample_probs(probs: mx.array, key: mx.array) -> mx.array:
    return mx.random.categorical(mx.log(mx.maximum(probs, 1e-30)), key=key)


def _spec_sample_accept(
    target_logits: mx.array,
    draft_idx: mx.array,
    q_probs: mx.array,
    temperature: float,
    top_k: int,
    top_p: float,
    key: mx.array,
) -> tuple[mx.array, mx.array]:
    """Lossless rejection sampling in-graph over stage or full vocabulary."""
    cap = int(draft_idx.shape[0])
    p = truncate_probs(
        mx.softmax(target_logits.astype(mx.float32) * (1.0 / temperature), axis=-1),
        top_p,
        top_k,
    )
    k_u, k_r = mx.random.split(key)
    u = mx.random.uniform(shape=(cap,), key=k_u)
    idx = mx.arange(cap)
    p_d = p[idx, draft_idx]
    q_d = q_probs[idx, draft_idx]
    accept_prob = mx.minimum(1.0, p_d / mx.maximum(q_d, 1e-12))
    passed = (u < accept_prob).astype(mx.int32)
    n_acc = mx.cumprod(passed).sum()

    pos = mx.minimum(n_acc, cap - 1)
    p_at = p[n_acc]
    q_at = q_probs[pos]
    residual = mx.maximum(p_at - q_at, 0.0)
    res_sum = residual.sum()
    residual = mx.where(res_sum > 1e-12, residual / mx.maximum(res_sum, 1e-12), p_at)
    dist = mx.where(n_acc < cap, residual, p_at)
    next_idx = _sample_probs(dist, k_r)
    return n_acc, next_idx


# ---------------------------------------------------------------------------
# Hybrid Looped Qwen3.5 Target Runner with Tap Capture + Deferred GDN Commit
# ---------------------------------------------------------------------------

class LoopedTargetRunner:
    """Runs the looped Qwen3.5 LM with hidden-state tapping and exact GDN rollback."""

    def __init__(self, model: nn.Module):
        self.model = model
        self.tower = model.language_model.model
        self._pending: list | None = None
        self._stash: tuple[list, list] | None = None
        self._spec_width: int = 0

    def _forward_body(
        self,
        ids: mx.array,
        cache: list,
        tap_set: set[int] | None,
        *,
        spec_verify: bool = False,
    ) -> tuple[mx.array, mx.array | None]:
        tower = self.tower
        h = tower.embed_tokens(ids)
        fa_mask = create_attention_mask(h, cache[tower.fa_idx])
        ssm_mask = create_ssm_mask(h, cache[tower.ssm_idx])

        captured = []
        rec_gdn = [] if spec_verify else None
        rec_conv = [] if spec_verify else None
        pend = self._pending if spec_verify else None
        lin_idx = 0

        for i, (layer, c) in enumerate(zip(tower.layers, cache)):
            if layer.is_linear and spec_verify:
                h = self._run_linear_verify(layer, h, c, ssm_mask, pend, lin_idx, rec_gdn, rec_conv)
                lin_idx += 1
            else:
                mask = ssm_mask if layer.is_linear else fa_mask
                h = layer(h, mask, c)
            if tap_set is not None and i in tap_set:
                captured.append(h)

        if spec_verify:
            self._pending = None
            self._stash = (rec_gdn, rec_conv)
            self._spec_width = int(ids.shape[1])

        fused = mx.concatenate(captured, axis=-1) if captured else None
        return tower.norm(h), fused

    def _run_linear_verify(self, layer, x, cache, mask, pend, lin_idx, rec_gdn, rec_conv):
        """Execute a GDN layer (possibly wrapped in Boundary) with deferred-commit verify."""
        actual = layer
        if hasattr(layer, "_loop"):
            loop = layer._loop
            if layer._first:
                loop.write = (x @ loop.projection.T) * loop.scale
                length, start = x.shape[1], loop.start
                state_init = loop.initial[start : start + length]
            else:
                state_init = x
            retained = state_init * loop.decay
            if loop.ortho_eps is not None:
                val, anc = retained.astype(mx.float32), loop.write.astype(mx.float32)
                coeff = (val * anc).sum(axis=-1, keepdims=True) / (
                    (anc * anc).sum(axis=-1, keepdims=True) + loop.ortho_eps
                )
                retained = (val - coeff * anc).astype(retained.dtype)
            x = retained + loop.write
            actual = layer.layer

        inputs = actual.input_layernorm(x)
        gdn = actual.linear_attn
        B, S, _ = inputs.shape

        qkv = gdn.in_proj_qkv(inputs)
        z = gdn.in_proj_z(inputs).reshape(B, S, gdn.num_v_heads, gdn.head_v_dim)
        b = gdn.in_proj_b(inputs)
        a = gdn.in_proj_a(inputs)

        conv_state = (
            cache[0]
            if cache[0] is not None
            else mx.zeros((B, gdn.conv_kernel_size - 1, gdn.conv_dim), dtype=inputs.dtype)
        )
        if mask is not None:
            qkv = mx.where(mask[..., None], qkv, 0)
        conv_input = mx.concatenate([conv_state, qkv], axis=1)
        rec_conv.append(conv_input)
        n_keep = gdn.conv_kernel_size - 1
        cache[0] = mx.contiguous(conv_input[:, -n_keep:, :])
        conv_out = nn.silu(gdn.conv1d(conv_input))

        q, k, v = [
            t.reshape(B, S, hh, dd)
            for t, hh, dd in zip(
                mx.split(conv_out, [gdn.key_dim, 2 * gdn.key_dim], -1),
                [gdn.num_k_heads, gdn.num_k_heads, gdn.num_v_heads],
                [gdn.head_k_dim, gdn.head_k_dim, gdn.head_v_dim],
            )
        ]
        inv_scale = k.shape[-1] ** -0.5
        rms_eps = 1e-6 * inv_scale**2
        q = (inv_scale**2) * mx.fast.rms_norm(q, None, rms_eps)
        k = inv_scale * mx.fast.rms_norm(k, None, rms_eps)

        state = cache[1]
        if state is None:
            state = mx.zeros((B, gdn.num_v_heads, gdn.head_v_dim, gdn.head_k_dim), dtype=mx.float32)

        layer_pend = pend[lin_idx] if pend is not None else None
        out, base_state = deferred_gdn_verify(
            q, k, v, a, b, gdn.A_log, gdn.dt_bias, state, pending=layer_pend
        )
        cache[1] = base_state
        rec_gdn.append((k, v, a, b, gdn.A_log, gdn.dt_bias))

        out = gdn.out_proj(gdn.norm(out, z).reshape(B, S, -1))
        h = x + out
        return h + actual.mlp(actual.post_attention_layernorm(h))

    def prefill(
        self,
        ids: mx.array,
        cache: list,
        tap: tuple[int, ...] | None,
        *,
        drafter: DSparkDrafter | None = None,
        ctx_caches: list[CtxCache] | None = None,
        ctx_offset: int = 0,
        chunk_size: int = 512,
    ) -> mx.array:
        self.flush_pending(cache)
        tap_set = set(tap) if tap is not None else None
        n = int(ids.shape[1])
        last_h = None
        pos = 0
        while pos < n:
            end = min(n, pos + chunk_size)
            hn, fused = self._forward_body(ids[:, pos:end], cache, tap_set, spec_verify=False)
            if drafter is not None and ctx_caches is not None and fused is not None:
                drafter.update_context(fused, ctx_offset + pos, ctx_caches)
            mx.eval([c.state for c in cache if hasattr(c, "state")])
            if ctx_caches is not None:
                mx.eval([c._k for c in ctx_caches if c._k is not None])
            last_h = hn[:, -1:, :]
            pos = end
        return last_h

    def verify(self, ids: mx.array, cache: list, tap: tuple[int, ...]) -> tuple[mx.array, mx.array]:
        if int(ids.shape[1]) == 1:
            self.flush_pending(cache)
            return self._forward_body(ids, cache, set(tap), spec_verify=False)
        return self._forward_body(ids, cache, set(tap), spec_verify=True)

    def rollback(self, cache: list, n_rejected: int):
        keep = self._spec_width - n_rejected
        rec_gdn, rec_conv = self._stash
        self._stash = None

        lin_idx = 0
        new_pending = []
        for layer, c in zip(self.tower.layers, cache):
            if not layer.is_linear:
                if n_rejected > 0 and hasattr(c, "trim"):
                    c.trim(n_rejected)
            else:
                conv_in = rec_conv[lin_idx]
                n_k = conv_in.shape[1] - self._spec_width
                c[0] = mx.contiguous(conv_in[:, keep : keep + n_k, :])
                k, v, a, b, A_log, dt_bias = rec_gdn[lin_idx]
                new_pending.append((k[:, :keep], v[:, :keep], a[:, :keep], b[:, :keep]))
                lin_idx += 1
        self._pending = new_pending

    def flush_pending(self, cache: list):
        if self._pending is None:
            return
        pend = self._pending
        self._pending = None
        lin_idx = 0
        for layer, c in zip(self.tower.layers, cache):
            if not layer.is_linear:
                continue
            actual = layer.layer if hasattr(layer, "_loop") else layer
            gdn = actual.linear_attn
            kp, vp, ap, bp = pend[lin_idx]
            if kp.shape[1] > 0:
                _, new_st = gated_delta_update(
                    kp, kp, vp, ap, bp, gdn.A_log, gdn.dt_bias, c[1], use_kernel=True
                )
                c[1] = new_st
            lin_idx += 1


# ---------------------------------------------------------------------------
# Stage-sliced Head Helper + Speculative Generation Driver
# ---------------------------------------------------------------------------

def _target_stage_logits(model: nn.Module, hidden: mx.array, stage_ids: mx.array | None) -> mx.array:
    """Compute target logits on stage vocabulary (32,770 rows) or full vocabulary (280,845)."""
    head = model.language_model.model.embed_tokens
    if stage_ids is None:
        return head.as_linear(hidden)
    _, parts, _ = head._rows
    if len(parts) == 1:
        return hidden @ parts[0].T
    return mx.quantized_matmul(
        hidden,
        parts[0],
        scales=parts[1],
        biases=parts[2],
        transpose=True,
        group_size=head.table.group_size,
        bits=head.table.bits,
        mode=head.table.mode,
    )


def speculative_sample_stage(
    model: nn.Module,
    drafter: DSparkDrafter | None,
    prompt_ids: list[int],
    *,
    stage: str,
    limit: int,
    seed: int,
    temperature: float,
    top_k: int,
    top_p: float,
    penalty: float,
    window: int,
    stops: set[int],
    stage_ids: list[int] | None = None,
    block_range: tuple[int, int] | None = None,
    draft_cap: int | None = None,
    prefix_state: dict[str, Any] | None = None,
):
    """Yield generated token IDs for one stage using DSpark + stage-sliced sampling + prefix cache."""
    if draft_cap is None:
        if stage == "music":
            draft_cap = int(os.environ.get("MX_ACE_DRAFT_MUSIC", "4"))
        else:
            draft_cap = int(os.environ.get("MX_ACE_DRAFT_TEXT", "7"))
    if drafter is None or draft_cap <= 0:
        draft_cap = 0

    key = mx.random.key(seed % 2**32)
    runner = LoopedTargetRunner(model)
    tap = drafter.config.target_layer_ids if drafter is not None else None

    stage_ids_arr = None
    to_index_map: dict[int, int] | None = None
    draft_stage_head = None
    draft_stage_mw2 = None
    if stage_ids is not None:
        sorted_ids = sorted(stage_ids)
        model.set_head(allow=sorted_ids)
        stage_ids_arr = mx.array(sorted_ids, dtype=mx.int32)
        to_index_map = {t: i for i, t in enumerate(sorted_ids)}
        if drafter is not None:
            draft_stage_head, draft_stage_mw2 = drafter.get_stage_heads(stage_ids_arr)
    elif block_range is not None:
        model.set_head(block=block_range)
    else:
        model.set_head()

    # Check prefix cache hit
    reuse_len = 0
    cache = None
    ctx_caches = None
    if (
        prefix_state is not None
        and prefix_state.get("tokens")
        and len(prompt_ids) >= len(prefix_state["tokens"])
        and prompt_ids[: len(prefix_state["tokens"])] == prefix_state["tokens"]
        and (drafter is None or prefix_state.get("ctx_caches") is not None)
    ):
        reuse_len = len(prefix_state["tokens"])
        cache = prefix_state["cache"]
        ctx_caches = prefix_state.get("ctx_caches")
        prefix_state.clear()
    else:
        if prefix_state is not None:
            prefix_state.clear()
        cache = model.make_cache()
        ctx_caches = drafter.make_ctx_cache() if drafter is not None else None

    suffix = prompt_ids[reuse_len:]
    if not suffix:
        cache = model.make_cache()
        ctx_caches = drafter.make_ctx_cache() if drafter is not None else None
        reuse_len = 0
        suffix = prompt_ids

    last_h = runner.prefill(
        mx.array([suffix], dtype=mx.int32),
        cache,
        tap,
        drafter=drafter,
        ctx_caches=ctx_caches,
        ctx_offset=reuse_len,
    )
    first_logits = _target_stage_logits(model, last_h, stage_ids_arr)[0, 0]
    key, k0 = mx.random.split(key)
    p0 = truncate_probs(
        mx.softmax(first_logits.astype(mx.float32) * (1.0 / temperature), axis=-1),
        top_p,
        top_k,
    )
    tok0_idx = int(_sample_probs(p0, k0).item())
    pending = sorted_ids[tok0_idx] if stage_ids_arr is not None else tok0_idx

    committed_all = list(prompt_ids)
    generated = 0
    history_space: list[int] = []

    def _push_history(tok: int):
        if window and penalty != 1.0:
            idx = to_index_map[tok] if to_index_map is not None else tok
            history_space.append(idx)
            if len(history_space) > window:
                del history_space[: len(history_space) - window]

    def _finalize_cache():
        runner.flush_pending(cache)
        if prefix_state is not None:
            prefix_state["tokens"] = committed_all
            prefix_state["cache"] = cache
            prefix_state["ctx_caches"] = ctx_caches

    if pending in stops:
        _finalize_cache()
        model.set_head()
        return
    generated += 1
    _push_history(pending)
    yield pending

    try:
        while generated < limit:
            remaining = limit - generated
            cap = min(draft_cap, remaining, drafter.block_size - 1) if draft_cap > 0 else 0

            if cap == 0:
                hn, fused = runner.verify(mx.array([[pending]], dtype=mx.int32), cache, tap or ())
                if drafter is not None and ctx_caches is not None and fused is not None:
                    drafter.update_context(fused, len(committed_all), ctx_caches)
                committed_all.append(pending)
                logits = _target_stage_logits(model, hn, stage_ids_arr)[0]
                if window and penalty != 1.0 and history_space:
                    logits = penalize_rows(logits, history_space, None, penalty, window)
                key, ks = mx.random.split(key)
                probs = truncate_probs(
                    mx.softmax(logits[0].astype(mx.float32) * (1.0 / temperature), axis=-1),
                    top_p,
                    top_k,
                )
                nxt_idx = int(_sample_probs(probs, ks).item())
                nxt = sorted_ids[nxt_idx] if stage_ids_arr is not None else nxt_idx
                if nxt in stops:
                    break
                generated += 1
                _push_history(nxt)
                pending = nxt
                yield nxt
                continue

            # 1. Draft `cap` tokens with DSpark + Markov head + window penalty (all in-graph)
            block_ids = mx.array(
                [[pending] + [drafter.mask_token_id] * (drafter.block_size - 1)],
                dtype=mx.int32,
            )
            block_h = drafter.backbone(block_ids, len(committed_all), ctx_caches)
            base_logits = drafter.compute_logits(
                block_h[:, :cap, :],
                stage_head=draft_stage_head,
                stage_sliced=stage_ids_arr is not None,
            )[0]
            if stage_ids_arr is None and block_range is not None:
                mask = model.language_model.model.embed_tokens._mask
                if mask is not None:
                    base_logits = base_logits + mask.astype(base_logits.dtype)

            prev_target = mx.array([pending], dtype=mx.int32)
            draft_idx_list = []
            draft_target_list = []
            q_list = []
            for pos_i in range(cap):
                lg = base_logits[pos_i]
                if drafter.markov_head is not None:
                    lg = lg + drafter.markov_head.step_bias(prev_target, w2=draft_stage_mw2)[0]
                if window and penalty != 1.0 and (history_space or draft_idx_list):
                    so_far = mx.concatenate(draft_idx_list) if draft_idx_list else None
                    lg = penalize_rows(lg[None], history_space, so_far, penalty, window, first=pos_i)[0]
                q_i = truncate_probs(
                    mx.softmax(lg.astype(mx.float32) * (1.0 / temperature), axis=-1),
                    top_p,
                    top_k,
                )
                key, kd = mx.random.split(key)
                choice = _sample_probs(q_i, kd).reshape(1)
                target_tok = stage_ids_arr[choice] if stage_ids_arr is not None else choice
                draft_idx_list.append(choice)
                draft_target_list.append(target_tok)
                q_list.append(q_i)
                prev_target = target_tok

            draft_idx_arr = mx.concatenate(draft_idx_list)
            draft_target_arr = mx.concatenate(draft_target_list)
            q_probs = mx.stack(q_list, axis=0)
            mx.async_eval(draft_idx_arr, draft_target_arr, q_probs)

            # 2. Verify [pending, d_0, ..., d_{cap-1}] in one target forward
            verify_ids = mx.concatenate(
                [mx.array([pending], dtype=mx.int32), draft_target_arr.astype(mx.int32)]
            )[None, :]
            v_hn, v_fused = runner.verify(verify_ids, cache, tap)
            v_logits = _target_stage_logits(model, v_hn, stage_ids_arr)[0]
            if window and penalty != 1.0:
                v_logits = penalize_rows(v_logits, history_space, draft_idx_arr, penalty, window)

            # 3. Project drafter context K/V in the same graph before sync (zero ctx bubble!)
            proj_ctx = drafter.project_context(v_fused, len(committed_all))

            # 4. In-graph lossless rejection test + single device sync
            key, ka = mx.random.split(key)
            n_acc_arr, next_idx_arr = _spec_sample_accept(
                v_logits, draft_idx_arr, q_probs, temperature, top_k, top_p, ka
            )
            mx.async_eval([t for kv in proj_ctx for t in kv])
            mx.eval(n_acc_arr, next_idx_arr, draft_target_arr)
            n_acc = int(n_acc_arr.item())
            next_idx = int(next_idx_arr.item())
            drafted_targets = [int(x) for x in draft_target_arr.tolist()]
            next_tok = sorted_ids[next_idx] if stage_ids_arr is not None else next_idx

            # 5. Commit accepted prefix into drafter ctx_caches & rollback target cache
            keep = 1 + n_acc
            drafter.commit_context(proj_ctx, keep, ctx_caches)
            committed_all.append(pending)
            committed_all.extend(drafted_targets[:n_acc])
            runner.rollback(cache, cap - n_acc)

            # 6. Yield accepted drafts + bonus/replacement token
            round_tokens = drafted_targets[:n_acc] + [next_tok]
            stopped = False
            for tok in round_tokens:
                if tok in stops:
                    stopped = True
                    break
                generated += 1
                _push_history(tok)
                pending = tok
                yield tok
                if generated >= limit:
                    stopped = True
                    break
            if stopped:
                break
    finally:
        _finalize_cache()
        model.set_head()
