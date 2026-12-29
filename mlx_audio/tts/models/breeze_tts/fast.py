"""Fast Apple Silicon MLX inference engine components for Breeze-TTS-2.

Core ideas (single-graph compiled Depth Decoder, split codebook heads,
ephemeral reference audio encoder, and two-tier voice prefix KV cache) are
adapted from royisme/breeze-tts-fast (MIT License).

mx_mlx_audio extensions:
- Custom Metal kernel fusing Depth Decoder RoPE + KV cache update + seq<=16 GQA
  attention into a single SIMD-group dispatch per layer.
- Fused QKV projections for both Depth Decoder and Backbone (dense & quantized).
- CompiledBackbone with bucketed static KV cache and true batch=2 CFG via
  left-padded KV + per-batch vector RoPE offsets.
- Device-side compiled first-codebook sampler with GPU seen-token mask for
  zero-stall 1-frame async lookahead decoding.
"""

from __future__ import annotations

import gc
import hashlib
import json
from collections import OrderedDict
from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Union

import mlx.core as mx
import mlx.nn as nn
import numpy as np
from mlx.utils import tree_map

from mlx_audio.lm.models.cache import KVCache
from mlx_audio.utils import load_audio


class QuantizableCodebooksHead(nn.Module):
    """Splits the [num_heads, hidden, vocab] tensor into per-codebook nn.Linear heads."""

    def __init__(self, num_heads: int, hidden_size: int, vocab_size: int):
        super().__init__()
        self.heads = [
            nn.Linear(hidden_size, vocab_size, bias=False) for _ in range(num_heads)
        ]

    @classmethod
    def from_raw_head(cls, raw_head) -> "QuantizableCodebooksHead":
        w = raw_head.weight  # [num_heads, hidden, vocab]
        num_heads, hidden_size, vocab_size = w.shape
        obj = cls(num_heads, hidden_size, vocab_size)
        for i in range(num_heads):
            obj.heads[i].weight = mx.transpose(w[i], (1, 0))
        mx.eval([h.weight for h in obj.heads])
        return obj

    def project(self, head_idx: int, x: mx.array) -> mx.array:
        return self.heads[head_idx](x)


class _FusedProjection:
    """Concatenates compatible nn.Linear or nn.QuantizedLinear modules along axis=0."""

    def __init__(self, modules: list[nn.Module]):
        m0 = modules[0]
        self.is_quantized = isinstance(m0, nn.QuantizedLinear)
        if self.is_quantized:
            assert all(
                isinstance(m, nn.QuantizedLinear)
                and m.group_size == m0.group_size
                and m.bits == m0.bits
                and m.mode == m0.mode
                for m in modules
            ), "Cannot fuse QuantizedLinear modules with mismatched quantization configs"
            self.weight = mx.concatenate([m.weight for m in modules], axis=0)
            self.scales = mx.concatenate([m.scales for m in modules], axis=0)
            has_biases = "biases" in m0
            self.biases = (
                mx.concatenate([m.biases for m in modules], axis=0)
                if has_biases
                else None
            )
            self.group_size = m0.group_size
            self.bits = m0.bits
            self.mode = m0.mode
            arrs = [self.weight, self.scales]
            if self.biases is not None:
                arrs.append(self.biases)
            mx.eval(arrs)
        else:
            self.weight = mx.concatenate([m.weight for m in modules], axis=0)
            self.scales = None
            self.biases = None
            self.group_size = None
            self.bits = None
            self.mode = None
            mx.eval(self.weight)

    def __call__(self, x: mx.array) -> mx.array:
        if self.is_quantized:
            return mx.quantized_matmul(
                x,
                self.weight,
                self.scales,
                self.biases,
                transpose=True,
                group_size=self.group_size,
                bits=self.bits,
                mode=self.mode,
            )
        return x @ self.weight.T


def _try_fuse_qkv(attn) -> Optional[_FusedProjection]:
    mods = [attn.q_proj, attn.k_proj, attn.v_proj]
    if all(isinstance(m, nn.QuantizedLinear) for m in mods):
        m0 = mods[0]
        if all(
            m.group_size == m0.group_size
            and m.bits == m0.bits
            and m.mode == m0.mode
            and ("biases" in m) == ("biases" in m0)
            and "bias" not in m
            for m in mods
        ):
            return _FusedProjection(mods)
    elif all(type(m) is nn.Linear and "bias" not in m for m in mods):
        return _FusedProjection(mods)
    return None


def clone_kv_cache(src: list[KVCache]) -> list[KVCache]:
    """Snapshot-clone a populated KVCache list so each request mutates its own copy."""
    cloned: list[KVCache] = []
    for layer_cache in src:
        c = KVCache()
        if layer_cache.keys is not None and layer_cache.values is not None:
            c.keys = mx.array(layer_cache.keys[:, :, : layer_cache.offset, :])
            c.values = mx.array(layer_cache.values[:, :, : layer_cache.offset, :])
            c.offset = layer_cache.offset
        cloned.append(c)
    return cloned


def load_vocoder_decoder_only(codec_path: Path, *, bf16: bool = True):
    """Load only the Qwen3TTSSpeechTokenizer decoder in BF16 with polyphase upsampling."""
    from mlx_audio.tts.models.qwen3_tts.config import (
        Qwen3TTSTokenizerConfig,
        Qwen3TTSTokenizerDecoderConfig,
        filter_dict_for_dataclass,
    )
    from mlx_audio.tts.models.qwen3_tts.speech_tokenizer import (
        Qwen3TTSSpeechTokenizer,
    )

    config_data = json.loads((codec_path / "config.json").read_text(encoding="utf-8"))
    dec_cfg = Qwen3TTSTokenizerDecoderConfig(
        **filter_dict_for_dataclass(
            Qwen3TTSTokenizerDecoderConfig, config_data["decoder_config"]
        )
    )
    st_cfg = Qwen3TTSTokenizerConfig(decoder_config=dec_cfg, encoder_config=None)
    for key, value in config_data.items():
        if key not in {"decoder_config", "encoder_config"} and hasattr(st_cfg, key):
            setattr(st_cfg, key, value)

    codec = Qwen3TTSSpeechTokenizer(st_cfg)
    raw = {}
    for wf in sorted(codec_path.glob("*.safetensors")):
        raw.update(mx.load(str(wf)))
    sanitized = Qwen3TTSSpeechTokenizer.sanitize(raw)
    dec_only = {k: v for k, v in sanitized.items() if k.startswith("decoder.")}
    if bf16:
        dec_only = {
            k: (
                v.astype(mx.bfloat16)
                if isinstance(v, mx.array) and v.dtype == mx.float32
                else v
            )
            for k, v in dec_only.items()
        }
        if codec.decoder is not None:
            params = tree_map(
                lambda x: (
                    x.astype(mx.bfloat16)
                    if isinstance(x, mx.array) and x.dtype == mx.float32
                    else x
                ),
                codec.decoder.parameters(),
            )
            codec.decoder.update(params)

    codec.load_weights(list(dec_only.items()), strict=True)
    if codec.decoder is not None:
        codec.decoder.enable_polyphase()
    mx.eval(codec.parameters())
    codec.eval()
    return codec


def encode_ref_audio_ephemeral(
    codec_path: Path, ref_audio: Union[str, Path, mx.array], target_sr: int
) -> mx.array:
    """Temporarily load the audio encoder to extract ref_codes, then immediately free it."""
    from mlx_audio.tts.models.qwen3_tts.config import (
        Qwen3TTSTokenizerConfig,
        Qwen3TTSTokenizerDecoderConfig,
        Qwen3TTSTokenizerEncoderConfig,
        filter_dict_for_dataclass,
    )
    from mlx_audio.tts.models.qwen3_tts.speech_tokenizer import (
        Qwen3TTSSpeechTokenizer,
    )

    config_data = json.loads((codec_path / "config.json").read_text(encoding="utf-8"))
    enc_cfg = Qwen3TTSTokenizerEncoderConfig(
        **filter_dict_for_dataclass(
            Qwen3TTSTokenizerEncoderConfig, config_data["encoder_config"]
        )
    )
    dec_cfg = Qwen3TTSTokenizerDecoderConfig(
        **filter_dict_for_dataclass(
            Qwen3TTSTokenizerDecoderConfig, config_data["decoder_config"]
        )
    )
    st_cfg = Qwen3TTSTokenizerConfig(decoder_config=dec_cfg, encoder_config=enc_cfg)
    for key, value in config_data.items():
        if key not in {"decoder_config", "encoder_config"} and hasattr(st_cfg, key):
            setattr(st_cfg, key, value)

    codec = Qwen3TTSSpeechTokenizer(st_cfg)
    codec.decoder = None

    raw = {}
    for wf in sorted(codec_path.glob("*.safetensors")):
        raw.update(mx.load(str(wf)))
    sanitized = Qwen3TTSSpeechTokenizer.sanitize(raw)
    enc_only = {k: v for k, v in sanitized.items() if k.startswith("encoder_model.")}
    codec.load_weights(list(enc_only.items()), strict=False)
    quantizer = codec.encoder_model.quantizer
    for layer in quantizer.rvq_first.vq.layers + quantizer.rvq_rest.vq.layers:
        layer.codebook.update_in_place()
    mx.eval(codec.encoder_model.parameters())
    codec.eval()

    if isinstance(ref_audio, (str, Path)):
        audio = load_audio(str(ref_audio), sample_rate=target_sr)
    else:
        audio = ref_audio
    audio = mx.array(audio)
    if audio.ndim == 1:
        audio = audio[None, None, :]
    elif audio.ndim == 2:
        audio = audio[:, None, :]
    elif audio.ndim != 3:
        raise ValueError(
            "ref_audio must be a path, [samples], [batch, samples], or [batch, channels, samples]."
        )
    if audio.shape[0] != 1:
        raise ValueError(
            "Breeze supports exactly one reference audio item per generation; "
            f"received batch size {audio.shape[0]}."
        )

    codes = mx.transpose(codec.encode(audio), (0, 2, 1))
    mx.eval(codes)

    del raw, sanitized, enc_only, codec, audio
    gc.collect()
    mx.clear_cache()
    return codes


@dataclass
class VoiceCacheEntry:
    ref_codes: mx.array
    ref_text: str
    speaker: str
    prefix_kv: list[KVCache]


class VoicePrefixCache:
    """Two-tier cache for Breeze voice cloning (disk ref_codes + in-memory prefix KV)."""

    def __init__(
        self,
        cache_dir: Optional[Path] = None,
        max_entries: int = 8,
    ) -> None:
        self.cache_dir = (
            Path(cache_dir).expanduser()
            if cache_dir is not None
            else Path.home() / ".cache" / "mx_mlx_audio" / "breeze_voices"
        )
        self.max_entries = max_entries
        self._entries: OrderedDict[str, VoiceCacheEntry] = OrderedDict()

    def clear(self) -> None:
        self._entries.clear()

    def get_or_build(
        self,
        model,
        *,
        ref_audio: Union[str, Path],
        ref_text: str,
        speaker: str,
    ) -> VoiceCacheEntry:
        p = Path(ref_audio).expanduser().resolve()
        st = p.stat()
        key = hashlib.sha256(
            f"{p}:{st.st_mtime_ns}:{st.st_size}:{speaker}:{ref_text}".encode("utf-8")
        ).hexdigest()[:16]

        entry = self._entries.get(key)
        if entry is not None:
            self._entries.move_to_end(key)
            return entry

        self.cache_dir.mkdir(parents=True, exist_ok=True)
        cache_npz = self.cache_dir / f"{key}.npz"
        if cache_npz.exists():
            ref_codes = mx.array(np.load(cache_npz)["ref_codes"], dtype=mx.int32)
        else:
            ref_codes = model._encode_reference(p)
            mx.eval(ref_codes)
            np.savez(cache_npz, ref_codes=np.asarray(ref_codes, dtype=np.int32))

        ref_ids = model._text_ids(f"{speaker}{ref_text}")
        ref_text_emb = model.text_encoder_proj(model.text_encoder(ref_ids[None, :]))
        ref_audio_emb = model.backbone_model.embed_tokens(ref_codes)
        eos_codes = mx.full(
            (1, 1, model.num_codebooks),
            model.config.codebook_eos_token_id,
            dtype=mx.int32,
        )
        eos_emb = model.backbone_model.embed_tokens(eos_codes)
        prefix_emb = mx.concatenate([ref_text_emb, ref_audio_emb, eos_emb], axis=1)

        prefix_kv = model.backbone_model.make_cache()
        _ = model.backbone_model(input_embeddings=prefix_emb, cache=prefix_kv)
        mx.eval([c.keys for c in prefix_kv], [c.values for c in prefix_kv])

        entry = VoiceCacheEntry(
            ref_codes=ref_codes,
            ref_text=ref_text,
            speaker=speaker,
            prefix_kv=prefix_kv,
        )
        self._entries[key] = entry
        while len(self._entries) > self.max_entries:
            self._entries.popitem(last=False)
        return entry


# Fused Metal kernel for Breeze Depth Decoder decode steps (pos = 2..15):
# Geometry: head_dim=128, n_heads=8, n_kv_heads=2 (GQA 4:1), max_seq=16, bfloat16.
# 1 SIMD group (32 threads) per (batch, q_head) executes RoPE(Q,K) + KV update +
# exact online-softmax GQA attention in a single dispatch.
_DEPTH_ROPE_KV_GQA_SRC = """
    uint lane = thread_position_in_threadgroup.x; // 0..31
    uint bid_h = threadgroup_position_in_grid.x;  // 0..(B*8-1)
    uint b = bid_h >> 3;
    uint h = bid_h & 7;
    uint kv_h = h >> 2;
    uint is_writer = ((h & 3) == 0) ? 1 : 0;

    int pos = pos_buf[0];

    uint i0 = lane;
    uint i1 = lane + 32;
    uint j0 = lane + 64;
    uint j1 = lane + 96;

    uint cs_off = (uint)pos * 64;
    float c0 = cos_tab[cs_off + i0];
    float s0 = sin_tab[cs_off + i0];
    float c1 = cos_tab[cs_off + i1];
    float s1 = sin_tab[cs_off + i1];

    uint qkv_base = b * 1536;
    uint q_off = qkv_base + h * 128;
    float q_x0 = (float)qkv[q_off + i0];
    float q_y0 = (float)qkv[q_off + j0];
    float q_x1 = (float)qkv[q_off + i1];
    float q_y1 = (float)qkv[q_off + j1];

    float q0 = q_x0 * c0 - q_y0 * s0;
    float q2 = q_x0 * s0 + q_y0 * c0;
    float q1 = q_x1 * c1 - q_y1 * s1;
    float q3 = q_x1 * s1 + q_y1 * c1;

    uint k_off = qkv_base + 1024 + kv_h * 128;
    uint v_off = qkv_base + 1280 + kv_h * 128;
    float k_x0 = (float)qkv[k_off + i0];
    float k_y0 = (float)qkv[k_off + j0];
    float k_x1 = (float)qkv[k_off + i1];
    float k_y1 = (float)qkv[k_off + j1];

    float kn0 = k_x0 * c0 - k_y0 * s0;
    float kn2 = k_x0 * s0 + k_y0 * c0;
    float kn1 = k_x1 * c1 - k_y1 * s1;
    float kn3 = k_x1 * s1 + k_y1 * c1;

    float vn0 = (float)qkv[v_off + i0];
    float vn1 = (float)qkv[v_off + i1];
    float vn2 = (float)qkv[v_off + j0];
    float vn3 = (float)qkv[v_off + j1];

    uint kv_base = (b * 2 + kv_h) * 16 * 128;

    float m_max = -1e30f;
    float l_sum = 0.0f;
    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
    const float scale = 0.08838834764831845f; // 1 / sqrt(128)

    for (int t = 0; t <= pos; ++t) {
        float kt0, kt1, kt2, kt3;
        float vt0, vt1, vt2, vt3;
        uint t_off = kv_base + (uint)t * 128;
        if (t < pos) {
            kt0 = (float)k_in[t_off + i0];
            kt1 = (float)k_in[t_off + i1];
            kt2 = (float)k_in[t_off + j0];
            kt3 = (float)k_in[t_off + j1];
            vt0 = (float)v_in[t_off + i0];
            vt1 = (float)v_in[t_off + i1];
            vt2 = (float)v_in[t_off + j0];
            vt3 = (float)v_in[t_off + j1];
            if (is_writer) {
                k_out[t_off + i0] = (bfloat16_t)kt0;
                k_out[t_off + i1] = (bfloat16_t)kt1;
                k_out[t_off + j0] = (bfloat16_t)kt2;
                k_out[t_off + j1] = (bfloat16_t)kt3;
                v_out[t_off + i0] = (bfloat16_t)vt0;
                v_out[t_off + i1] = (bfloat16_t)vt1;
                v_out[t_off + j0] = (bfloat16_t)vt2;
                v_out[t_off + j1] = (bfloat16_t)vt3;
            }
        } else {
            kt0 = kn0; kt1 = kn1; kt2 = kn2; kt3 = kn3;
            vt0 = vn0; vt1 = vn1; vt2 = vn2; vt3 = vn3;
            if (is_writer) {
                k_out[t_off + i0] = (bfloat16_t)kn0;
                k_out[t_off + i1] = (bfloat16_t)kn1;
                k_out[t_off + j0] = (bfloat16_t)kn2;
                k_out[t_off + j1] = (bfloat16_t)kn3;
                v_out[t_off + i0] = (bfloat16_t)vn0;
                v_out[t_off + i1] = (bfloat16_t)vn1;
                v_out[t_off + j0] = (bfloat16_t)vn2;
                v_out[t_off + j1] = (bfloat16_t)vn3;
            }
        }
        float partial = q0 * kt0 + q1 * kt1 + q2 * kt2 + q3 * kt3;
        float score = simd_sum(partial) * scale;
        float m_new = max(m_max, score);
        float alpha = exp(m_max - m_new);
        float p = exp(score - m_new);
        l_sum = l_sum * alpha + p;
        acc0 = acc0 * alpha + p * vt0;
        acc1 = acc1 * alpha + p * vt1;
        acc2 = acc2 * alpha + p * vt2;
        acc3 = acc3 * alpha + p * vt3;
        m_max = m_new;
    }

    float inv_l = 1.0f / l_sum;
    uint out_off = b * 1024 + h * 128;
    out[out_off + i0] = (bfloat16_t)(acc0 * inv_l);
    out[out_off + i1] = (bfloat16_t)(acc1 * inv_l);
    out[out_off + j0] = (bfloat16_t)(acc2 * inv_l);
    out[out_off + j1] = (bfloat16_t)(acc3 * inv_l);
"""

_DEPTH_ROPE_KV_GQA_KERNEL = None


def _get_depth_metal_kernel():
    global _DEPTH_ROPE_KV_GQA_KERNEL
    if _DEPTH_ROPE_KV_GQA_KERNEL is None:
        _DEPTH_ROPE_KV_GQA_KERNEL = mx.fast.metal_kernel(
            name="breeze_depth_rope_kv_gqa",
            input_names=["qkv", "k_in", "v_in", "cos_tab", "sin_tab", "pos_buf"],
            output_names=["out", "k_out", "v_out"],
            source=_DEPTH_ROPE_KV_GQA_SRC,
        )
    return _DEPTH_ROPE_KV_GQA_KERNEL


class CompiledDepthDecoder:
    """Single-graph mx.compile 15-step Depth Decoder with fused QKV & Metal RoPE+GQA."""

    def __init__(self, depth_decoder, codec_vocab_size: int):
        self.dd = depth_decoder
        self.dm = depth_decoder.model
        self.num_layers = len(self.dm.layers)
        self.num_heads = self.dm.layers[0].self_attn.n_heads
        self.num_kv_heads = self.dm.layers[0].self_attn.n_kv_heads
        self.head_dim = self.dm.layers[0].self_attn.head_dim
        self.q_dim = self.num_heads * self.head_dim
        self.kv_dim = self.num_kv_heads * self.head_dim
        self.num_steps = self.dm.num_codebooks - 1
        self.max_seq = self.num_steps + 1
        self.vocab_size = self.dm.vocab_size
        self.codec_vocab_size = min(codec_vocab_size, self.vocab_size)

        reserved = mx.arange(self.vocab_size) >= self.codec_vocab_size
        self.reserved_mask = mx.where(
            reserved,
            mx.array(-1e9, dtype=mx.float32),
            mx.array(0.0, dtype=mx.float32),
        )
        self.causal_mask_2 = mx.array([[0.0, -1e9], [0.0, 0.0]], dtype=mx.bfloat16)

        self._qkv_fused: list[Optional[_FusedProjection]] = []
        self._metal_eligible = (
            self.head_dim == 128
            and self.num_heads == 8
            and self.num_kv_heads == 2
            and self.max_seq <= 16
        )
        self._cos_tab: Optional[mx.array] = None
        self._sin_tab: Optional[mx.array] = None
        self._pos_arrs = [mx.array([s], dtype=mx.int32) for s in range(self.max_seq)]
        mx.eval(self._pos_arrs)

        self._compiled_b1: dict[tuple[int, bool, bool], object] = {}
        self._compiled_b2: dict[tuple[int, bool, bool], object] = {}
        self.rebuild()

    def rebuild(self) -> None:
        """Rebuild fused QKV projections, RoPE lookup table, and clear compiled cache."""
        self._qkv_fused = [_try_fuse_qkv(l.self_attn) for l in self.dm.layers]
        self._all_qkv_fused = all(f is not None for f in self._qkv_fused)
        if self._metal_eligible and self._all_qkv_fused:
            half_d = self.head_dim // 2
            ones_first = mx.concatenate(
                [
                    mx.ones((1, 1, 16, half_d), dtype=mx.float32),
                    mx.zeros((1, 1, 16, half_d), dtype=mx.float32),
                ],
                axis=-1,
            )
            rot = self.dm.layers[0].self_attn.rope(ones_first, offset=0)
            self._cos_tab = rot[0, 0, :, :half_d]
            self._sin_tab = rot[0, 0, :, half_d:]
            mx.eval(self._cos_tab, self._sin_tab)
        else:
            self._cos_tab = None
            self._sin_tab = None
        self.invalidate()

    def invalidate(self) -> None:
        self._compiled_b1.clear()
        self._compiled_b2.clear()

    def _project_head(self, step: int, hidden: mx.array) -> mx.array:
        head = self.dd.codebooks_head
        if isinstance(head, QuantizableCodebooksHead):
            return head.project(step, hidden)
        return hidden @ head.weight[step]

    def _qkv_split(self, layer_idx: int, layer, h: mx.array, batch: int, seq_len: int):
        fused = self._qkv_fused[layer_idx]
        if fused is not None:
            qkv = fused(h)
            q = qkv[..., : self.q_dim]
            k = qkv[..., self.q_dim : self.q_dim + self.kv_dim]
            v = qkv[..., self.q_dim + self.kv_dim :]
        else:
            attn = layer.self_attn
            q = attn.q_proj(h)
            k = attn.k_proj(h)
            v = attn.v_proj(h)
        q = q.reshape(batch, seq_len, self.num_heads, self.head_dim).transpose(
            0, 2, 1, 3
        )
        k = k.reshape(batch, seq_len, self.num_kv_heads, self.head_dim).transpose(
            0, 2, 1, 3
        )
        v = v.reshape(batch, seq_len, self.num_kv_heads, self.head_dim).transpose(
            0, 2, 1, 3
        )
        return q, k, v

    def _sample_1d(
        self,
        logits_1d: mx.array,
        gumbel_1d: mx.array,
        inv_temp: mx.array,
        top_k: int,
        use_top_p: bool,
        top_p: mx.array,
    ) -> mx.array:
        scaled = (logits_1d.astype(mx.float32) + self.reserved_mask) * inv_temp
        if 0 < top_k < self.vocab_size:
            kth = mx.partition(scaled, kth=self.vocab_size - top_k)[
                self.vocab_size - top_k
            ]
            scaled = mx.where(scaled < kth, mx.array(-1e9, dtype=mx.float32), scaled)
        if use_top_p:
            probs = mx.softmax(scaled, axis=-1)
            sorted_idx = mx.argsort(probs)
            sorted_probs = mx.take(probs, sorted_idx, axis=-1)
            cum_probs = mx.cumsum(sorted_probs, axis=-1)
            mask_sorted = cum_probs <= (1.0 - top_p)
            inv_order = mx.argsort(sorted_idx)
            drop_mask = mx.take(mask_sorted, inv_order, axis=-1)
            max_idx = mx.argmax(scaled)
            is_max = mx.arange(self.vocab_size) == max_idx
            scaled = mx.where(
                drop_mask & (~is_max), mx.array(-1e9, dtype=mx.float32), scaled
            )
        return mx.argmax(scaled + gumbel_1d).astype(mx.int32)

    def _build_compiled(self, batch: int, top_k: int, use_top_p: bool, use_metal: bool):
        kernel = _get_depth_metal_kernel() if use_metal else None
        cos_tab = self._cos_tab
        sin_tab = self._sin_tab
        pos_arrs = self._pos_arrs

        def run(
            hidden_in: mx.array,
            first_token: mx.array,
            gumbel_noise: mx.array,
            inv_temp: mx.array,
            cfg_scale: mx.array,
            top_p_arr: mx.array,
        ) -> mx.array:
            dtype = hidden_in.dtype
            bh = hidden_in
            if self.dm.backbone_hidden_state_projector is not None:
                bh = self.dm.backbone_hidden_state_projector(bh)
            safe_first = mx.minimum(
                first_token.reshape(()).astype(mx.int32),
                mx.array(self.vocab_size - 1, dtype=mx.int32),
            )
            tok0_ids = (
                safe_first.reshape(1, 1)
                if batch == 1
                else mx.broadcast_to(safe_first.reshape(1, 1), (2, 1))
            )
            tok0_emb = self.dm.embed_tokens(tok0_ids)
            x = self.dm.inputs_embeds_projector(
                mx.concatenate([bh[:, None, :], tok0_emb], axis=1)
            )
            mask2 = self.causal_mask_2.astype(dtype)

            # Step 0 (seq_len=2: backbone hidden + codebook 0)
            if use_metal:
                k_bufs = [
                    mx.zeros((batch, 2, 16, 128), dtype=dtype)
                    for _ in range(self.num_layers)
                ]
                v_bufs = [
                    mx.zeros((batch, 2, 16, 128), dtype=dtype)
                    for _ in range(self.num_layers)
                ]
                zero_idx = mx.array([0, 0, 0, 0], dtype=mx.int32)
            else:
                ks: list[mx.array] = []
                vs: list[mx.array] = []

            for i, layer in enumerate(self.dm.layers):
                h = layer.input_layernorm(x)
                attn = layer.self_attn
                q, k, v = self._qkv_split(i, layer, h, batch, 2)
                q = attn.rope(q, offset=0)
                k = attn.rope(k, offset=0)
                if use_metal:
                    k_bufs[i] = mx.slice_update(
                        k_bufs[i], k, zero_idx, axes=(0, 1, 2, 3)
                    )
                    v_bufs[i] = mx.slice_update(
                        v_bufs[i], v, zero_idx, axes=(0, 1, 2, 3)
                    )
                else:
                    ks.append(k)
                    vs.append(v)
                out = mx.fast.scaled_dot_product_attention(
                    q, k, v, scale=attn.scale, mask=mask2
                )
                x = x + attn.o_proj(
                    out.transpose(0, 2, 1, 3).reshape(batch, 2, -1)
                )
                x = x + layer.mlp(layer.post_attention_layernorm(x))

            h_out = self.dm.norm(x)[:, -1, :]
            if batch == 1:
                logits = self._project_head(0, h_out)[0]
            else:
                l2 = self._project_head(0, h_out)
                logits = l2[1] + cfg_scale * (l2[0] - l2[1])
            prev = self._sample_1d(
                logits, gumbel_noise[0], inv_temp, top_k, use_top_p, top_p_arr
            )
            codes = [safe_first, prev]

            # Steps 1..14 (seq_len=1)
            for step in range(1, self.num_steps):
                ids = prev.reshape(1, 1) + step * self.vocab_size
                if batch == 2:
                    ids = mx.broadcast_to(ids, (2, 1))
                x = self.dm.inputs_embeds_projector(self.dm.embed_tokens(ids))
                pos = step + 1
                if use_metal:
                    p_arr = pos_arrs[pos]
                    for i, layer in enumerate(self.dm.layers):
                        h = layer.input_layernorm(x)
                        attn = layer.self_attn
                        qkv = self._qkv_fused[i](h)
                        out, k_bufs[i], v_bufs[i] = kernel(
                            inputs=[qkv, k_bufs[i], v_bufs[i], cos_tab, sin_tab, p_arr],
                            grid=(batch * 8 * 32, 1, 1),
                            threadgroup=(32, 1, 1),
                            output_shapes=[
                                (batch, 1, 1024),
                                (batch, 2, 16, 128),
                                (batch, 2, 16, 128),
                            ],
                            output_dtypes=[dtype, dtype, dtype],
                        )
                        x = x + attn.o_proj(out)
                        x = x + layer.mlp(layer.post_attention_layernorm(x))
                else:
                    for i, layer in enumerate(self.dm.layers):
                        h = layer.input_layernorm(x)
                        attn = layer.self_attn
                        q, k, v = self._qkv_split(i, layer, h, batch, 1)
                        q = attn.rope(q, offset=pos)
                        k = attn.rope(k, offset=pos)
                        ks[i] = mx.concatenate([ks[i], k], axis=2)
                        vs[i] = mx.concatenate([vs[i], v], axis=2)
                        out = mx.fast.scaled_dot_product_attention(
                            q, ks[i], vs[i], scale=attn.scale, mask=None
                        )
                        x = x + attn.o_proj(
                            out.transpose(0, 2, 1, 3).reshape(batch, 1, -1)
                        )
                        x = x + layer.mlp(layer.post_attention_layernorm(x))

                h_out = self.dm.norm(x)[:, -1, :]
                if batch == 1:
                    logits = self._project_head(step, h_out)[0]
                else:
                    l2 = self._project_head(step, h_out)
                    logits = l2[1] + cfg_scale * (l2[0] - l2[1])
                prev = self._sample_1d(
                    logits, gumbel_noise[step], inv_temp, top_k, use_top_p, top_p_arr
                )
                codes.append(prev)

            return mx.stack(codes, axis=0)

        return mx.compile(run)

    def __call__(
        self,
        hidden_in: mx.array,
        first_token: mx.array,
        *,
        temperature: float,
        top_k: int = 50,
        top_p: float = 1.0,
        cfg_scale: float = 1.0,
    ) -> mx.array:
        batch = hidden_in.shape[0]
        if temperature <= 1e-5:
            gumbel = mx.zeros((self.num_steps, self.vocab_size), dtype=mx.float32)
            inv_temp = mx.array(1.0, dtype=mx.float32)
            use_top_p = False
        else:
            u = mx.random.uniform(
                low=1e-6, high=1.0 - 1e-6, shape=(self.num_steps, self.vocab_size)
            )
            gumbel = -mx.log(-mx.log(u))
            inv_temp = mx.array(1.0 / temperature, dtype=mx.float32)
            use_top_p = 0.0 < top_p < 1.0

        eff_top_k = min(top_k, self.vocab_size) if top_k else 0
        if eff_top_k == self.vocab_size:
            eff_top_k = 0
        use_metal = (
            self._cos_tab is not None
            and hidden_in.dtype == mx.bfloat16
            and batch in (1, 2)
        )
        key = (eff_top_k, use_top_p, use_metal)
        cache_dict = self._compiled_b1 if batch == 1 else self._compiled_b2
        fn = cache_dict.get(key)
        if fn is None:
            fn = self._build_compiled(batch, eff_top_k, use_top_p, use_metal)
            cache_dict[key] = fn
        return fn(
            hidden_in,
            first_token,
            gumbel,
            inv_temp,
            mx.array(cfg_scale, dtype=mx.float32),
            mx.array(top_p, dtype=mx.float32),
        )


def _next_bucket(n: int) -> int:
    for b in (256, 384, 512, 768, 1024, 1536, 2048, 4096):
        if n <= b:
            return b
    return ((n + 1023) // 1024) * 1024


class CompiledBackbone:
    """Bucketed static-KV compiled Qwen3 Backbone supporting batch=1 & batched batch=2 CFG."""

    def __init__(self, backbone_model):
        self.bb = backbone_model
        self.layers = backbone_model.layers
        self.num_layers = len(self.layers)
        self.num_heads = backbone_model.args.num_attention_heads
        self.num_kv_heads = backbone_model.args.num_key_value_heads
        self.head_dim = backbone_model.args.head_dim
        self.q_dim = self.num_heads * self.head_dim
        self.kv_dim = self.num_kv_heads * self.head_dim
        self.rope_theta = backbone_model.args.rope_theta
        self._qkv_fused: list[Optional[_FusedProjection]] = []
        self._compiled: dict[tuple[int, int], object] = {}
        self.rebuild()

    def rebuild(self) -> None:
        self._qkv_fused = [_try_fuse_qkv(l.self_attn) for l in self.layers]
        self._compiled.clear()

    def _get_step_fn(self, batch: int, cap: int):
        key = (batch, cap)
        fn = self._compiled.get(key)
        if fn is None:
            rope_theta = self.rope_theta
            q_dim = self.q_dim
            kv_dim = self.kv_dim
            n_heads = self.num_heads
            n_kv_heads = self.num_kv_heads
            head_dim = self.head_dim

            def step(
                codebooks: mx.array,
                k_bufs: list[mx.array],
                v_bufs: list[mx.array],
                write_pos: mx.array,
                rope_off: mx.array,
                valid_starts: mx.array,
            ):
                x = self.bb.embed_tokens(codebooks)
                z = mx.array(0, dtype=mx.int32)
                idx = mx.stack([z, z, write_pos, z])
                pos_grid = mx.arange(cap, dtype=mx.int32)[None, None, None, :]
                valid = (pos_grid >= valid_starts[:, None, None, None]) & (
                    pos_grid <= write_pos
                )
                mask = mx.where(
                    valid,
                    mx.array(0.0, dtype=x.dtype),
                    mx.array(-1e9, dtype=x.dtype),
                )
                new_ks = []
                new_vs = []
                for i, layer in enumerate(self.layers):
                    h = layer.input_layernorm(x)
                    attn = layer.self_attn
                    fused = self._qkv_fused[i]
                    if fused is not None:
                        qkv = fused(h)
                        q = qkv[..., :q_dim]
                        k = qkv[..., q_dim : q_dim + kv_dim]
                        v = qkv[..., q_dim + kv_dim :]
                    else:
                        q = attn.q_proj(h)
                        k = attn.k_proj(h)
                        v = attn.v_proj(h)
                    q = attn.q_norm(
                        q.reshape(batch, 1, n_heads, head_dim)
                    ).transpose(0, 2, 1, 3)
                    k = attn.k_norm(
                        k.reshape(batch, 1, n_kv_heads, head_dim)
                    ).transpose(0, 2, 1, 3)
                    v = v.reshape(batch, 1, n_kv_heads, head_dim).transpose(0, 2, 1, 3)
                    q = mx.fast.rope(
                        q,
                        head_dim,
                        traditional=False,
                        base=rope_theta,
                        scale=1.0,
                        offset=rope_off,
                    )
                    k = mx.fast.rope(
                        k,
                        head_dim,
                        traditional=False,
                        base=rope_theta,
                        scale=1.0,
                        offset=rope_off,
                    )
                    kb = mx.slice_update(k_bufs[i], k, idx, axes=(0, 1, 2, 3))
                    vb = mx.slice_update(v_bufs[i], v, idx, axes=(0, 1, 2, 3))
                    new_ks.append(kb)
                    new_vs.append(vb)
                    out = mx.fast.scaled_dot_product_attention(
                        q, kb, vb, scale=attn.scale, mask=mask
                    )
                    x = x + attn.o_proj(
                        out.transpose(0, 2, 1, 3).reshape(batch, 1, -1)
                    )
                    x = x + layer.mlp(layer.post_attention_layernorm(x))
                return self.bb.norm(x)[:, -1, :], new_ks, new_vs

            fn = mx.compile(step)
            self._compiled[key] = fn
        return fn

    def init_state(
        self,
        cond_cache: list[KVCache],
        uncond_cache: Optional[list[KVCache]],
        max_new_tokens: int,
    ) -> dict:
        """Pack prefilled cond (and optional uncond) KVCaches into a static batched state."""
        l_c = int(cond_cache[0].offset)
        dtype = cond_cache[0].keys.dtype
        if uncond_cache is None:
            l_max = l_c
            cap = _next_bucket(l_max + min(max_new_tokens, 256) + 4)
            k_bufs = []
            v_bufs = []
            zero_idx = mx.array([0, 0, 0, 0], dtype=mx.int32)
            for i in range(self.num_layers):
                kc = cond_cache[i].keys[:, :, :l_c, :]
                vc = cond_cache[i].values[:, :, :l_c, :]
                kb = mx.zeros((1, self.num_kv_heads, cap, self.head_dim), dtype=dtype)
                vb = mx.zeros((1, self.num_kv_heads, cap, self.head_dim), dtype=dtype)
                kb = mx.slice_update(kb, kc, zero_idx, axes=(0, 1, 2, 3))
                vb = mx.slice_update(vb, vc, zero_idx, axes=(0, 1, 2, 3))
                k_bufs.append(kb)
                v_bufs.append(vb)
            return {
                "batch": 1,
                "cap": cap,
                "k_bufs": k_bufs,
                "v_bufs": v_bufs,
                "write_pos": l_max,
                "rope_offsets": [l_c],
                "valid_starts": mx.array([0], dtype=mx.int32),
            }

        l_u = int(uncond_cache[0].offset)
        l_max = max(l_c, l_u)
        pad_c = l_max - l_c
        pad_u = l_max - l_u
        cap = _next_bucket(l_max + min(max_new_tokens, 256) + 4)
        k_bufs = []
        v_bufs = []
        idx_c = mx.array([0, 0, pad_c, 0], dtype=mx.int32)
        idx_u = mx.array([1, 0, pad_u, 0], dtype=mx.int32)
        for i in range(self.num_layers):
            kc = cond_cache[i].keys[:, :, :l_c, :]
            vc = cond_cache[i].values[:, :, :l_c, :]
            ku = uncond_cache[i].keys[:, :, :l_u, :]
            vu = uncond_cache[i].values[:, :, :l_u, :]
            kb = mx.zeros((2, self.num_kv_heads, cap, self.head_dim), dtype=dtype)
            vb = mx.zeros((2, self.num_kv_heads, cap, self.head_dim), dtype=dtype)
            kb = mx.slice_update(kb, kc, idx_c, axes=(0, 1, 2, 3))
            vb = mx.slice_update(vb, vc, idx_c, axes=(0, 1, 2, 3))
            kb = mx.slice_update(kb, ku, idx_u, axes=(0, 1, 2, 3))
            vb = mx.slice_update(vb, vu, idx_u, axes=(0, 1, 2, 3))
            k_bufs.append(kb)
            v_bufs.append(vb)
        return {
            "batch": 2,
            "cap": cap,
            "k_bufs": k_bufs,
            "v_bufs": v_bufs,
            "write_pos": l_max,
            "rope_offsets": [l_c, l_u],
            "valid_starts": mx.array([pad_c, pad_u], dtype=mx.int32),
        }

    def _grow_if_needed(self, state: dict) -> None:
        if state["write_pos"] < state["cap"]:
            return
        old_cap = state["cap"]
        new_cap = _next_bucket(old_cap + 256)
        batch = state["batch"]
        dtype = state["k_bufs"][0].dtype
        pad_len = new_cap - old_cap
        zeros_pad = mx.zeros(
            (batch, self.num_kv_heads, pad_len, self.head_dim), dtype=dtype
        )
        state["k_bufs"] = [
            mx.concatenate([kb, zeros_pad], axis=2) for kb in state["k_bufs"]
        ]
        state["v_bufs"] = [
            mx.concatenate([vb, zeros_pad], axis=2) for vb in state["v_bufs"]
        ]
        state["cap"] = new_cap

    def step(self, frame_codes: mx.array, state: dict) -> mx.array:
        self._grow_if_needed(state)
        batch = state["batch"]
        cb = frame_codes.reshape(1, 1, -1)
        if batch == 2:
            cb = mx.broadcast_to(cb, (2, 1, cb.shape[-1]))
        fn = self._get_step_fn(batch, state["cap"])
        pos = state["write_pos"]
        rope_off = mx.array(state["rope_offsets"], dtype=mx.int32)
        hidden, new_ks, new_vs = fn(
            cb,
            state["k_bufs"],
            state["v_bufs"],
            mx.array(pos, dtype=mx.int32),
            rope_off,
            state["valid_starts"],
        )
        state["k_bufs"] = new_ks
        state["v_bufs"] = new_vs
        state["write_pos"] = pos + 1
        state["rope_offsets"] = [o + 1 for o in state["rope_offsets"]]
        return hidden


class CompiledFirstSampler:
    """Device-side compiled lm_head + CFG + repetition penalty + top-k/top-p sampler."""

    def __init__(self, lm_head, vocab_size: int, codec_vocab_size: int):
        self.lm_head = lm_head
        self.vocab_size = vocab_size
        self.total_vocab = vocab_size + 1  # includes EOS at index vocab_size
        mask = np.zeros((self.total_vocab,), dtype=np.float32)
        if codec_vocab_size < vocab_size:
            mask[codec_vocab_size:vocab_size] = -1e9
        self.reserved_mask = mx.array(mask)
        self._compiled: dict[tuple[int, int, bool, bool], object] = {}

    def invalidate(self) -> None:
        self._compiled.clear()

    def _get_fn(self, batch: int, top_k: int, use_top_p: bool, use_rep: bool):
        key = (batch, top_k, use_top_p, use_rep)
        fn = self._compiled.get(key)
        if fn is None:
            total_v = self.total_vocab
            reserved = self.reserved_mask

            def sample_fn(
                hidden: mx.array,
                seen_mask: mx.array,
                gumbel: mx.array,
                inv_temp: mx.array,
                cfg_scale: mx.array,
                rep_pen: mx.array,
                top_p_arr: mx.array,
            ):
                logits_all = self.lm_head(hidden).astype(mx.float32)
                if batch == 2:
                    logits = logits_all[1] + cfg_scale * (logits_all[0] - logits_all[1])
                else:
                    logits = logits_all[0]
                if use_rep:
                    penalized = mx.where(
                        logits < 0.0, logits * rep_pen, logits / rep_pen
                    )
                    logits = mx.where(seen_mask, penalized, logits)
                scaled = (logits + reserved) * inv_temp
                if 0 < top_k < total_v:
                    kth = mx.partition(scaled, kth=total_v - top_k)[total_v - top_k]
                    scaled = mx.where(
                        scaled < kth, mx.array(-1e9, dtype=mx.float32), scaled
                    )
                if use_top_p:
                    probs = mx.softmax(scaled, axis=-1)
                    sorted_idx = mx.argsort(probs)
                    sorted_probs = mx.take(probs, sorted_idx, axis=-1)
                    cum_probs = mx.cumsum(sorted_probs, axis=-1)
                    mask_sorted = cum_probs <= (1.0 - top_p_arr)
                    inv_order = mx.argsort(sorted_idx)
                    drop_mask = mx.take(mask_sorted, inv_order, axis=-1)
                    max_idx = mx.argmax(scaled)
                    is_max = mx.arange(total_v) == max_idx
                    scaled = mx.where(
                        drop_mask & (~is_max), mx.array(-1e9, dtype=mx.float32), scaled
                    )
                tok = mx.argmax(scaled + gumbel).astype(mx.int32)
                if use_rep:
                    new_seen = seen_mask | (mx.arange(total_v, dtype=mx.int32) == tok)
                else:
                    new_seen = seen_mask
                return tok, new_seen

            fn = mx.compile(sample_fn)
            self._compiled[key] = fn
        return fn

    def __call__(
        self,
        hidden: mx.array,
        seen_mask: mx.array,
        *,
        temperature: float,
        top_k: int,
        top_p: float,
        cfg_scale: float,
        repetition_penalty: float,
    ) -> tuple[mx.array, mx.array]:
        batch = hidden.shape[0]
        if temperature <= 1e-5:
            gumbel = mx.zeros((self.total_vocab,), dtype=mx.float32)
            inv_temp = mx.array(1.0, dtype=mx.float32)
            use_top_p = False
        else:
            u = mx.random.uniform(
                low=1e-6, high=1.0 - 1e-6, shape=(self.total_vocab,)
            )
            gumbel = -mx.log(-mx.log(u))
            inv_temp = mx.array(1.0 / temperature, dtype=mx.float32)
            use_top_p = 0.0 < top_p < 1.0
        eff_top_k = min(top_k, self.total_vocab) if top_k else 0
        if eff_top_k == self.total_vocab:
            eff_top_k = 0
        use_rep = repetition_penalty != 1.0
        fn = self._get_fn(batch, eff_top_k, use_top_p, use_rep)
        return fn(
            hidden,
            seen_mask,
            gumbel,
            inv_temp,
            mx.array(cfg_scale, dtype=mx.float32),
            mx.array(repetition_penalty, dtype=mx.float32),
            mx.array(top_p, dtype=mx.float32),
        )

