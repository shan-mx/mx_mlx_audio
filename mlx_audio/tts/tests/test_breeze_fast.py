"""Regression and numerical equivalence tests for Breeze TTS 2 fast inference."""

import pytest

try:
    import mlx.core as mx
except (ImportError, RuntimeError) as exc:  # pragma: no cover - no Metal host
    pytest.skip(f"MLX device unavailable: {exc}", allow_module_level=True)

from mlx_audio.tts.models.breeze_tts.breeze_tts import Model
from mlx_audio.tts.models.breeze_tts.config import ModelConfig
from mlx_audio.tts.models.breeze_tts.fast import (
    CompiledBackbone,
    CompiledDepthDecoder,
    QuantizableCodebooksHead,
    _get_depth_metal_kernel,
)
from mlx_audio.tts.models.qwen3_tts.speech_tokenizer import DecoderBlockUpsample


def _tiny_config(**overrides):
    values = dict(
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
        num_codebooks=4,
        vocab_size=16,
        text_vocab_size=32,
        text_encoder_config={
            "hidden_size": 32,
            "num_hidden_layers": 1,
            "intermediate_size": 64,
            "num_attention_heads": 2,
            "num_key_value_heads": 1,
            "head_dim": 16,
            "rms_norm_eps": 1e-6,
            "vocab_size": 32,
            "layer_types": ["full_attention"],
        },
        depth_decoder_config={
            "hidden_size": 64,
            "num_hidden_layers": 2,
            "intermediate_size": 128,
            "num_attention_heads": 4,
            "num_key_value_heads": 2,
            "head_dim": 16,
            "rms_norm_eps": 1e-5,
            "num_codebooks": 4,
            "vocab_size": 16,
            "audio_embed_size": 64,
        },
    )
    values.update(overrides)
    return ModelConfig(**values)


def test_polyphase_upsample_matches_conv_transpose():
    mx.random.seed(0)
    up = DecoderBlockUpsample(32, 16, upsample_rate=8)
    x = mx.random.normal((1, 10, 32))
    ref_full = up(x)
    mx.eval(ref_full)

    up.reset_state()
    ref_stream = mx.concatenate([up.step(x[:, i : i + 2, :]) for i in range(0, 10, 2)], axis=1)
    mx.eval(ref_stream)

    up.enable_polyphase()
    poly_full = up(x)
    mx.eval(poly_full)

    up.reset_state()
    poly_stream = mx.concatenate([up.step(x[:, i : i + 2, :]) for i in range(0, 10, 2)], axis=1)
    mx.eval(poly_stream)

    assert mx.allclose(ref_full, poly_full, atol=1e-4).item()
    assert mx.allclose(ref_stream, poly_stream, atol=1e-4).item()


@pytest.mark.parametrize("batch", [1, 2])
def test_metal_depth_rope_kv_gqa_kernel_matches_reference(batch):
    mx.random.seed(3)
    pos = 7
    half_d = 64
    from mlx_audio.lm.models.rope_utils import initialize_rope

    rope = initialize_rope(128, base=500000.0, traditional=False, max_position_embeddings=33)
    ones_first = mx.concatenate(
        [mx.ones((1, 1, 16, half_d), dtype=mx.float32), mx.zeros((1, 1, 16, half_d), dtype=mx.float32)],
        axis=-1,
    )
    rot = rope(ones_first, offset=0)
    cos_tab = rot[0, 0, :, :half_d]
    sin_tab = rot[0, 0, :, half_d:]

    qkv = mx.random.normal((batch, 1, 1536)).astype(mx.bfloat16)
    k_prev = mx.random.normal((batch, 2, 16, 128)).astype(mx.bfloat16)
    v_prev = mx.random.normal((batch, 2, 16, 128)).astype(mx.bfloat16)
    pos_arr = mx.array([pos], dtype=mx.int32)

    kernel = _get_depth_metal_kernel()
    out_k, k_new, v_new = kernel(
        inputs=[qkv, k_prev, v_prev, cos_tab, sin_tab, pos_arr],
        grid=(batch * 8 * 32, 1, 1),
        threadgroup=(32, 1, 1),
        output_shapes=[(batch, 1, 1024), (batch, 2, 16, 128), (batch, 2, 16, 128)],
        output_dtypes=[mx.bfloat16, mx.bfloat16, mx.bfloat16],
    )
    mx.eval(out_k, k_new, v_new)

    q = rope(qkv[..., :1024].reshape(batch, 1, 8, 128).transpose(0, 2, 1, 3), offset=pos)
    k = rope(qkv[..., 1024:1280].reshape(batch, 1, 2, 128).transpose(0, 2, 1, 3), offset=pos)
    v = qkv[..., 1280:].reshape(batch, 1, 2, 128).transpose(0, 2, 1, 3)
    k_ref = mx.concatenate([k_prev[:, :, :pos, :], k], axis=2)
    v_ref = mx.concatenate([v_prev[:, :, :pos, :], v], axis=2)
    out_ref = (
        mx.fast.scaled_dot_product_attention(q, k_ref, v_ref, scale=128**-0.5, mask=None)
        .transpose(0, 2, 1, 3)
        .reshape(batch, 1, 1024)
    )
    mx.eval(out_ref)

    assert float(mx.abs(k_new[:, :, : pos + 1, :] - k_ref).max().item()) <= 1e-2
    assert float(mx.abs(v_new[:, :, : pos + 1, :] - v_ref).max().item()) == 0.0
    assert float(mx.abs(out_k - out_ref).max().item()) <= 2e-2


def test_compiled_backbone_batched_cfg_matches_separate_runs():
    mx.random.seed(11)
    model = Model(_tiny_config())
    bb = model.backbone_model
    cond_emb = mx.random.normal((1, 13, 64))
    uncond_emb = mx.random.normal((1, 7, 64))
    step1 = mx.random.randint(0, 16, (1, 1, 4), dtype=mx.int32)
    step2 = mx.random.randint(0, 16, (1, 1, 4), dtype=mx.int32)

    c_ref = bb.make_cache()
    u_ref = bb.make_cache()
    _ = bb(input_embeddings=cond_emb, cache=c_ref)
    _ = bb(input_embeddings=uncond_emb, cache=u_ref)
    _ = bb(input_ids=step1, cache=c_ref)
    _ = bb(input_ids=step1, cache=u_ref)
    c_out_ref = bb(input_ids=step2, cache=c_ref)[:, -1, :]
    u_out_ref = bb(input_ids=step2, cache=u_ref)[:, -1, :]
    mx.eval(c_out_ref, u_out_ref)

    c_bat = bb.make_cache()
    u_bat = bb.make_cache()
    _ = bb(input_embeddings=cond_emb, cache=c_bat)
    _ = bb(input_embeddings=uncond_emb, cache=u_bat)
    compiled_bb = CompiledBackbone(bb)
    state = compiled_bb.init_state(c_bat, u_bat, max_new_tokens=16)
    _ = compiled_bb.step(step1[0, 0], state)
    both_out = compiled_bb.step(step2[0, 0], state)
    mx.eval(both_out)

    assert mx.allclose(both_out[:1], c_out_ref, atol=1e-4).item()
    assert mx.allclose(both_out[1:], u_out_ref, atol=1e-4).item()


def test_compiled_depth_greedy_matches_reference():
    mx.random.seed(17)
    model = Model(_tiny_config())
    model.depth_decoder.codebooks_head.weight = (
        mx.random.normal(model.depth_decoder.codebooks_head.weight.shape) * 0.5
    )
    hidden = mx.random.normal((1, 64))

    ref = model._depth_tokens(
        2,
        hidden,
        unconditional_hidden=None,
        cfg_scale=1.0,
        temperature=0.0,
        top_p=1.0,
        top_k=0,
    )

    model.depth_decoder.codebooks_head = QuantizableCodebooksHead.from_raw_head(
        model.depth_decoder.codebooks_head
    )
    compiled_depth = CompiledDepthDecoder(model.depth_decoder, model.config.codec_vocab_size)
    fast = compiled_depth(
        hidden, mx.array(2, dtype=mx.int32), temperature=0.0, top_k=0, top_p=1.0
    )
    mx.eval(fast)
    assert fast.tolist() == ref
