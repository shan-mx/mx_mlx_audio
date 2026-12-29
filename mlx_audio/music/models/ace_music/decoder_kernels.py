# Copyright © 2026 Neywa Labs Inc.
"""Metal 3 audio decoder kernels for M1–M4 Apple Silicon GPUs."""

from __future__ import annotations

import mlx.core as mx

_HEADER = """
#include <metal_simdgroup>
using namespace metal;
"""

_UNROLL = "#pragma clang loop unroll(full)"

# Fused 7x7 narrow output convolution for output_conv [out=2, 7, 7, in=128].
# Each simdgroup (32 lanes, 4 contiguous channels/lane = 128 channels) computes
# 8 consecutive frequency bins at a single (batch, time) row with coalesced half4 loads.
_NARROW_7X7_M3_SOURCE = """
    const uint3 gid = threadgroup_position_in_grid;
    const uint lane = thread_index_in_simdgroup;       // 0..31 -> channels [lane*4 .. lane*4+3]
    const uint sg = simdgroup_index_in_threadgroup;    // 0..3 -> 4 strips of 8 bins = 32 bins
    const int bh = int(gid.y);                         // b * HEIGHT + h
    const int b = bh / HEIGHT;
    const int h = bh - b * HEIGHT;
    const int w0 = int(gid.x) * 32 + int(sg) * 8;
    if (w0 >= WIDTH) return;

    const int ch_off = int(lane) * 4;
    float acc0[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    float acc1[8] = {0, 0, 0, 0, 0, 0, 0, 0};

    // Weight layout: w_packed [7, 7, 2, 128]
    for (int kh = 0; kh < 7; kh++) {
        const int ih = h + kh - 3;
        if (uint(ih) >= uint(HEIGHT)) continue;
        const device half* row_ptr = (const device half*)x + (size_t(b * HEIGHT + ih) * WIDTH) * 128 + ch_off;

        float4 pix[14];
        UNROLL
        for (int p = 0; p < 14; p++) {
            const int iw = w0 + p - 3;
            if (uint(iw) < uint(WIDTH)) {
                half4 h4 = *(const device half4*)(row_ptr + size_t(iw) * 128);
                pix[p] = float4(h4);
            } else {
                pix[p] = float4(0.0f);
            }
        }

        const device half* wk_row = (const device half*)w + size_t(kh) * (7 * 2 * 128) + ch_off;
        UNROLL
        for (int kw = 0; kw < 7; kw++) {
            const device half* w_base = wk_row + size_t(kw) * (2 * 128);
            float4 w0_v = float4(*(const device half4*)(w_base));
            float4 w1_v = float4(*(const device half4*)(w_base + 128));
            UNROLL
            for (int o = 0; o < 8; o++) {
                float4 pv = pix[o + kw];
                acc0[o] += dot(pv, w0_v);
                acc1[o] += dot(pv, w1_v);
            }
        }
    }

    const float b0 = float(bias[0]);
    const float b1 = float(bias[1]);
    UNROLL
    for (int o = 0; o < 8; o++) {
        float s0 = simd_sum(acc0[o]);
        float s1 = simd_sum(acc1[o]);
        if (lane == 0) {
            const size_t out_at = (size_t(bh) * WIDTH + (w0 + o)) * 2;
            y[out_at] = half(s0 + b0);
            y[out_at + 1] = half(s1 + b1);
        }
    }
"""


def bias_snake_kernel():
    """Fused per-channel bias add + per-frequency Snake activation."""
    return mx.fast.metal_kernel(
        name="bias_snake_per_frequency",
        input_names=["x", "bias", "alpha", "inverse_beta"],
        output_names=["y"],
        source="""
            uint index = thread_position_in_grid.x;
            if (index >= SIZE) return;
            uint ch = index % CHANNELS;
            uint bin = (index / CHANNELS) % BINS;
            float value = float(half(float(x[index]) + float(bias[ch])));
            float wave = sin(value * float(alpha[bin]));
            y[index] = half(fma(float(inverse_beta[bin]) * wave, wave, value));
        """,
    )


def interleave_both_kernel():
    """Interleave a single fused [B, T, F, STRIDE * C] upsample output with shortcut."""
    return mx.fast.metal_kernel(
        name="interleave_both_phases",
        input_names=["both", "shortcut"],
        output_names=["y"],
        source="""
            uint index = thread_position_in_grid.x;
            if (index >= SIZE) return;
            uint channel = index % CHANNELS;
            uint position = index / CHANNELS;
            uint phase = position % STRIDE;
            uint cell = position / STRIDE;
            float value = float(both[cell * (STRIDE * CHANNELS) + phase * CHANNELS + channel])
                        + float(shortcut[cell * CHANNELS + channel]);
            y[index] = half(value);
        """,
    )


def interleave_both_snake_kernel():
    """Interleave fused upsample + shortcut and compute next block's Snake in one pass."""
    return mx.fast.metal_kernel(
        name="interleave_both_phases_snake_next",
        input_names=["both", "shortcut", "next_alpha", "next_inverse_beta"],
        output_names=["y", "z"],
        source="""
            uint index = thread_position_in_grid.x;
            if (index >= SIZE) return;
            uint channel = index % CHANNELS;
            uint position = index / CHANNELS;
            uint phase = position % STRIDE;
            uint cell = position / STRIDE;
            uint out_bin = position % OUT_BINS;
            float value = float(both[cell * (STRIDE * CHANNELS) + phase * CHANNELS + channel])
                        + float(shortcut[cell * CHANNELS + channel]);
            half yh = half(value);
            y[index] = yh;
            float yf = float(yh);
            float wave = sin(yf * float(next_alpha[out_bin]));
            z[index] = half(fma(float(next_inverse_beta[out_bin]) * wave, wave, yf));
        """,
    )


class Metal3NarrowConv7x7:
    """Fused 7x7 conv kernel for output_conv [out=2, 7, 7, in=128] on FP16 Metal."""

    def __init__(self, weight, bias):
        if weight.shape != (2, 7, 7, 128):
            raise ValueError(f"Expected (2, 7, 7, 128) weight, got {weight.shape}")
        self.weight = mx.contiguous(weight.transpose(1, 2, 0, 3))
        self.bias = bias
        self.kernels = {}

    def arrays(self):
        return [self.weight, self.bias]

    def _kernel(self, height, width):
        key = (height, width)
        if key not in self.kernels:
            src = (
                _NARROW_7X7_M3_SOURCE.replace("UNROLL", _UNROLL)
                .replace("HEIGHT", str(height))
                .replace("WIDTH", str(width))
            )
            self.kernels[key] = mx.fast.metal_kernel(
                name=f"m3_narrow_7x7_{height}_{width}",
                input_names=["x", "w", "bias"],
                output_names=["y"],
                header=_HEADER,
                source=src,
            )
        return self.kernels[key]

    def __call__(self, x):
        batch, height, width, _ = x.shape
        (y,) = self._kernel(height, width)(
            inputs=[x, self.weight, self.bias],
            grid=(128 * -(-width // 32), batch * height, 1),
            threadgroup=(128, 1, 1),
            output_shapes=[(batch, height, width, 2)],
            output_dtypes=[x.dtype],
        )
        return y
