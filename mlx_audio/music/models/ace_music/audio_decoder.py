# Copyright © 2026 Neywa Labs Inc.
# Adapted from ACE-Music/ACE-Music-V1-Flash (Apache-2.0).

"""Audio decoder on MLX: audio latents [frames, 128] at 25 Hz to stereo 48 kHz PCM.

Port of the trained spectral decoder: a 1-D bottleneck, one shared 2-D block, then per
channel (left, right) seven residual upsampling blocks and a 7x7 output convolution that
predicts the real and imaginary STFT parts (2048 bins, 4 spectrum frames per latent
frame), followed by the inverse STFT (4096-point Hann window, hop 480).

On M5-class GPUs the convolutions of the FP16 model run on the tensor matmul primitive
(``tensor_conv.py``), with the phase interleave, the shortcut and the Snake activations
applied inside the kernels. On M1–M4 Metal GPUs (FP16), ``stride=(1, *)`` upsampling
phases are zero-padded to a single fused 3x3 Winograd convolution with fused bias+Snake,
fused interleave+next-Snake, and a Metal 3 simdgroup 7x7 output convolution
(``decoder_kernels.py``).
"""

import json
from pathlib import Path

import mlx.core as mx

from . import decoder_kernels, tensor_conv
from .istft import FFT_SIZE, overlap_add

# (time stride, frequency stride) of the seven upsampling blocks.
STRIDES = ((2, 2), (2, 2), (1, 2), (1, 2), (1, 4), (1, 2), (1, 2))


def _phases(kernel, stride):
    """Split a transposed convolution along one axis into ordinary convolutions."""
    padding, count = (kernel - stride) // 2, kernel // stride
    groups = {}
    for phase in range(stride):
        shift, first = divmod(phase + padding, stride)
        taps = [stride * (count - 1 - index) + first for index in range(count)]
        groups.setdefault((count - 1 - shift, shift), {})[phase] = taps
    return [(taps, low, high) for (low, high), taps in groups.items()]


def _snake_kernel():
    return mx.fast.metal_kernel(
        name="snake_per_frequency",
        input_names=["x", "alpha", "inverse_beta"],
        output_names=["y"],
        source="""
            uint index = thread_position_in_grid.x;
            if (index >= SIZE) return;
            uint bin = (index / CHANNELS) % BINS;
            float value = x[index];
            float wave = sin(value * alpha[bin]);
            y[index] = fma(inverse_beta[bin] * wave, wave, value);
        """,
    )


def _interleave_kernel():
    return mx.fast.metal_kernel(
        name="interleave_frequency_phases",
        input_names=["low", "high", "shortcut"],
        output_names=["y"],
        source="""
            uint index = thread_position_in_grid.x;
            if (index >= SIZE) return;
            uint channel = index % CHANNELS;
            uint position = index / CHANNELS;
            uint phase = position % STRIDE;
            uint cell = position / STRIDE;
            uint group = STRIDE / 2;
            uint source = (cell * group + phase % group) * CHANNELS + channel;
            float value = phase < group ? low[source] : high[source];
            y[index] = value + shortcut[cell * CHANNELS + channel];
        """,
    )


class AceMusicFlashAudioDecoder:
    def __init__(self, assets, *, chunk_batch=1, dtype=mx.float16):
        assets = Path(assets)
        self.config = json.loads((assets / "config.json").read_text())
        self.weights = {
            name: value.astype(dtype)
            for name, value in mx.load(str(assets / "weights.safetensors")).items()
        }
        mx.eval(self.weights)
        self.dtype = dtype
        self.width = self.config["width"]
        self.samples_per_latent = self.config["samples_per_latent"]
        self.chunk, self.overlap = (
            self.config["chunk_frames"],
            self.config["chunk_overlap"],
        )
        self.chunk_batch = chunk_batch
        self.tensor = dtype == mx.float16 and tensor_conv.available()
        self.wino_fast = (
            not self.tensor
            and dtype == mx.float16
            and mx.metal.is_available()
            and mx.default_device() == mx.gpu
        )
        self.snake_kernel = _snake_kernel()
        self.interleave_kernel = _interleave_kernel()
        self.upsample = {
            name: self._phase_convolutions(f"{name}.transposed_conv.weight", stride)
            for name, stride in (
                ("pre_split_block", (1, 1)),
                *((f"decoder_stream.{i}", s) for i, s in enumerate(STRIDES)),
            )
        }
        self.conv1, self.merged, self.projection, self.next_block = {}, {}, {}, {}
        self.wino_upsample = {}
        self.proj_bias = {}
        self.narrow_output = None
        if self.tensor:
            strides = dict(
                [("pre_split_block", (1, 1))]
                + [(f"decoder_stream.{i}", s) for i, s in enumerate(STRIDES)]
            )
            names = list(strides)
            for index, (name, stride) in enumerate(strides.items()):
                projection = self.weights.pop(f"{name}.projection.weight")
                self.projection[name] = tensor_conv.TensorConv(
                    [(projection[:, None, None, :], (0, 0))],
                    self.weights.pop(f"{name}.projection.bias")
                    + self.weights.pop(f"{name}.transposed_conv.bias"),
                )
                self.conv1[name] = tensor_conv.TensorConv(
                    [(self.weights.pop(f"{name}.conv1.weight"), (1, 1))],
                    self.weights.pop(f"{name}.conv1.bias"),
                    snake=True,
                )
                groups = self.upsample.pop(name)
                if stride[0] == 1:
                    self.next_block[name] = (
                        names[index + 1] if index + 1 < len(names) else None
                    )
                    self.merged[name] = tensor_conv.TensorConv(
                        [(weight, low) for weight, low, *_ in groups],
                        shortcut=True,
                        snake_next=self.next_block[name] is not None,
                    )
                else:
                    self.upsample[name] = [
                        (
                            tensor_conv.TensorConv([(weight, low)]),
                            low,
                            high,
                            time_taps,
                            frequency_taps,
                        )
                        for weight, low, high, time_taps, frequency_taps in groups
                    ]
            self.output = tensor_conv.NarrowTensorConv(
                self.weights.pop("output_conv.weight"),
                self.weights.pop("output_conv.bias"),
                (3, 3),
            )
            mx.eval(self.output.arrays())
            mx.eval(
                [
                    layer.arrays()
                    for layer in (
                        *self.conv1.values(),
                        *self.merged.values(),
                        *self.projection.values(),
                    )
                ],
                [
                    entry[0].arrays()
                    for entries in self.upsample.values()
                    for entry in entries
                ],
            )
        elif self.wino_fast:
            self.bias_snake_kernel = decoder_kernels.bias_snake_kernel()
            self.interleave_both_kernel = decoder_kernels.interleave_both_kernel()
            self.interleave_both_snake_kernel = decoder_kernels.interleave_both_snake_kernel()
            all_names = ["pre_split_block"] + [f"decoder_stream.{i}" for i in range(len(STRIDES))]
            for name in all_names:
                self.proj_bias[name] = (
                    self.weights[f"{name}.projection.bias"]
                    + self.weights[f"{name}.transposed_conv.bias"]
                )
            # Zero-pad (3, 2) frequency-upsampling phase pairs to a single fused (3, 3) kernel
            # so MLX dispatches its Winograd F(6, 3) Metal path once instead of two direct convs.
            for index, stride in enumerate(STRIDES):
                if stride[0] == 1 and stride[1] > 1:
                    name = f"decoder_stream.{index}"
                    groups = self.upsample[name]
                    if len(groups) == 2:
                        (lw, lf, lt, _, lfp), (hw, hf, ht, _, hfp) = groups
                        if (
                            lw.shape[1:3] == (3, 2)
                            and hw.shape[1:3] == (3, 2)
                            and lf[0] == 1
                            and lt[0] == 1
                            and hf[0] == 1
                            and ht[0] == 1
                            and lfp + hfp == list(range(stride[1]))
                        ):
                            z = mx.zeros((lw.shape[0], 3, 1, lw.shape[3]), dtype=lw.dtype)
                            lw3 = mx.concatenate([lw, z], axis=2) if lf[1] == 1 else mx.concatenate([z, lw], axis=2)
                            hw3 = mx.concatenate([hw, z], axis=2) if hf[1] == 1 else mx.concatenate([z, hw], axis=2)
                            self.wino_upsample[name] = mx.contiguous(mx.concatenate([lw3, hw3], axis=0))
                            del self.upsample[name]
            out_w = self.weights["output_conv.weight"]
            if out_w.shape == (2, 7, 7, 128):
                self.narrow_output = decoder_kernels.Metal3NarrowConv7x7(
                    out_w, self.weights["output_conv.bias"]
                )
                mx.eval(self.narrow_output.arrays())
            mx.eval(self.upsample, self.wino_upsample, self.proj_bias)
        else:
            mx.eval(self.upsample)
        mx.eval(self.weights)
        self.compile_blocks = (
            dtype == mx.float16
            and chunk_batch == 1
            and mx.metal.is_available()
        )
        self.compiled_blocks = {}

    def _phase_convolutions(self, name, stride):
        """[(weight, low padding, high padding, time phases, frequency phases)] for one transposed convolution."""
        weight = self.weights.pop(name)
        convolutions = []
        for time_taps, time_low, time_high in _phases(weight.shape[1], stride[0]):
            for frequency_taps, frequency_low, frequency_high in _phases(
                weight.shape[2], stride[1]
            ):
                kernels = [
                    weight[:, mx.array(time_taps[t])][:, :, mx.array(frequency_taps[f])]
                    for t in time_taps
                    for f in frequency_taps
                ]
                convolutions.append(
                    (
                        mx.concatenate(kernels, axis=0),
                        (time_low, frequency_low),
                        (time_high, frequency_high),
                        list(time_taps),
                        list(frequency_taps),
                    )
                )
        return convolutions

    def _snake(self, x, name):
        """Snake activation; the factors are per channel (1-D) or per frequency bin (2-D)."""
        alpha, inverse_beta = (
            self.weights[f"{name}.alpha"],
            self.weights[f"{name}.inverse_beta"],
        )
        if x.ndim == 3:
            return x + inverse_beta * mx.square(mx.sin(x * alpha))
        (y,) = self.snake_kernel(
            inputs=[x, alpha, inverse_beta],
            template=[
                ("SIZE", x.size),
                ("CHANNELS", x.shape[-1]),
                ("BINS", x.shape[-2]),
            ],
            grid=(x.size, 1, 1),
            threadgroup=(256, 1, 1),
            output_shapes=[x.shape],
            output_dtypes=[x.dtype],
        )
        return y

    def _tensor_block(self, x, activated, name, stride):
        batch, time, frequency, _ = x.shape
        alpha, inverse_beta = (
            self.weights[f"{name}.act.alpha"],
            self.weights[f"{name}.act.inverse_beta"],
        )
        shortcut = self.projection[name](x)
        if activated is None:
            activated = self._snake(x, f"{name}.act")
        x = self.conv1[name](activated, alpha=alpha, inverse_beta=inverse_beta)
        channels = shortcut.shape[-1]
        if name in self.merged:
            shape = (batch, time, frequency * stride[1], channels)
            following = self.next_block[name]
            if following is None:
                return self.merged[name](x, shortcut=shortcut).reshape(shape), None
            y, z = self.merged[name](
                x,
                shortcut=shortcut,
                next_alpha=self.weights[f"{following}.act.alpha"],
                next_inverse_beta=self.weights[f"{following}.act.inverse_beta"],
            )
            return y.reshape(shape), z.reshape(shape)
        phases = {}
        for layer, _, _, time_phases, frequency_phases in self.upsample[name]:
            y = layer(x).reshape(
                batch,
                time,
                frequency,
                len(time_phases),
                len(frequency_phases),
                channels,
            )
            for t, time_phase in enumerate(time_phases):
                for f, frequency_phase in enumerate(frequency_phases):
                    phases[time_phase, frequency_phase] = y[:, :, :, t, f]
        rows = [
            mx.stack([phases[t, f] for f in range(stride[1])], axis=3)
            for t in range(stride[0])
        ]
        x = mx.stack(rows, axis=2) + shortcut[:, :, None, :, None]
        return x.reshape(batch, time * stride[0], frequency * stride[1], channels), None

    def _linear(self, x, name):
        return x @ self.weights[f"{name}.weight"].T + self.weights[f"{name}.bias"]

    def _wino_block(self, x, activated, name, stride, next_name):
        """FP16 Metal block using fused bias+Snake, single Winograd 3x3 upsample, and fused next-Snake."""
        batch, time, frequency, _ = x.shape
        shortcut = x @ self.weights[f"{name}.projection.weight"].T + self.proj_bias[name]
        s1 = activated if activated is not None else self._snake(x, f"{name}.act")
        c1 = mx.conv2d(s1, self.weights[f"{name}.conv1.weight"], padding=1)
        (s2,) = self.bias_snake_kernel(
            inputs=[
                c1,
                self.weights[f"{name}.conv1.bias"],
                self.weights[f"{name}.act.alpha"],
                self.weights[f"{name}.act.inverse_beta"],
            ],
            template=[
                ("SIZE", c1.size),
                ("CHANNELS", c1.shape[-1]),
                ("BINS", c1.shape[-2]),
            ],
            grid=(c1.size, 1, 1),
            threadgroup=(256, 1, 1),
            output_shapes=[c1.shape],
            output_dtypes=[c1.dtype],
        )
        channels = s2.shape[-1]
        if name in self.wino_upsample:
            both = mx.conv2d(s2, self.wino_upsample[name], padding=1)
            out_shape = (batch, time, frequency * stride[1], channels)
            out_size = batch * time * frequency * stride[1] * channels
            if next_name is not None:
                y, z = self.interleave_both_snake_kernel(
                    inputs=[
                        both,
                        shortcut,
                        self.weights[f"{next_name}.act.alpha"],
                        self.weights[f"{next_name}.act.inverse_beta"],
                    ],
                    template=[
                        ("SIZE", out_size),
                        ("CHANNELS", channels),
                        ("STRIDE", stride[1]),
                        ("OUT_BINS", frequency * stride[1]),
                    ],
                    grid=(out_size, 1, 1),
                    threadgroup=(256, 1, 1),
                    output_shapes=[out_shape, out_shape],
                    output_dtypes=[both.dtype, both.dtype],
                )
                return y, z
            (y,) = self.interleave_both_kernel(
                inputs=[both, shortcut],
                template=[
                    ("SIZE", out_size),
                    ("CHANNELS", channels),
                    ("STRIDE", stride[1]),
                ],
                grid=(out_size, 1, 1),
                threadgroup=(256, 1, 1),
                output_shapes=[out_shape],
                output_dtypes=[both.dtype],
            )
            return y, None
        phases = {}
        for weight, low, high, time_phases, frequency_phases in self.upsample[name]:
            y = mx.conv_general(s2, weight, padding=(list(low), list(high)))
            y = y.reshape(
                batch,
                time,
                frequency,
                len(time_phases),
                len(frequency_phases),
                channels,
            )
            for t, time_phase in enumerate(time_phases):
                for f, frequency_phase in enumerate(frequency_phases):
                    phases[time_phase, frequency_phase] = y[:, :, :, t, f]
        rows = [
            mx.stack([phases[t, f] for f in range(stride[1])], axis=3)
            for t in range(stride[0])
        ]
        y = (mx.stack(rows, axis=2) + shortcut[:, :, None, :, None]).reshape(
            batch, time * stride[0], frequency * stride[1], channels
        )
        return y, None

    def _run_wino_block(self, x, activated, name, stride, next_name, compile_ok):
        if not self.compile_blocks or not compile_ok:
            y, z = self._wino_block(x, activated, name, stride, next_name)
            mx.eval(y) if z is None else mx.eval(y, z)
            return y, z
        key = (name, x.shape[1], activated is not None, next_name)
        if key not in self.compiled_blocks:
            if activated is not None:
                self.compiled_blocks[key] = mx.compile(
                    lambda xi, ai: self._wino_block(xi, ai, name, stride, next_name)
                )
            else:
                self.compiled_blocks[key] = mx.compile(
                    lambda xi: self._wino_block(xi, None, name, stride, next_name)
                )
        if activated is not None:
            y, z = self.compiled_blocks[key](x, activated)
        else:
            y, z = self.compiled_blocks[key](x)
        mx.eval(y) if z is None else mx.eval(y, z)
        return y, z

    def _block(self, x, name, stride, *, staged=False):
        """Residual upsampling block: output [batch, time * stride[0], frequency * stride[1], channels]."""
        batch, time, frequency, _ = x.shape
        shortcut = (
            self._linear(x, f"{name}.projection")
            + self.weights[f"{name}.transposed_conv.bias"]
        )
        x = self._snake(x, f"{name}.act")
        if staged:
            mx.eval(shortcut, x)
        x = (
            mx.conv2d(x, self.weights[f"{name}.conv1.weight"], padding=1)
            + self.weights[f"{name}.conv1.bias"]
        )
        if staged:
            mx.eval(x)
        x = self._snake(x, f"{name}.act")
        if staged:
            mx.eval(x)
        channels = x.shape[-1]
        convolutions = self.upsample[name]
        if stride[0] == 1 and stride[1] > 1:
            (low_weight, low_from, low_to, _, _), (
                high_weight,
                high_from,
                high_to,
                _,
                _,
            ) = convolutions
            low = mx.conv_general(x, low_weight, padding=(list(low_from), list(low_to)))
            high = mx.conv_general(
                x, high_weight, padding=(list(high_from), list(high_to))
            )
            if staged:
                mx.eval(low, high)
            del x
            shape = (batch, time, frequency * stride[1], channels)
            (y,) = self.interleave_kernel(
                inputs=[low, high, shortcut],
                template=[
                    ("SIZE", batch * time * frequency * stride[1] * channels),
                    ("CHANNELS", channels),
                    ("STRIDE", stride[1]),
                ],
                grid=(batch * time * frequency * stride[1] * channels, 1, 1),
                threadgroup=(256, 1, 1),
                output_shapes=[shape],
                output_dtypes=[low.dtype],
            )
            if staged:
                mx.eval(y)
            return y
        phases = {}
        for weight, low, high, time_phases, frequency_phases in convolutions:
            y = mx.conv_general(x, weight, padding=(list(low), list(high)))
            y = y.reshape(
                batch,
                time,
                frequency,
                len(time_phases),
                len(frequency_phases),
                channels,
            )
            for t, time_phase in enumerate(time_phases):
                for f, frequency_phase in enumerate(frequency_phases):
                    phases[time_phase, frequency_phase] = y[:, :, :, t, f]
        rows = [
            mx.stack([phases[t, f] for f in range(stride[1])], axis=3)
            for t in range(stride[0])
        ]
        x = mx.stack(rows, axis=2) + shortcut[:, :, None, :, None]
        return x.reshape(batch, time * stride[0], frequency * stride[1], channels)

    def _run_block(self, x, name, stride, fixed_chunk):
        if not self.compile_blocks or not fixed_chunk:
            return self._block(x, name, stride, staged=True)
        if name not in self.compiled_blocks:
            self.compiled_blocks[name] = mx.compile(
                lambda value: self._block(value, name, stride)
            )
        output = self.compiled_blocks[name](x)
        mx.eval(output)
        return output

    def _spectrum(self, latent, trim=0):
        """[batch, frames, 128] -> real/imaginary spectrum [batch * 2, 4 * frames, 2048, 2] (left rows first)."""
        batch, frames, _ = latent.shape
        name = "bottleneck_block"
        x = self._linear(self._snake(latent, f"{name}.act"), f"{name}.conv1")
        x = self._linear(
            self._snake(x, f"{name}.act2"), f"{name}.conv2"
        ) + self._linear(latent, f"{name}.shortcut")
        x = x.reshape(batch, frames, 8 * self.width, 8).transpose(0, 1, 3, 2)
        if self.tensor:
            return self._tensor_spectrum(x)
        if self.wino_fast:
            return self._wino_spectrum(x, frames == self.chunk, trim=trim)
        x = self._run_block(x, "pre_split_block", (1, 1), frames == self.chunk)
        x = mx.concatenate(mx.split(x, 2, axis=-1), axis=0)
        for index, stride in enumerate(STRIDES):
            if index == 3 and trim:
                x = mx.contiguous(x[:, trim:-trim])
            x = self._run_block(
                x, f"decoder_stream.{index}", stride, frames == self.chunk and not (trim and index >= 3)
            )
        spectrum = (
            mx.conv2d(x, self.weights["output_conv.weight"], padding=3)
            + self.weights["output_conv.bias"]
        )
        if trim:
            spectrum = mx.pad(spectrum, [(0, 0), (trim, trim), (0, 0), (0, 0)])
        return spectrum

    def _wino_spectrum(self, x, fixed_chunk, trim=0):
        x, _ = self._run_wino_block(x, None, "pre_split_block", (1, 1), None, fixed_chunk)
        x = mx.concatenate(mx.split(x, 2, axis=-1), axis=0)
        activated = None
        for index, stride in enumerate(STRIDES):
            if index == 3 and trim:
                x = mx.contiguous(x[:, trim:-trim])
                if activated is not None:
                    activated = mx.contiguous(activated[:, trim:-trim])
            next_name = (
                f"decoder_stream.{index + 1}"
                if (index + 1 < len(STRIDES) and f"decoder_stream.{index}" in self.wino_upsample)
                else None
            )
            x, activated = self._run_wino_block(
                x, activated, f"decoder_stream.{index}", stride, next_name, fixed_chunk
            )
        if self.narrow_output is not None:
            spectrum = self.narrow_output(x)
        else:
            spectrum = (
                mx.conv2d(x, self.weights["output_conv.weight"], padding=3)
                + self.weights["output_conv.bias"]
            )
        if trim:
            spectrum = mx.pad(spectrum, [(0, 0), (trim, trim), (0, 0), (0, 0)])
        return spectrum

    def _tensor_spectrum(self, x):
        x, activated = self._tensor_block(x, None, "pre_split_block", (1, 1))
        mx.eval(x, activated)
        x, activated = (
            mx.concatenate(mx.split(value, 2, axis=-1), axis=0)
            for value in (x, activated)
        )
        for index, stride in enumerate(STRIDES):
            x, activated = self._tensor_block(
                x, activated, f"decoder_stream.{index}", stride
            )
            mx.eval(x) if activated is None else mx.eval(x, activated)
        return self.output(x)

    def _decode_chunks(self, chunks, trim=0):
        count, frames, _ = chunks.shape
        spectrum = self._spectrum(chunks.astype(self.dtype), trim=trim).astype(mx.float32)
        bins = mx.pad(
            spectrum[..., 0] + 1j * spectrum[..., 1], [(0, 0), (0, 0), (0, 1)]
        )
        signal = mx.fft.irfft(bins, n=FFT_SIZE, stream=mx.gpu)
        audio = overlap_add(signal, frames * self.samples_per_latent)
        return audio.reshape(2, count, -1).swapaxes(0, 1)

    def iter_pcm(self, latent, *, start_sample=0):
        yield from self._pieces(latent, start_sample, offline=False)

    def _pieces(self, latent, start_sample, offline):
        latent = latent.astype(mx.float32)
        total, spl = latent.shape[0], self.samples_per_latent
        if not 0 <= start_sample <= total * spl:
            raise ValueError("start_sample outside latent window")
        if start_sample == total * spl:
            return
        compact = (
            offline
            and not start_sample
            and not self.tensor
            and self.dtype == mx.float16
            and (self.chunk, self.overlap, self.chunk_batch) == (128, 32, 1)
            and mx.metal.is_available()
        )
        overlap = 20 if compact else self.overlap
        hop = self.chunk - overlap
        starts = list(range(0, total - self.chunk + 1, hop))
        if not starts or starts[-1] + self.chunk != total:
            starts.append(max(0, total - self.chunk))
        margin = (overlap // 2) * spl
        position = start_sample
        for first in range(0, len(starts), self.chunk_batch):
            group = starts[first : first + self.chunk_batch]
            last_group = first + len(group) == len(starts)
            group_end = min(total, group[-1] + self.chunk) * spl
            if not last_group:
                group_end -= margin
            if group_end <= position:
                continue
            trim = 20 if compact and first and not last_group else 0
            audio = self._decode_chunks(
                mx.stack([latent[start : start + self.chunk] for start in group]),
                trim=trim,
            )
            for offset, start in enumerate(group):
                index = first + offset
                end = audio.shape[-1] - (margin if index < len(starts) - 1 else 0)
                absolute_end = start * spl + end
                if absolute_end <= position:
                    continue
                piece = audio[offset, :, position - start * spl : end].T
                mx.eval(piece)
                yield piece
                position = absolute_end

    def decode(self, latent, *, start_sample=0):
        pieces = list(self._pieces(latent, start_sample, offline=True))
        return (
            mx.concatenate(pieces, axis=0)
            if pieces
            else mx.zeros((0, 2), dtype=mx.float32)
        )
