"""Single-window Jev-Tiny Choice inference. All tensors are local, in float32."""

import json
import wave
from hashlib import sha256
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
import numpy as np
from tokenizers import Tokenizer

from earshot.assets import ROOT, verify


def features(path, filters):
    with wave.open(str(path)) as f:
        if f.getparams()[:3] != (1, 2, 16000) or not 200 < f.getnframes() <= 960000:
            raise ValueError("Expected mono 16 kHz PCM16, 201 samples to 60 s")
        samples = np.frombuffer(f.readframes(f.getnframes()), "<i2").astype("f") / 32768
        if len(samples) != f.getnframes():
            raise ValueError("Truncated WAV")
    windows = np.lib.stride_tricks.sliding_window_view(
        np.pad(samples, 200, "reflect"), 400
    )
    frames = windows[::160][:-1] * np.hanning(401)[:-1].astype("f")
    power = abs(np.fft.rfft(frames)) ** 2
    logs = np.log10(np.maximum(power @ filters.T, 1e-10))
    return mx.array((np.maximum(logs, logs.max() - 8) + 4) / 4, dtype=mx.float32)


# One SIMD group per (head, value channel). Each lane owns four of 128 keys.
# Keep the recurrent state in registers across the whole clip.
delta = mx.fast.metal_kernel(
    name="jev_delta",
    input_names=["q", "k", "v", "decay", "beta"],
    output_names=["out"],
    source="""
    uint lane = thread_position_in_threadgroup.x;
    uint channel = threadgroup_position_in_grid.x;
    uint head = channel / 128;
    float4 state = 0;
    for (uint t = 0; t < uint(q_shape[0]); ++t) {
        uint h = t*16 + head;
        uint i = h*128 + lane*4;
        uint j = t*2048 + channel;
        float4 key = float4(k[i],k[i+1],k[i+2],k[i+3]);
        float4 query = float4(q[i],q[i+1],q[i+2],q[i+3]);
        state *= decay[h];
        float residual = v[j] - simd_sum(dot(state,key));
        state += key * (beta[h] * residual);
        float y = simd_sum(dot(state,query));
        if (lane == 0) out[j] = y;
    }
    """,
)


class Tiny:
    def __init__(self):
        verify()
        self.tokenizer = Tokenizer.from_file(str(ROOT / "tokenizer.json"))
        with np.load(ROOT / "mel_filters.npz", allow_pickle=False) as archive:
            self.filters = archive["mel_128"]
        self.w = mx.load(str(ROOT / "part-00001.safetensors"))
        self.embeddings = {}

    def weight(self, name):
        w = self.w[name]
        if w.dtype != mx.float32:
            self.w[name] = w = w.astype(mx.float32)
        return w

    def linear(self, x, name):
        y = x @ self.weight(name + ".weight").T
        return y + self.weight(name + ".bias") if name + ".bias" in self.w else y

    def norm(self, x, name):
        gain = self.weight(name + ".weight")
        if name.startswith("language_model"):
            gain = gain + 1
        return mx.fast.rms_norm(x, gain, 1e-6)

    def attention(self, x, p, audio):
        n = len(x)
        dim, heads, kv, rotary, base = (
            (128, 16, 8, 128, 1e6) if audio else (256, 8, 2, 64, 1e7)
        )
        q = self.linear(x, p + "q_proj").reshape(n, heads, -1)
        if not audio:
            q, gate = mx.split(q, 2, axis=-1)
        k = self.linear(x, p + "k_proj").reshape(n, kv, dim)
        v = self.linear(x, p + "v_proj").reshape(n, kv, dim)

        def layout(a):
            return a.transpose(1, 0, 2)[None]

        def rotate(a, name):
            return mx.fast.rope(
                layout(self.norm(a, p + name)),
                rotary,
                traditional=False,
                base=base,
                scale=1.0,
                offset=0,
            )

        mask = "causal"
        if audio:
            blocks = mx.arange(n) // 4
            mask = blocks[:, None] >= blocks[None, :]
        y = mx.fast.scaled_dot_product_attention(
            rotate(q, "q_norm"),
            rotate(k, "k_norm"),
            layout(v),
            scale=dim**-0.5,
            mask=mask,
        )[0].transpose(1, 0, 2)
        if not audio:
            y = y * mx.sigmoid(gate)
        return self.linear(y.reshape(n, -1), p + "o_proj")

    def recurrent(self, x, p):
        raw = self.linear(x, p + "in_proj_qkv")
        taps = self.weight(p + "conv1d.weight")[:, 0, :]
        padded = mx.pad(raw, [(3, 0), (0, 0)])
        mixed = sum(padded[i : i + len(x)] * taps[:, i] for i in range(4))
        q, k, v = mx.split(nn.silu(mixed).reshape(len(x), 48, 128), 3, axis=1)

        def unit(a):
            return a * mx.rsqrt(mx.sum(a * a, axis=-1, keepdims=True) + 1e-6)

        beta = mx.sigmoid(self.linear(x, p + "in_proj_b"))
        step = self.linear(x, p + "in_proj_a") + self.weight(p + "dt_bias")
        decay = mx.exp(-mx.exp(self.weight(p + "A_log")) * mx.logaddexp(step, 0))
        (y,) = delta(
            inputs=[unit(q) * 128**-0.5, unit(k), v, decay, beta],
            output_shapes=[v.shape],
            output_dtypes=[mx.float32],
            grid=(2048 * 32, 1, 1),
            threadgroup=(32, 1, 1),
        )
        y = mx.fast.rms_norm(y, self.weight(p + "norm.weight"), 1e-6)
        return self.linear(
            y.reshape(len(x), -1) * nn.silu(self.linear(x, p + "in_proj_z")),
            p + "out_proj",
        )

    def stack(self, x, audio):
        prefix = "audio_encoder." if audio else "language_model."
        for i in range(5 if audio else 24):
            p = f"{prefix}layers.{i}."
            z = self.norm(x, p + "input_layernorm")
            if audio or i % 4 == 3:
                x = x + self.attention(z, p + "self_attn.", audio)
            else:
                x = x + self.recurrent(z, p + "linear_attn.")
            z = self.norm(x, p + "post_attention_layernorm")
            h = nn.silu(self.linear(z, p + "mlp.gate_proj")) * self.linear(
                z, p + "mlp.up_proj"
            )
            x = x + self.linear(h, p + "mlp.down_proj")
        return self.norm(x, prefix + "norm")

    def encode(self, path):
        x = features(path, self.filters)[None]
        for i in (1, 2):
            p = f"audio_encoder.conv{i}.conv."
            kernel = self.weight(p + "weight").transpose(0, 2, 1)
            x = nn.gelu(
                mx.conv1d(x, kernel, stride=2, padding=1) + self.weight(p + "bias")
            )
        x = self.stack(x[0], True)
        grouped = mx.pad(x, [(0, (-len(x)) % 4), (0, 0)]).reshape(-1, 6144)
        return self.linear(
            nn.relu(self.linear(grouped, "audio_adaptor.linear1")),
            "audio_adaptor.linear2",
        )

    def __call__(
        self, path, question, candidate_labels, *, reference_path=None, ordinal=False
    ):
        labels = candidate_labels
        if not 2 <= len(set(labels)) == len(labels) <= 64:
            raise ValueError("Expected 2–64 distinct labels")
        roles = ["input"] if reference_path is None else ["reference", "comparison"]
        paths = [path] if reference_path is None else [reference_path, path]
        if ordinal and len(labels) > 10:
            raise ValueError("Score supports at most 10 levels")
        request = dict(
            state=dict(
                audio=[dict(id=f"audio_{i}", role=r) for i, r in enumerate(roles)]
            ),
            model="qwen-audio-jev",
            questions=dict(
                q1=dict(
                    type="score" if ordinal else "choice",
                    instructions=question,
                    criteria=labels if ordinal else {s: s for s in labels},
                )
            ),
        )
        payload = json.dumps(request, ensure_ascii=False, separators=(",", ":"))
        if "<decide" in payload or "<|" in payload:
            raise ValueError("Reserved marker")
        prompt = (
            "<|im_start|>system\nYou are an audio decision model. "
            "Base each answer on the supplied audio.\n\n" + payload + "<|im_end|>\n"
        )
        ids = (
            self.tokenizer.encode(prompt).ids
            + self.tokenizer.encode("<|im_start|>user\n").ids
        )
        # Added markers from tokenizer_config.json, absent from tokenizer.json.
        table = self.w["language_model.embed_tokens.weight"]
        parts = [table[mx.array(ids)].astype(mx.float32)]
        for clip in paths:
            key = sha256(Path(clip).read_bytes()).digest()
            # Two entries keep the reference and comparison through order swaps.
            if key not in self.embeddings:
                if len(self.embeddings) == 2:
                    self.embeddings.pop(next(iter(self.embeddings)))
                self.embeddings[key] = self.encode(clip)
            parts.extend(
                [table[248070:248071], self.embeddings[key], table[248071:248072]]
            )
        parts.append(table[248066:248067])
        x = mx.concatenate([a.astype(mx.float32) for a in parts])
        if len(x) > 2048:
            raise ValueError("Context limit exceeded")
        decision = self.stack(x, False)[-1:]
        logits = self.linear(
            decision,
            "jev_decision_head.score" if ordinal else "jev_decision_head.choice",
        )[0, : len(labels)]
        return [
            dict(label=s, score=p) for s, p in zip(labels, mx.softmax(logits).tolist())
        ]


def reference(model):
    scores = model(
        str(ROOT / "waves16.wav"),
        "Which sound is most prominent in audio_0?",
        ["sea waves", "dog"],
    )
    print(scores, flush=True)
    if not abs(scores[0]["score"] - 0.9978) < 0.001:
        raise ValueError("Official sea waves smoke check failed")


if __name__ == "__main__":
    reference(Tiny())
