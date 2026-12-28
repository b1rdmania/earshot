"""Optional local inference. Only setup-models may fetch weights."""

import hashlib
import shutil
import tempfile
from functools import lru_cache
from pathlib import Path
from urllib.request import urlopen

MODELS = {
    "utmos": (
        "https://huggingface.co/OpenVoiceOS-Model-Exports/utmos-onnx/resolve/417c324a2fbdaea0ed5db3c719ff108e18b8f019/utmos22_strong.onnx",
        "ece7ddb0999d0f12ffe8d7586b3618b8b6fa89269b5152288e4440d686409f69",
    ),
    "dns": (
        "https://raw.githubusercontent.com/microsoft/DNS-Challenge/785ab12275d5cf9341c5e946b0eee9f8825ece3b/DNSMOS/DNSMOS/sig_bak_ovr.onnx",
        "269fbebdb513aa23cddfbb593542ecc540284a91849ac50516870e1ac78f6edd",
    ),
    "speaker": (
        "https://github.com/k2-fsa/sherpa-onnx/releases/download/speaker-recongition-models/3dspeaker_speech_eres2net_base_sv_zh-cn_3dspeaker_16k.onnx",
        "f1ee61be04000b50392a63442e5dd9feaea7e81dddd494d3647cf1c3d88a1498",
    ),
    "yamnet": (
        "https://huggingface.co/zeropointnine/yamnet-onnx/resolve/ac2ca3bd45d12ec1f19f1144205ea529b4e9dedf/yamnet.onnx",
        "1510041dce24a2e9e84ec546807ac408ae496da6d1ed41bc3ccba649623f8e19",
    ),
}
WHISPER_REV = "536b0662742c02347bc0e980a01041f333bce120"


def weights(root, name, download=False):
    if name == "whisper":
        from huggingface_hub import snapshot_download

        return snapshot_download(
            "Systran/faster-whisper-small",
            revision=WHISPER_REV,
            allow_patterns=[
                "config.json",
                "model.bin",
                "tokenizer.json",
                "vocabulary.txt",
            ],
            local_files_only=not download,
        )
    url, digest = MODELS[name]
    path = root / (name + ".onnx")

    def verify(p):
        with p.open("rb") as f:
            if hashlib.file_digest(f, "sha256").hexdigest() != digest:
                raise ValueError(f"Checksum failed for {name}")

    if not path.exists():
        if not download:
            raise ValueError(f"Run earshot setup-models {name} --models {root}")
        root.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=root) as d:
            tmp = Path(d) / "download"
            with urlopen(url, timeout=90) as src, tmp.open("wb") as dest:
                shutil.copyfileobj(src, dest)
            verify(tmp)
            tmp.replace(path)
    else:
        verify(path)
    return str(path)


@lru_cache(maxsize=5)
def engine(root, name):
    path = weights(root, name)
    if name == "whisper":
        from faster_whisper import WhisperModel

        return WhisperModel(
            path,
            device="cpu",
            compute_type="int8",
            cpu_threads=4,
            local_files_only=True,
        )
    if name == "speaker":
        import sherpa_onnx as so

        return so.SpeakerEmbeddingExtractor(
            so.SpeakerEmbeddingExtractorConfig(model=path, num_threads=2)
        )
    import onnxruntime as ort

    ort.disable_telemetry_events()
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 4
    return ort.InferenceSession(path, opts, providers=["CPUExecutionProvider"])


def audio(path):
    import soundfile as sf
    import soxr

    y, sr = sf.read(path, dtype="float32", always_2d=True)
    y = y.mean(axis=1)
    return soxr.resample(y, sr, 16000) if sr != 16000 else y


def mos(root, name, y):
    import numpy as np

    if len(y) < 16000 or len(y) > 480000 or not y.any():
        raise ValueError("MOS requires 1–30 seconds of nonsilent speech")
    model = engine(root, name)
    if name == "utmos":
        return float(model.run(None, {"wave": y[None]})[0].item())
    # DNSMOS P.835 non-personalized overall polynomial, 9.01 s windows.
    size = 144160
    while len(y) < size:
        y = np.tile(y, 2)
    frames = np.stack([y[i : i + size] for i in range(0, len(y) - size + 1, 16000)])
    raw = model.run(None, {"input_1": frames})[0][:, 2]
    return float(np.polyval([-0.06766283, 1.11546468, 0.04602535], raw).mean())


def embed(root, y):
    import numpy as np

    if len(y) > 960000:
        raise ValueError("Use up to 60 s for speaker comparison")
    model = engine(root, "speaker")
    stream = model.create_stream()
    stream.accept_waveform(16000, y)
    stream.input_finished()
    if not y.any() or not model.is_ready(stream):
        raise ValueError("Need nonsilent speech for speaker comparison")
    v = np.asarray(model.compute(stream))
    return v / np.linalg.norm(v)


def instrument(root, y):
    import numpy as np

    # Max pooled class within each family, averaged over time first.
    scores = (
        engine(root, "yamnet")
        .run(["output_0"], {"waveform": np.pad(y, (0, max(0, 15600 - len(y))))})[0]
        .mean(axis=0)
    )
    groups = {
        "guitar or bass": (135, 142),
        "keys or synth": (147, 156),
        "drums or percussion": (156, 179),
        "orchestral instruments": (179, 195),
    }
    values = {k: float(scores[i:j].max()) for k, (i, j) in groups.items()}
    best = max(values, key=values.get)
    return dict(family=best if values[best] >= 0.1 else "unclear", scores=values)


def words(root, y, language):
    segments, _ = engine(root, "whisper").transcribe(
        y,
        language=language,
        word_timestamps=True,
        beam_size=1,
        condition_on_previous_text=False,
    )
    return [(w.word.strip(), w.start, w.end) for s in segments for w in s.words]
