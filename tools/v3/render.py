"""Generate a controlled seed sweep. Fail if identical seeds fail to replay."""

import hashlib
import json
import subprocess
import sys
from pathlib import Path

from earshot.dcn import require_offline

LINES = {
    "en": [
        "Could you leave it by the door?",
        "The next train leaves in twenty minutes.",
        "I thought you were coming home tonight.",
        "We can try again tomorrow.",
    ],
    "de": [
        "Kannst du es an der Tür abstellen?",
        "Der nächste Zug fährt in zwanzig Minuten.",
        "Ich dachte du kommst heute Abend nach Hause.",
        "Wir können es morgen noch einmal versuchen.",
    ],
    "es": [
        "¿Puedes dejarlo junto a la puerta?",
        "El próximo tren sale en veinte minutos.",
        "Pensé que volverías a casa esta noche.",
        "Podemos intentarlo de nuevo mañana.",
    ],
}
SEEDS = (17, 483, 2069)


def render(path, inputs, seed):
    import onnxruntime as ort

    ort.set_seed(seed)
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 1
    opts.inter_op_num_threads = 1
    session = ort.InferenceSession(str(path), opts, providers=["CPUExecutionProvider"])
    return session.run(None, inputs)[0].ravel()


def generate(root, out):
    require_offline()
    import numpy as np
    import onnxruntime as ort
    import soundfile as sf

    ort.disable_telemetry_events()
    files = {
        line.split()[1]: line.split()[0]
        for line in Path(__file__).with_name("piper.sha256").read_text().splitlines()
    }
    for name, sha in files.items():
        with (root / name).open("rb") as f:
            if hashlib.file_digest(f, "sha256").hexdigest() != sha:
                raise ValueError(name)
    out.mkdir(parents=True, exist_ok=False)
    groups = []
    for name, sha in files.items():
        if not name.endswith(".onnx"):
            continue
        config = json.loads((root / (name + ".json")).read_text())
        lang = config["espeak"]["voice"]
        alphabet = config["phoneme_id_map"]
        scales = [
            config["inference"][k] for k in ("noise_scale", "length_scale", "noise_w")
        ]
        for speaker in range(config["num_speakers"]):
            for index, text in enumerate(LINES[lang]):
                ipa = subprocess.check_output(
                    ["espeak-ng", "-q", "--ipa", "-v", lang, text], text=True
                ).strip()
                phones = ipa + text[-1]
                ids = alphabet["^"][:]
                for phone in phones:
                    ids += alphabet[phone] + alphabet["_"]
                ids += alphabet["$"]
                inputs = {
                    "input": np.array([ids], dtype="int64"),
                    "input_lengths": np.array([len(ids)], dtype="int64"),
                    "scales": np.array(scales, dtype="float32"),
                }
                if config["num_speakers"] > 1:
                    inputs["sid"] = np.array([speaker], dtype="int64")
                control = {
                    "script": text,
                    "language": lang,
                    "voice": speaker,
                    "checkpoint": sha,
                    "config": files[name + ".json"],
                    "settings": {
                        "provider": "cpu",
                        "runtime": ort.__version__,
                        "threads": 1,
                        "phones": ids,
                        "scales": scales,
                        "rate": 22050,
                        "format": "PCM_16",
                    },
                }
                takes = []
                for seed in SEEDS:
                    y = render(root / name, inputs, seed)
                    if not np.isfinite(y).all() or not np.array_equal(
                        y, render(root / name, inputs, seed)
                    ):
                        raise ValueError("Seed did not reproduce")
                    if not 11025 <= len(y) <= 661500 or abs(y).max() < 1e-6:
                        raise ValueError("Invalid audio")
                    path = out / f"{lang}-{speaker}-{index}-{seed}.wav"
                    sf.write(
                        path, y / np.max(np.abs(y)) * 0.95, 22050, subtype="PCM_16"
                    )
                    takes.append(
                        {
                            "seed": seed,
                            "file": path.name,
                            "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                        }
                    )
                if len({r["sha256"] for r in takes}) != len(SEEDS):
                    raise ValueError("Seed did not change the audio")
                groups.append({"control": control, "takes": takes})
                print(lang, speaker, index, flush=True)
    (out / "groups.json").write_text(json.dumps(groups, ensure_ascii=False))


if __name__ == "__main__":
    generate(*map(Path, sys.argv[1:]))
