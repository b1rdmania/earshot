"""Opt-in script evidence from an isolated, offline Dialog-DCN-1 worker."""

import hashlib
import json
import math
import os
import subprocess
import sys
from pathlib import Path

CODE = "8ddbe262661352a960d804e97622bae68aba41e8"
REV = "014d2986c9a2f305f92824ab85ba97a83eeb9d03"
SHA = "31badf3e4a7c556b2405282276d54d8fefd4ecedf9e27fb81acff83844611b8d"
ORDERS = (("Yes.", "No."), ("No.", "Yes."))
POLICY = "(version 1)(allow default)(deny network*)"


def questions(script, phrases):
    texts = [script, *phrases]
    if len(phrases) > 12 or any(not t.strip() or "<|" in t or "|>" in t for t in texts):
        raise ValueError("Use up to 12 nonempty phrases and no chat markers")
    script = " ".join(script.split())
    if len(script) > 2000 or any(len(p) > 200 for p in phrases):
        raise ValueError("Use up to 2,000 script characters and 200 per phrase")
    if script[-1] not in ".!?":
        script += "."
    result = [f'Does the speech match this transcript exactly: "{script}"?']
    for phrase in phrases:
        noun = "word" if len(phrase.split()) == 1 else "phrase"
        result.append(f"Was the {noun} {json.dumps(phrase, ensure_ascii=False)} said?")
    return result


def summarize(scores):
    if len(scores) != 2 or any(not math.isfinite(s) or not 0 <= s <= 1 for s in scores):
        raise ValueError("Invalid DCN probabilities")
    answer = "yes" if min(scores) > 0.5 else "no" if max(scores) < 0.5 else "unclear"
    return {
        "answer": answer,
        "yes_probability": sum(scores) / 2,
        "yes_by_order": scores,
    }


def verify(root):
    digest = hashlib.sha256()
    for name in FILES:
        digest.update((root / name).read_bytes())
    if digest.hexdigest() != BUNDLE:
        raise ValueError(
            "DCN source, notices or configuration do not match the pinned revisions"
        )
    with (root / "model/model.safetensors").open("rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != SHA:
            raise ValueError("DCN model checksum mismatch")


def review(root, y, script, phrases):
    prompts = questions(script, phrases)
    if not 0 < len(y) <= 60 * 16000:
        raise ValueError("DCN accepts speech excerpts up to 60 seconds")
    root = root.expanduser().resolve()
    python = root / "dcn/bin/python"
    if sys.platform != "darwin" or not Path("/usr/bin/sandbox-exec").exists():
        raise RuntimeError("DCN requires macOS with MPS and sandbox-exec")
    if not python.is_file():
        raise ValueError("Missing isolated DCN environment. See docs/dcn.md")
    verify(root)
    # Pass the same mono samples as Whisper. Keep text and audio off the command line.
    payload = (
        json.dumps(prompts).encode() + b"\n" + y.astype("<f4", copy=False).tobytes()
    )
    proc = subprocess.run(
        [
            "/usr/bin/sandbox-exec",
            "-p",
            POLICY,
            str(python),
            "-I",
            "-B",
            str(Path(__file__).resolve()),
            str(root),
        ],
        input=payload,
        capture_output=True,
        check=False,
        timeout=300,
        env=dict(
            os.environ,
            HF_HUB_OFFLINE="1",
            HF_HUB_DISABLE_TELEMETRY="1",
            TOKENIZERS_PARALLELISM="false",
        ),
    )
    if proc.returncode:
        raise RuntimeError(
            "Offline DCN failed: "
            + proc.stderr.decode(errors="replace").strip().split("\n")[-1][:300]
        )
    scores = json.loads(proc.stdout)
    if len(scores) != len(prompts):
        raise ValueError("Incomplete DCN reply")
    return {
        "model": "PolyAI/Dialog-DCN-1-1.7B",
        "revision": REV,
        "advisory": True,
        "script": summarize(scores[0]),
        "phrases": [
            dict(phrase=p, **summarize(s))
            for p, s in zip(phrases, scores[1:], strict=True)
        ],
    }


def require_offline():
    import errno
    import socket

    with socket.socket() as sock:
        sock.settimeout(0.5)
        if sock.connect_ex(("192.0.2.1", 443)) not in (errno.EACCES, errno.EPERM):
            raise RuntimeError("DCN network denial not confirmed")


def worker(root):
    require_offline()
    import numpy as np

    sys.path.insert(0, str(root / "code"))
    from dialog_dcn.hf import HFModel, Message, Question

    prompts = json.loads(sys.stdin.buffer.readline())
    y = np.frombuffer(sys.stdin.buffer.read(), dtype="<f4").copy()
    model = HFModel(str(root / "model"), device="mps")
    messages = [Message("user", audio=y)]
    print(
        json.dumps(
            [
                [
                    model.ask(messages, Question(prompt, list(order)))["Yes."]
                    for order in ORDERS
                ]
                for prompt in prompts
            ],
            allow_nan=False,
        )
    )


FILES = [
    "code/LICENSE",
    "code/dialog_dcn/__init__.py",
    "code/dialog_dcn/audio.py",
    "code/dialog_dcn/features.py",
    "code/dialog_dcn/hf.py",
    "code/dialog_dcn/models.py",
    "code/dialog_dcn/prompt.py",
    "model/LICENSE",
    "model/LICENSE-Qwen3-ASR",
    "model/NOTICE",
    "model/config.json",
    "model/processor_config.json",
    "model/generation_config.json",
    "model/chat_template.jinja",
    "model/tokenizer.json",
    "model/tokenizer_config.json",
]
BUNDLE = "44834e663b67d8e5f568f787fd0a836af9c07680e38cc3ce499d700121d37d7a"
if __name__ == "__main__":
    worker(Path(sys.argv[1]))
