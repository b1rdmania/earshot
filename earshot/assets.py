"""Only the three inference assets and the official waves fixture."""

from hashlib import file_digest
from pathlib import Path
import os
import subprocess

REV = "9d1c31040040095f59c4dd2d9c2b05c1be824ef6"
ROOT = Path(os.environ.get("EARSHOT_MODEL_DIR", "local/tiny")).expanduser().resolve()
BASE = f"https://huggingface.co/FunAudioLLM/Qwen-Audio-3.1-Jev-Tiny/resolve/{REV}/"
FILES = {
    "mel_filters.npz": "7450ae70723a5ef9d341e3cee628c7cb0177f36ce42c44b7ed2bf3325f0f6d4c",
    "tokenizer.json": "d9f50ddc4e4b0dc458598306ceb6964dd005183bfefdb8ebdae58564267b84a0",
    "5-200461-A-11.wav": "f66d4da342b3ae9096593084915f57d2763bd5e90ff28fbb7c60a446d6c76a6f",
    "part-00001.safetensors": "72fbe9eac8c61e70bbb814a6cce835de8ce0e4f0a2b98d03f414bd2166f17560",
}


def verify(download=False):
    for name, expected in FILES.items():
        dst = ROOT / name
        src = dst
        if download and not dst.exists():
            ROOT.mkdir(parents=True, exist_ok=True)
            src = dst.with_suffix(".partial")
            subprocess.run(
                [
                    "curl",
                    "--proto",
                    "=https",
                    "-fsSL",
                    "--retry",
                    "2",
                    "-o",
                    str(src),
                    BASE + name,
                ],
                check=True,
            )
        with src.open("rb") as f:
            if file_digest(f, "sha256").hexdigest() != expected:
                raise ValueError(f"Unexpected checksum for {name}")
        if src != dst:
            src.replace(dst)


if __name__ == "__main__":
    verify(download=True)
