"""Earshot-1 experimental naturalness head on the frozen DCN audio encoder."""


def embedding(listener, y):
    import torch

    with torch.inference_mode():
        audio = listener.processor.feature_extractor(
            [y], sampling_rate=16000, return_tensors="pt"
        )
        frames = (
            listener.model.model.audio_tower(
                input_features=audio["input_features"].to(
                    listener.device, dtype=listener.model.dtype
                ),
                input_features_mask=audio["attention_mask"].to(listener.device),
            )
            .last_hidden_state.float()
            .reshape(-1, 1024)
        )
        return torch.cat([frames.mean(0), frames.std(0, correction=0)]).cpu().numpy()


def load_head(path):
    import numpy as np

    with np.load(path, allow_pickle=False) as data:
        w, b = data["weight"], data["bias"]
        if (
            data["format"].item() != "earshot1-ljs-v1"
            or w.shape != (2048,)
            or b.shape != ()
        ):
            raise ValueError("Expected Earshot-1 LJS v1 weights")
        if not np.isfinite(w).all() or not np.isfinite(b):
            raise ValueError("Nonfinite weights")
        return w, float(b)


def score(head, features):
    import math

    w, b = head
    value = float(features @ w + b)
    if not math.isfinite(value):
        raise ValueError("Nonfinite prediction")
    return value


def run(root, head_path, paths):
    import json
    import sys

    sys.path.insert(0, str(root / "code"))
    from dialog_dcn.audio import load_audio
    from dialog_dcn.hf import HFModel

    head = load_head(head_path)
    listener = HFModel(str(root / "model"), device="mps")
    rows = []
    for path in paths:
        y = load_audio(path)
        if not 16000 <= len(y) <= 480000 or not y.any():
            raise ValueError("Expected 1 to 30 seconds of nonsilent speech")
        rows.append(
            {"path": str(path), "naturalness": score(head, embedding(listener, y))}
        )
    print(
        json.dumps(
            {"model": "earshot1-ljs-v1", "advisory": True, "takes": rows},
            allow_nan=False,
        )
    )


def main():
    import argparse
    import os
    import sys
    from pathlib import Path

    from .dcn import POLICY, verify

    parser = argparse.ArgumentParser(
        description="Experimental naturalness scores for takes of one sentence"
    )
    parser.add_argument("--dcn", type=Path, required=True)
    parser.add_argument("--head", type=Path, required=True)
    parser.add_argument("takes", type=Path, nargs="+")
    args = parser.parse_args()
    root = args.dcn.resolve()
    python = root / "dcn/bin/python"
    sandbox = "/usr/bin/sandbox-exec"
    if sys.platform != "darwin" or not Path(sandbox).is_file() or not python.is_file():
        parser.error("Requires macOS and a trusted local DCN bundle")
    verify(root)
    os.execve(
        sandbox,
        [
            sandbox,
            "-p",
            POLICY,
            str(python),
            "-I",
            "-B",
            str(Path(__file__).resolve()),
            str(root),
            str(args.head),
            *map(str, args.takes),
        ],
        dict(
            os.environ,
            HF_HUB_OFFLINE="1",
            HF_HUB_DISABLE_TELEMETRY="1",
            TOKENIZERS_PARALLELISM="false",
        ),
    )


if __name__ == "__main__":
    if __package__:
        main()
    else:
        import sys
        from pathlib import Path

        sys.path.insert(0, str(Path(__file__).resolve().parent))
        from dcn import require_offline

        require_offline()
        run(Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3:])
