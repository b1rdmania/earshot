"""Earshot-2: compare versions of a single spoken utterance locally."""

MIN_GAP = 0.25


def features(y):
    """Level-normalized spectral dynamics. Input is mono at 16 kHz."""
    import numpy as np

    y = np.asarray(y, dtype=np.float32)
    if y.ndim != 1 or len(y) < 8000 or len(y) > 480000 or not np.isfinite(y).all():
        raise ValueError("Expected 0.5 to 30 seconds of finite mono speech")
    y = y - y.mean()
    peak = float(np.max(np.abs(y)))
    if peak < 1e-7:
        raise ValueError("No audible signal")
    y = y / peak
    frames = np.lib.stride_tricks.sliding_window_view(y, 512)[::240]
    win = np.hanning(512).astype("f")
    mag = np.abs(np.fft.rfft(frames * win, axis=1)[:, 1:]).astype("f")
    power = mag**2
    energy = power.mean(1, keepdims=True)
    power = power / max(float(energy.mean()), 1e-9)
    energy = power.mean(1, keepdims=True)
    edges = np.array(
        [
            0,
            3,
            6,
            9,
            12,
            16,
            20,
            25,
            30,
            36,
            43,
            51,
            60,
            71,
            84,
            99,
            116,
            136,
            159,
            186,
            217,
            256,
        ]
    )
    bands = np.add.reduceat(power, edges[:-1], axis=1) / np.diff(edges).astype("f")
    log = np.log(bands + 1e-8)
    volume = np.log(energy + 1e-8)
    flat = np.log(power + 1e-8).mean(1, keepdims=True) - volume
    crest = np.log(power.max(1, keepdims=True) + 1e-8) - volume
    texture = np.abs(np.diff(np.log(power + 1e-8), axis=1)).mean(1, keepdims=True)
    zcr = np.mean(np.diff(np.signbit(frames), axis=1), axis=1, keepdims=True)
    spectrum = power / (power.sum(1, keepdims=True) + 1e-8)
    centroid = np.sum(spectrum * np.arange(256, dtype="f"), axis=1, keepdims=True)
    data = np.column_stack(
        (log, log - volume, volume, flat, crest, texture, zcr, centroid)
    ).astype("f")
    quant = np.sort(data.T.copy(), axis=1)[
        :, (np.array([0.05, 0.25, 0.5, 0.75, 0.95]) * (len(data) - 1)).astype(int)
    ]
    stats = [data.mean(0), data.std(0), quant.ravel()]
    for lag in (1, 4, 12):
        delta = np.abs(data[lag:] - data[:-lag])
        stats.extend([delta.mean(0), delta.std(0)])
    return np.concatenate(stats)


def predict(weights, x):
    import numpy as np

    h = ((x - weights["center"]) / weights["scale"]).clip(-5, 5)
    for layer in ("a", "b"):
        v = h @ weights[layer] + weights[layer + "_bias"]
        h = v / (1 + np.exp(-v.clip(-80, 80)))
    return (h @ weights["c"]).squeeze(-1)


def load_weights(path, *, tasks=("urgent", "somos")):
    import numpy as np

    shapes = {
        "center": (624,),
        "scale": (624,),
        "a": (624, 96),
        "a_bias": (96,),
        "b": (96, 32),
        "b_bias": (32,),
        "c": (32, 1),
    }
    with np.load(path, allow_pickle=False) as blob:
        weights = {key: blob[key] for key in shapes}
        task = blob["task"].item()
        if task not in tasks:
            raise ValueError("Unknown scoring model")
    for key, value in weights.items():
        if (
            value.shape != shapes[key]
            or value.dtype != np.float32
            or not np.isfinite(value).all()
        ):
            raise ValueError(f"Invalid Earshot-2 weights: {key}")
    if (weights["scale"] <= 0).any():
        raise ValueError("Invalid input scale")
    weights["task"] = task
    return weights


def compare(paths, weights):
    """The caller supplies versions of the same spoken line."""
    import numpy as np

    from .specialists import audio

    if len(paths) < 2:
        raise ValueError("Supply two or more versions of the same line")
    values = predict(weights, np.stack([features(audio(path)) for path in paths]))
    if not np.isfinite(values).all():
        raise ValueError("Invalid prediction")
    order = np.argsort(-values, kind="stable")
    gap = float(values[order[0]] - values[order[1]])
    task = weights["task"]
    return {
        "model": "custom-listener" if task == "listener" else f"earshot2-{task}-v1",
        "task": "same_recording_quality"
        if task == "urgent"
        else "same_voice_synthetic_naturalness",
        "advisory": True,
        "gap": gap,
        "preference": str(paths[order[0]]) if gap >= MIN_GAP else None,
        "ranking": [
            {"path": str(paths[i]), "relative_score": float(values[i] - values.mean())}
            for i in order
        ],
    }


def main():
    import argparse
    import json
    from pathlib import Path

    parser = argparse.ArgumentParser(
        description="Compare treatments or synthetic takes of the same line with the corresponding weights. Scores are advisory."
    )
    parser.add_argument("--weights", required=True, type=Path)
    parser.add_argument("clips", nargs="+", type=Path)
    args = parser.parse_args()
    try:
        result = compare(args.clips, load_weights(args.weights))
    except (ValueError, OSError, KeyError, RuntimeError) as exc:
        parser.error(str(exc))
    print(json.dumps(result, allow_nan=False))


if __name__ == "__main__":
    main()
