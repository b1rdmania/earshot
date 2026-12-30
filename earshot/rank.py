"""Offline comparison of same-voice readings. Bundled models are for non-commercial research."""

import hashlib
from pathlib import Path

from .earshot2 import compare, load_weights

BUNDLED = {
    "naturalness": (
        "somos",
        "f107d49317a1e8231e90f892089fce55dc85317d04f3063a41c5941a98c661db",
    ),
    "seed-study": (
        "somos-residual",
        "7f85369adc4ba6093e93ea03ef994d9564ceb02d2439d32cd35f6c00490f2389",
    ),
}


def bundled(name):
    _task, expected = BUNDLED[name]
    path = Path(__file__).with_name("weights") / (name + ".npz")
    if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
        raise ValueError(f"Checksum mismatch for {name}. Reinstall Earshot.")
    return path


def rank(paths, *, weights=None):
    """Return a relative ranking. Only compare the same voice and words."""
    if len(paths) < 2:
        raise ValueError("Supply at least two recordings of the same line")
    if weights is None:
        weights = bundled("naturalness")
    model = load_weights(weights, tasks=("somos", "listener"))
    return compare(paths, model)


def summary(result):
    pick = result["preference"]
    lines = [
        "Recommended: " + pick
        if pick
        else "Too close to call. Listen to both top takes.",
        f"Score gap: {result['gap']:.3f} (advisory)",
    ]
    for i, item in enumerate(result["ranking"], 1):
        lines.append(f"{i}. {item['path']} ({item['relative_score']:+.3f})")
    return "\n".join(lines)
