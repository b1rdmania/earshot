"""Run from the checkout after earshot setup. No private audio required."""

import platform
import statistics
import time
from importlib.metadata import version

from earshot import inspect_audio, listen
from earshot.assets import ROOT

clip = ROOT / "waves16.wav"
question = "Which sound is most prominent in audio_0?"
print(
    platform.machine(),
    platform.mac_ver()[0],
    platform.python_version(),
    version("mlx"),
    flush=True,
)


def predict(order="fixed"):
    return listen(clip, question, ["sea waves", "dog"], order=order)


def measure(task, n):
    times = []
    for _ in range(n):
        start = time.perf_counter()
        result = task()
        times.append(1000 * (time.perf_counter() - start))
    print(
        n,
        "median ms",
        round(statistics.median(times), 1),
        "range",
        round(min(times), 1),
        round(max(times), 1),
        flush=True,
    )
    return result


print("First prediction including load and checksums")
print(measure(predict, 1).probabilities, flush=True)
print("Signal measurements")
measure(lambda: inspect_audio(clip), 15)
print("Warm single order")
measure(predict, 10)
print("Warm balanced, two orders")
measure(lambda: predict("balanced"), 10)
