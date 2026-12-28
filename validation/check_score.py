"""Match upstream question ID 'waves' for the published 0–2 Score example."""

from earshot.assets import ROOT
from earshot.core import engine

model = engine()
original = model.tokenizer


class FixtureID:
    def encode(self, s):
        return original.encode(s.replace('"questions":{"q1":', '"questions":{"waves":'))


def score():
    result = model(
        ROOT / "waves16.wav",
        "How prominent are the sea waves in audio_0?",
        ["absent", "in the background", "in the foreground"],
        ordinal=True,
    )
    return sum(i * r["score"] for i, r in enumerate(result))


print("Default q1", score())
model.tokenizer = FixtureID()
output = score()
print("Official waves", output, "Expected 1.3620")
assert abs(output - 1.3620) < 0.001
