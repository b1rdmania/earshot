---
license: cc-by-nc-sa-4.0
language:
- en
tags:
- audio
- speech
- text-to-speech
- speech-quality
- numpy
---

# Earshot · Which voice take sounds more natural?

You generate three reads of a podcast intro. Same voice, same words, slightly different delivery. **Earshot ranks the takes and tells you when the top two are too close to call.**

These two small models run locally on a CPU. Use them for **non-commercial research** with short English clips. The [Earshot toolkit](https://github.com/b1rdmania/earshot) also checks scripts, timing and recording quality. These weights focus on naturalness. A high score can still go to a take that skips a word.

## Quick start

Install with Python 3.11 or newer. Both models are included.

```sh
python -m pip install "earshot-local @ https://github.com/b1rdmania/earshot/releases/download/v3.1.0/earshot_local-3.1.0-py3-none-any.whl"
earshot rank intro-1.wav intro-2.wav intro-3.wav --json
```

Use two or more WAV files of the same line in the same voice, each 0.5–30 seconds long. Earshot converts them to mono at 16 kHz.

| JSON field | How to use it |
|---|---|
| `ranking` | Listen to the highest-ranked take first. Scores are relative to this batch. |
| `gap` | Difference between the top two scores. A larger gap means more separation. It is not a probability. |
| `preference` | Filename of the suggested take, or `null` if the gap is below 0.25. In that case, listen to both. |

## How often did Earshot agree with listeners?

We compared 4,981 pairs of synthetic readings with different average human ratings. Each pair used the same sentence and base model. Generation settings could differ.

| Model | Agreement | Intended use |
|---|---:|---|
| `naturalness.npz` | **63.2%** | Default for `earshot rank`. Shortlist takes for review. |
| `seed-study.npz` | 55.1% | Experimental comparator in [blind listening tests](https://github.com/b1rdmania/earshot/blob/v3.1.0/docs/earshot3.md). |

**Limits.** We tested one English voice. These results do not establish accuracy for other voices, other languages or takes where only the random seed changes. Keep a listener in the loop for final decisions.

[Benchmark details](https://github.com/b1rdmania/earshot/blob/v3.1.0/docs/synthetic-takes.md) · [Training code](https://github.com/b1rdmania/earshot/tree/v3.1.0/tools)

## Download from Hugging Face

Skip this step if you use the bundled models. To verify a standalone copy, install `huggingface_hub` and run this Python example. It downloads the configuration and default weights from the same revision.

```python
import hashlib
import json
from pathlib import Path
from huggingface_hub import snapshot_download

folder = Path(snapshot_download("b1rdmania/earshot", allow_patterns=["config.json", "naturalness.npz"]))
config = json.loads((folder / "config.json").read_text())
name = config["default_weights"]
weights = folder / name
if hashlib.sha256(weights.read_bytes()).hexdigest() != config["sha256"][name]:
    raise ValueError("Weight checksum mismatch")
print(weights)
```

Pass the printed path to `earshot rank intro-1.wav intro-2.wav --weights PATH`.

## Training data and model details

Each NumPy archive contains numeric parameters and a task label. Both networks use 624 acoustic features and two hidden layers of 96 and 32 units. No recordings, scripts or ballots are included. Training used audio features and listener ratings from [SOMOS](https://doi.org/10.5281/zenodo.7378801), one English voice. The data split holds out 400 sentences. The default learns from differences between ten variants per training line. The experiment subtracts each system's usual rating and compares variants within a base model.

| File | Role | SHA-256 |
|---|---|---|
| `naturalness.npz` | Default for ranking takes | `f107d49317a1e8231e90f892089fce55dc85317d04f3063a41c5941a98c661db` |
| `seed-study.npz` | Experimental comparator for blind listening tests | `7f85369adc4ba6093e93ea03ef994d9564ceb02d2439d32cd35f6c00490f2389` |

## Attribution and use

Earshot contributors, 2026. These weights are for non-commercial research under [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/), consistent with the source dataset's stated research-use terms. Credit the authors, note modifications and retain the same terms for shared adaptations. Earshot source code is MIT licensed.

Georgia Maniati et al., [SOMOS: The Samsung Open MOS Dataset for the Evaluation of Neural Text-to-Speech Synthesis](https://doi.org/10.21437/Interspeech.2022-10922), Interspeech 2022, pp. 2388–2392. We excluded natural clips, regrouped by sentence and trained new scoring networks.
