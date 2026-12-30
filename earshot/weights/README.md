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

# Earshot · synthetic speech ranking

Two small offline scoring models for **non-commercial research**. Compare recordings of the same English line in the same voice. The models do not synthesize audio, verify words or identify speakers.

| File | Role | SHA-256 |
|---|---|---|
| `naturalness.npz` | Default for ranking takes | `f107d49317a1e8231e90f892089fce55dc85317d04f3063a41c5941a98c661db` |
| `seed-study.npz` | Experimental comparator for blind listening tests | `7f85369adc4ba6093e93ea03ef994d9564ceb02d2439d32cd35f6c00490f2389` |

## Use

Install [Earshot](https://github.com/b1rdmania/earshot) with Python 3.11 or newer. Both files are included. No model download or training is required.

```sh
python -m pip install "earshot-local @ https://github.com/b1rdmania/earshot/releases/download/v3.1.0/earshot_local-3.1.0-py3-none-any.whl"
earshot rank a.wav b.wav --json
```

To use a separate copy, add `--weights naturalness.npz`. The [blind listening tools](https://github.com/b1rdmania/earshot/blob/v3.1.0/docs/earshot3.md) use both models. Inputs are 0.5–30 seconds per take, downmixed to mono at 16 kHz. The output is a relative ranking within the batch. A gap below 0.25 produces a null preference. The gap is not a probability.

## Training and limits

Each NumPy archive contains numeric parameters and a task label. Both networks use 624 acoustic features and two hidden layers of 96 and 32 units. No recordings, scripts or ballots are included. Training used audio features and listener ratings from [SOMOS](https://doi.org/10.5281/zenodo.7378801), one English voice. The data split holds out 400 sentences. The default learns from differences between ten variants per training line. The experiment subtracts each system's usual rating and compares variants within a base model.

On 4,981 non-tied pairs from the same base model with varying settings, the default agreed with listeners 63.2% of the time and the experimental comparator 55.1%. Neither result establishes accuracy for retries with identical settings and different seeds. Do not use these scores as an automatic publication gate. See [benchmark details](https://github.com/b1rdmania/earshot/blob/v3.1.0/docs/synthetic-takes.md) and [training code](https://github.com/b1rdmania/earshot/tree/v3.1.0/tools).

## Attribution and use

Earshot contributors, 2026. These weights are for non-commercial research under [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/), consistent with the source dataset's stated research-use terms. Credit the authors, note modifications and retain the same terms for shared adaptations. Earshot source code is MIT licensed.

Georgia Maniati et al., [SOMOS: The Samsung Open MOS Dataset for the Evaluation of Neural Text-to-Speech Synthesis](https://doi.org/10.21437/Interspeech.2022-10922), Interspeech 2022, pp. 2388–2392. We excluded natural clips, regrouped by sentence and trained new scoring networks.
