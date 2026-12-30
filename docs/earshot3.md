# Earshot-3 · controlled seed comparisons

**Experimental.** The question is whether an agent can pick a better retry when voice, words, checkpoint, synthesis settings and processing stay fixed. The current candidate has no measured accuracy on seed-only human preferences. Keep the Earshot-2 scorers available and never retry or reject based on this candidate alone.

## Data audit

I could not verify a public collection of listener judgments with all those controls and distinct recorded seeds.

| Source | Why it falls short |
|---|---|
| [SOMOS](https://doi.org/10.5281/zenodo.7378801) | Same speaker and text. Every system ID within a line is distinct, even when base model IDs match. |
| [Datapoint TTS preferences](https://huggingface.co/datasets/datapointai/tts-human-preferences-large/blob/main/README.md) | Changes the model, settings or voice. |
| [SpeakBench](https://huggingface.co/datasets/potsawee/speakbench-v1-labelled-508) | Human preferences and model IDs, without the voice, settings and seed record needed to confirm a match. |
| [LAION RealSpeech](https://huggingface.co/datasets/laion/tts-realspeech-dpo-en-de) | Constructed negative examples, not listener votes on two seeds. |
| [Boubou's method](https://runboubou.com/blog/tts-post-training/) | A close generation protocol. I could not verify an accessible human-labelled seed manifest. |

## Candidate and results

Train only on the 1,600 existing SOMOS training sentences. Subtract the training-only mean for each system from each rating. Compare residuals only within the same sentence and base model, excluding singleton groups. Fit the shared Earshot-2 network to these centered targets. This tests whether the scorer can ignore a setting's usual advantage. The 400 evaluation sentences were previously used for Earshot-2 research.

| Same-base proxy | Candidate | Earshot-2 |
|---|---:|---:|
| Raw human mean, 4,981 decisive pairs | 2,745 (55.1%) | 3,147 (63.2%) |
| Relative to system average, 5,068 pairs | 2,664 (52.6%) | 2,762 (54.5%) |

The candidate trails by 8.1 percentage points on raw listener means (paired sentence bootstrap 95% interval −10.3 to −5.8). It also failed to improve residual ranking. These are proxy results. Neither is an estimate for repeated seeds.

## Automated pilot

Run from the checkout on macOS with the speech environment and eSpeak NG. The generator fetches pinned ONNX models and configs into a temporary directory, verifies every SHA-256, renders under network denial and removes the downloads on exit. No training clips are needed to render. The study uses original short prompts and [Piper voices](https://huggingface.co/rhasspy/piper-voices/tree/b35e8d70c72a6e090b48d2886a80bce91d8a9593) with eSpeak NG 1.52.0 and ONNX Runtime 1.32.0. Preserve the upstream model cards and source terms. English uses LJSpeech, German uses Thorsten, and Spanish uses both speakers from [Sharvard](https://doi.org/10.3109/14992027.2014.907507) under [CC BY 3.0](https://creativecommons.org/licenses/by/3.0/).

```sh
sh tools/v3/pilot.sh local/v3/pilot
```

This creates 16 fixed groups, three seeds each (17, 483, 2069). Each seed is rendered twice in fresh single-threaded sessions and must match sample for sample. Distinct seeds must yield distinct waveforms. The same peak-normalization rule applies to all takes. Generation saves the actual input IDs, model and config hashes, speaker, runtime, scales and audio checksums in `groups.json`. The audit verifies that manifest and WAVs. Outside data requires trustworthy provenance for the declared controls.

The pilot contains 48 pairings across 12 offline HTML packs. Each pack has four comparisons with randomly shuffled order and sides. Open a pack locally, listen to both sides, then choose A, B or no preference. Download the anonymous ballot. No answers leave the browser automatically.

```sh
export PYTHONPATH="$PWD" HF_HUB_OFFLINE=1
P=local/v3/pilot
.venv/bin/python -m earshot.earshot3 prepare "$P"
.venv/bin/python -m earshot.earshot3 score "$P" \
  --inbox "$HOME/Downloads" > local/v3/report.json
```

Scoring uses both bundled checkpoints by default. Use `--weights` to override them. Scoring can run before votes arrive. Save the prediction report before collecting answers. Re-run with unchanged checkpoints after downloads. Each report is rebuilt from the provided ballot files. The reader filters matching filenames, verifies pair membership and rejects repeated session IDs or incomplete ballots. It cannot establish listener identity, so use trusted responses. Ties are counted separately and agreement stays null without decisive votes. The queue prioritizes least-rated packs, then model disagreements. An early subset is deliberately biased. Finish a balanced panel before making performance claims. Reserve fresh scripts and voices for testing any subsequent training.

## Rebuild the candidate and check scripts

Use [the SOMOS feature cache](synthetic-takes.md) and [the offline training environment](earshot2.md). Run sequentially. Whisper is optional. Script matches normalize the one numeral used in these prompts. They are advisory and never become preference labels.

```sh
export PYTHONPATH="$PWD" HF_HUB_OFFLINE=1
policy='(version 1)(allow default)(deny network*)'
mkdir -p local/v3
/usr/bin/sandbox-exec -p "$policy" "$HOME/earshot-dcn/dcn/bin/python" tools/v3/train.py local/v2/tts local/v3/earshot3.npz
.venv/bin/python tools/v3/evaluate.py local/v2/tts local/v3/earshot3.npz
/usr/bin/sandbox-exec -p "$policy" .venv/bin/python tools/v3/check_scripts.py local/v3/pilot > local/v3/words.json
```

Source remains MIT. The candidate is non-commercial research under the SOMOS terms. Cite Maniati et al., [SOMOS](https://doi.org/10.21437/Interspeech.2022-10922), Interspeech 2022. The [bundled weights](../earshot/weights/README.md) contain no pilot recordings, votes or private materials.
