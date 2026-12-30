# Earshot-2 · ranking versions of the same recording

For different synthetic performances of one script, use the [same-voice take comparison](synthetic-takes.md) instead.

Which treatment sounds better when the voice, words and performance stay fixed? This experiment compares enhancements of one recording. It cannot verify pronunciation, decide whether a cloned voice matches its reference, or certify a new performance.

## Local use

The 253 KiB scoring model runs on CPU with NumPy, SoundFile and soxr. It needs no DCN, Jev, PyTorch or network connection for inference. Supply 2 or more versions, each 0.5 to 30 seconds long. Matching the source is the caller's responsibility.

```sh
python -m earshot.earshot2 --weights local/v2/earshot2.npz original.wav denoised.wav
```

Read `preference` first. A null result means the top two scores were less than 0.25 apart. Scores are relative to the supplied versions and cannot be compared between runs with different inputs. A gap is neither a probability nor a calibrated quality score. This experimental command never triggers a retry.

## Training

We used the human ratings in [URGENT 2024](https://huggingface.co/datasets/urgent-challenge/urgent2024-sqa) and [URGENT 2025](https://huggingface.co/datasets/urgent-challenge/urgent2025-sqa), 242,400 judgments on 30,300 entries (29,502 distinct audio files). There are 300 groups of 23 and 900 groups of 26. The 2025 groups cover English, Spanish, German, Chinese, French and Japanese. The 2024 release lacks per-record language tags. These are prior challenge test sets used as research training data, so this checkpoint cannot be evaluated on those challenges.

The model sees only audio. It receives 624 statistics of level-normalized frequency bands, spectral texture and changes across frames. Two hidden layers of 96 and 32 units share weights across takes. The loss subtracts each utterance's mean from predictions and ratings before comparing them. A model that identifies a speaker and assigns their usual score earns no advantage within a group. Neither system identity nor machine-generated MOS is an input.

## Independent comparison

[URGENT 2026](https://huggingface.co/datasets/urgent-challenge/urgent2026-sqa) supplies 101,106 individual comparison ratings on 12,600 pairs. Six systems processed each of 840 utterances. We reserved the whole year, checked exact audio hashes and screened normalized text where available. This does not establish that every speaker was unseen. A positive mean favors A. We count a zero as a listener tie and show those separately.

| Test | Agreement |
|---|---:|
| All non-tied pairs | 6,886 / 11,383 (60.5%) |
| Strong listener preference, absolute mean at least 1 on the −3 to 3 scale | 1,084 / 1,308 (82.9%) |
| Predicted gap at least 0.25, non-tied pairs | 3,138 / 4,221 (74.3%) |
| Always A | 5,884 / 11,383 (51.7%) |

The preset gap covers 37.1% of non-tied pairs. It also calls a winner on 332 of 1,217 listener ties. Agreement for all non-tied pairs has a 95% interval of 59.3–61.7%, resampling entire utterances 5,000 times. The strong-listener subset uses human judgments unavailable at inference.

| Language | Correct / non-tied | Agreement |
|---|---:|---:|
| Arabic | 621 / 1,084 | 57.3% |
| Chinese | 1,001 / 1,563 | 64.0% |
| English | 1,257 / 2,193 | 57.3% |
| French | 708 / 1,120 | 63.2% |
| German | 601 / 1,055 | 57.0% |
| Hindi | 631 / 1,080 | 58.4% |
| Italian | 808 / 1,127 | 71.7% |
| Japanese | 658 / 1,085 | 60.6% |
| Korean | 601 / 1,076 | 55.9% |

We also selected six utterances per language in ascending SHA-256 order of source ID, independent of ratings. On the same 732 non-tied pairs, Earshot-2 scored 441 (60.2%), Earshot-1 scored 331 (45.2%) and UTMOS22 scored 458 (62.6%). Paired 95% bootstrap intervals for the differences were +8.6 to +21.5 percentage points versus Earshot-1 and −8.1 to +3.9 versus UTMOS. Earshot-1 was trained for synthetic naturalness. The comparison here measures transfer to speech enhancement.

## Terms and credit

Research only. Code is MIT. Our experimental weights are intended for non-commercial use under CC BY-NC-SA 4.0. The 2024 and 2025 dataset cards specify CC BY-NC-SA 4.0 and list underlying source terms. The evaluation-only 2026 data is CC BY 4.0. Keep all upstream attribution and review the individual source terms before redistribution. No audio, labels or weights are bundled.

Credit the URGENT Challenge teams, including Zhang et al. (2024), Wang et al. on multi-metric supervision, Sach et al. on P.808 multilingual listening tests, and Li et al. (ICASSP 2026). See the linked dataset cards for full citations and source acknowledgements.

## Reproduce the multilingual run

Use the repository root and a fresh local output directory. Set up the [isolated DCN environment](dcn.md) for PyTorch and the optional Earshot-1 comparison, the [speech environment](evaluate.md) for audio, and the PyArrow parser from [the transfer study](transfer.md). Only fetch needs networking. Allow roughly 17 GB for shards, deduplicated audio and cached features. The pinned model run used NumPy 2.5.5, SoundFile 0.14.0 and soxr 1.2.0 for preprocessing, PyArrow 27.0.0 for parsing, and CPU PyTorch 2.16.0 for training.

```sh
set -eu
R=local/v2
B="$HOME/earshot-dcn"
P=local/arena/parser/bin/python
export PYTHONPATH="$PWD"
"$P" tools/v2/fetch.py "$R"
"$P" tools/v2/unpack.py "$R"
.venv/bin/python tools/v2/features.py "$R"
.venv/bin/python tools/v2/data.py "$R"
policy='(version 1)(allow default)(deny network*)'
export HF_HUB_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1
/usr/bin/sandbox-exec -p "$policy" "$B/dcn/bin/python" tools/v2/train.py "$R"
D="$R/baseline"
/usr/bin/sandbox-exec -p "$policy" "$B/dcn/bin/python" tools/run_transfer.py "$D" earshot1 "$B" local/earshot1/earshot1.npz > "$D/earshot1.json"
/usr/bin/sandbox-exec -p "$policy" .venv/bin/python tools/run_transfer.py "$D" utmos local/models > "$D/utmos.json"
.venv/bin/python tools/v2/evaluate.py "$R"
```
