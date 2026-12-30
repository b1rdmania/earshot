# Can Earshot-1 judge speech in another language?

Earshot-1 accepts audio without a language setting or transcript. A score alone cannot show whether the words, tones or accent are correct. The two tests below used the frozen English-trained LJS head. Neither dataset was used for training, threshold selection or calibration.

## Taiwan Mandarin · listener preference

The [FunAudioLLM test](https://huggingface.co/datasets/FunAudioLLM/Jev-TTS-Listener-Preference-zh-TW/tree/a9902f43eb568b92144bb176f7ef7a23eb8ff0e5) packages listener votes from [JacobLinCool's arena](https://huggingface.co/datasets/JacobLinCool/zh-tw-tts-arena-votes) and [recordings](https://huggingface.co/datasets/JacobLinCool/zh-tw-tts-comparison) under CC BY 4.0. Listeners compared versions of the same sentence, considering naturalness, pronunciation and overall listening preference. The systems on the two sides always differed.

Two of 100 recordings exceeded the 30-second input limit. Excluding their two pairs and eight tied votes left 64 decisive votes across 24 sentences. The table counts individual votes. Jev picks come from the published four-order results restricted to the same rows.

| Method | Matches |
|---|---:|
| Earshot-1 | 40/64 |
| UTMOS22 | 42/64 |
| Jev-Tiny | 32/64 |
| Jev full | 40/64 |
| Always choose B | 42/64 |

The 95% bootstrap interval for Earshot-1 agreement is 47.5–75.7%, resampling sentences 5,000 times. The paired difference versus UTMOS spans −20.4 to +14.8 percentage points. The sample gives little evidence that the listener generalizes. Always choosing B is an order-bias check, not a recommended policy.

## Spanish · naturalness

We evaluated all 408 recordings from five voices in the official [Spanish test split](https://huggingface.co/datasets/asosawelford/es-TTS-subjective-naturalness/tree/62da90783a4f00aae19b2f17d8f6eeb49fefd52f). See Alejandro Sosa Welford and Leonardo Pepino, [A Dataset for Automatic Assessment of TTS Quality in Spanish](https://arxiv.org/abs/2507.01805), Interspeech 2025. The authors report most samples received a single rating, which makes individual labels noisy.

| Pearson correlation with human ratings | All recordings | After removing each voice's mean |
|---|---:|---:|
| Earshot-1 | 0.434 | 0.032 |
| UTMOS22 | 0.549 | 0.089 |

We subtract the per-voice mean separately for human ratings and model scores, then pool the residuals. Individual Earshot-1 correlations range from −0.091 to 0.123. The pooled association is largely between voices. This test includes different sentences, so it cannot establish performance on repeated takes of one line.

**Agent policy** Keep results advisory. Do not pick retries, reject a voice or judge pronunciation based on these scores. The missing test is blinded listener preference between independent generations of the same script, voice and system.

## Reproduce on Apple silicon

Use the [DCN bundle](dcn.md), [local head](earshot1.md) and an existing UTMOS installation. Use separate environments for parsing (Python 3.12 with PyArrow 27.0.0), Earshot with speech dependencies, and DCN. Run from the repository root. The preparation step verifies both Parquet hashes. Keep the files local.

```sh
set -eu
B="$HOME/earshot-dcn"
mkdir -p local/arena local/es
curl -fL https://huggingface.co/datasets/FunAudioLLM/Jev-TTS-Listener-Preference-zh-TW/resolve/a9902f43eb568b92144bb176f7ef7a23eb8ff0e5/data/test.parquet -o local/arena/tw.parquet
curl -fL https://huggingface.co/datasets/asosawelford/es-TTS-subjective-naturalness/resolve/62da90783a4f00aae19b2f17d8f6eeb49fefd52f/data/test-00000-of-00001.parquet -o local/es/es.parquet
uv venv --python 3.12 local/arena/parser
uv pip install --python local/arena/parser/bin/python --only-binary :all: pyarrow==27.0.0
local/arena/parser/bin/python tools/prepare_transfer.py tw local/arena
local/arena/parser/bin/python tools/prepare_transfer.py es local/es
export PYTHONPATH="$PWD" HF_HUB_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1
policy='(version 1)(allow default)(deny network*)'
for folder in local/arena local/es; do
  /usr/bin/sandbox-exec -p "$policy" "$B/dcn/bin/python" -B tools/run_transfer.py "$folder" earshot1 "$B" > "$folder/earshot1.json"
  /usr/bin/sandbox-exec -p "$policy" .venv/bin/python -B tools/run_transfer.py "$folder" utmos local/models > "$folder/utmos.json"
done
.venv/bin/python tools/score_transfer.py tw local/arena
.venv/bin/python tools/score_transfer.py es local/es earshot1
.venv/bin/python tools/score_transfer.py es local/es utmos
```
