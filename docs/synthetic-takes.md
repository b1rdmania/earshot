# Earshot-2 · synthetic takes

For **non-commercial research**, compare two or more synthetic readings of one line in the same voice. Both SOMOS scorers ship with Earshot. The rank command uses the better-performing naturalness scorer. [The multilingual weights](earshot2.md) judge processing of a single recorded performance.

```sh
earshot rank take1.wav take2.wav take3.wav
```

The command returns a relative ranking. It leaves `preference` null when the top two scores are less than 0.25 apart. A non-null result is a suggestion. Verify the script and listen for pronunciation errors independently. The input voice, text and settings are not checked by this model.

See the [Earshot-3 seed experiment](earshot3.md) for controlled retries.

## What we held out

[SOMOS](https://doi.org/10.5281/zenodo.7378801) contains ten synthetic readings per English sentence in a single voice. Each system ID describes a synthesis variant. Each model ID identifies one of five base models. There are pairs from the same base model with different settings, but no pair with the same sentence and identical system ID.

SOMOS's official split shares sentences between partitions. To test on entirely unseen lines we pooled the clean mean ratings, removed the natural recordings and sorted sentence IDs by SHA-256. We held out the first 400 complete groups (4,000 recordings), then trained on the remaining 1,600 (16,000 recordings). Audio hashes and sentence IDs are disjoint. Systems and raters can recur. This is a new split and cannot be compared directly with official SOMOS leaderboard results.

The neural network, input features, training schedule and gap rule are the same as in the multilingual study. The two checkpoints have independent weights. The network never sees the system ID. The system-average baseline looks up each variant's mean rating on the training set without listening.

## Results

The clean training means represent 170,606 listener judgments. The test means represent 42,914. Rankings compare each pair within a sentence. We exclude exact human ties from agreement.

| Test | Earshot-2 | Historical variant mean |
|---|---:|---:|
| All non-tied pairs | 11,713 / 17,740 (66.0%) | 68.4% |
| Same base model | 3,147 / 4,981 (63.2%) | 64.2% |
| Same base, historical means less than 0.1 apart | 875 / 1,579 (55.4%) | 50.8% |

The last row is exploratory. We chose that comparison after seeing the overall result. The 95% paired interval on the same-base-model difference spans −2.9 to +0.9 percentage points, resampling whole sentences 5,000 times. Earshot-2 has no clear edge over known setting history.

For same-base pairs, a minimum predicted gap of 0.25 yielded 1,786 correct calls out of 2,467 (72.4%), covering 49.5% of decisive pairs. The rule also called a winner on 37 of 87 human ties. These statistics apply to two takes. With ten takes per line, always choosing the model's highest score yielded a mean human rating of 3.51 out of 5. Random selection averaged 3.22, the setting-history shortcut 3.55, and the human-rated best 3.96.

For a matched baseline we ran the first 20 held-out sentences (200 recordings). Earshot-2 agreed on 583/883 decisive pairs, Earshot-1 on 520/883, and UTMOS22 on 553/883. The paired 95% advantage over UTMOS spans −1.1 to +8.0 percentage points. This small subset cannot establish superiority.

On independent speech, Taiwan Mandarin preference agreement was 33/64. Spanish correlation after centering scores and ratings within each voice was −0.017. Do not use the English synthetic head as a multilingual naturalness gate. The nine-language result in the companion study concerns audio treatments only.

## Reproduce

Use the [Earshot-2 environments](earshot2.md#reproduce-the-multilingual-run). Obtain the unmodified `somos.zip` from the linked dataset in `local/v2/`. The preparation script checks the file digest, uses audio bytes and ratings only, and does not execute archive code.

```sh
set -eu
B="$HOME/earshot-dcn"
R=local/v2/tts
export PYTHONPATH="$PWD" HF_HUB_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1
.venv/bin/python tools/v2/somos.py local/v2
.venv/bin/python tools/v2/features.py "$R"
policy='(version 1)(allow default)(deny network*)'
/usr/bin/sandbox-exec -p "$policy" "$B/dcn/bin/python" tools/v2/train.py "$R" somos
D="$R/baseline"
/usr/bin/sandbox-exec -p "$policy" "$B/dcn/bin/python" tools/run_transfer.py "$D" earshot1 "$B" local/earshot1/earshot1.npz > "$D/earshot1.json"
/usr/bin/sandbox-exec -p "$policy" .venv/bin/python tools/run_transfer.py "$D" utmos local/models > "$D/utmos.json"
.venv/bin/python tools/v2/evaluate.py "$R" somos
```

For transfer checks on the [independent Spanish and Mandarin panels](transfer.md), use the prepared directories and substitute `earshot2 "$R/earshot2.npz"` for the UTMOS arguments to the runner. Write `earshot2.json` in each folder and pass `earshot2` as the final argument to each transfer scoring command.

## Credit and use

Georgia Maniati et al., [SOMOS: The Samsung Open MOS Dataset for the Evaluation of Neural Text-to-Speech Synthesis](https://doi.org/10.21437/Interspeech.2022-10922), Interspeech 2022, pp. 2388–2392. Respect the archive's non-commercial research terms and CC BY-NC-SA 4.0 attribution and sharing conditions. The head is for non-commercial research under those terms. Source code remains MIT. See the [weight licences and checksums](../earshot/weights/README.md).

## Train a replacement without SOMOS

Use recordings and ratings cleared for your use. Give each group a unique ID for one script, voice, model and set of settings. Vary only the seed. Reserve separate scripts and voices for evaluation before building the training CSV. Record the mean listener score from 1 to 5 for each 16 kHz mono take. Paths are relative to the CSV.

```csv
group,path,rating
line-1,a.wav,3.5
line-1,b.wav,4.1
```

This example illustrates the format. Two clips cannot establish reliable rankings. The trainer starts with random weights and never reads either bundled model. Use a separate training environment with NumPy, SoundFile and CPU PyTorch. On macOS run from the checkout with network access blocked.

```sh
export PYTHONPATH="$PWD"
/usr/bin/sandbox-exec -p '(version 1)(allow default)(deny network*)' python tools/train_listener.py local/ratings.csv local/custom.npz
earshot rank --weights local/custom.npz take1.wav take2.wav
```

The same 0.25 gap rule applies. Check it on held-out listener ratings before relying on it. Replacing the scorer does not remove bundled files or change their terms.
