# Earshot

[![Tests](https://github.com/b1rdmania/earshot/actions/workflows/test.yml/badge.svg)](https://github.com/b1rdmania/earshot/actions/workflows/test.yml)
[![Release](https://img.shields.io/github/v/release/b1rdmania/earshot)](https://github.com/b1rdmania/earshot/releases/latest)
[![Code licence](https://img.shields.io/badge/code-MIT-18775b)](LICENSE)

**Test voiceovers before your agent ships them.** Check a voiceover against its script, catch stereo that vanishes in mono, or compare a new take with an approved recording. Earshot runs locally and returns timestamped JSON and a build exit code.

[Agent guide](docs/evaluate.md) · [Reliability results](validation/README.md) · [Jev study](validation/jev.md) · [Earshot-1 experiment](docs/earshot1.md) · [Earshot-2 synthetic takes](docs/synthetic-takes.md) · [Multilingual audio quality](docs/earshot2.md)

```sh
python3 -m earshot evaluate voice.wav --seconds 1 --fail-on mono_null mono_loss
```

This check needs only Python 3.11+. Add transcription and voice checks separately. Studio is optional.

![Earshot Studio showing the waveform and six-order results for a sea-wave recording](docs/studio.png)

[Quick demo](#try-it-in-30-seconds) · [Agent checks](#automate-the-check) · [Signal checks](docs/guide.md#signal-checks) · [Speech](docs/guide.md#make-a-blind-test) · [Full guide](docs/guide.md)

## Try it in 30 seconds

The demo needs Python 3.11+ and no model, audio download or API key.

```sh
git clone https://github.com/b1rdmania/earshot.git
cd earshot
python3 -m examples.demo
```

It creates a two-second stereo test signal and flips the polarity of the right channel halfway through. Both sections have the same peak level. The second disappears in mono.

```text
0.0–1.0 s  -12.04 dBFS  ok
1.0–2.0 s  -12.04 dBFS  mono_null
```

Run `python3 -m earshot studio` to inspect your own clips in a local browser. Drop in a file and choose **Analyze clips**. Studio measures the decoded mono signal. Use the CLI for stereo checks on the original file.

## Automate the check

Run this after each export. Earshot reads the whole WAV in windows and prints JSON with timestamps. Choose which findings should stop the build.

```sh
python3 -m earshot mix voice.wav --seconds 1 --fail-on mono_null mono_loss
```

**Exit codes** · 0 means the check ran without a blocking finding. 1 means a selected check failed. 2 means Earshot could not evaluate the input. An agent should report the failed windows and preserve the original audio.

For speech, compare a new render with an approved baseline. After [setting up Jev-Tiny](docs/guide.md#enable-the-optional-model), put `pack.wav` and `back.wav` in each directory.

```sh
earshot compare baseline candidate --suite intelligibility --pairs pack/back \
  --tolerance 0.05 --fail-on-regression --json
```

Earshot checks every ordering of the two words and “unclear”. If the mean probability of the intended word drops by more than five percentage points on either clip, the command returns 1. The JSON includes both scores and whether each answer held across all six orders.

For longer voiceovers, a dropped line can hide inside a low overall word error rate. With the [speech extra and Whisper](docs/evaluate.md#optional-evaluators), check the approved script and protect important phrases.

```sh
earshot evaluate voice.wav --script approved.txt --max-wer 0.10 \
  --max-missing-words 2 --require-phrase "terms apply"
```

On Apple silicon, [add an offline DCN second opinion](docs/dcn.md) for script matches and phrase presence. Its answers are advisory.

[Read the script policy](docs/evaluate.md#catch-a-dropped-line) before enabling automatic retries.

## Check speech with Jev

With the optional model, ask about pitch, emphasis or pronunciation. You can also supply your own question and choices.

```python
import earshot

result = earshot.listen("excerpt.wav", suite="prosody")
print(result.probabilities, result.stable)
```

Use a 16 kHz mono PCM16 WAV up to 60 seconds for the model. [Stream longer recordings](docs/guide.md#signal-checks) in windows. Treat model labels as suggestions. For critical decisions, replay the flagged clips or [run a blind test](docs/guide.md#make-a-blind-test).

## Performance

On an Apple M3 with 24 GB RAM, using the [five-second sea-wave example](notices/AUDIO_CREDITS.md), the first prediction took **3.06 s** including model loading and checksum verification.

| Warm call | Median | Runs |
|---|---:|---:|
| Signal measurements | 21.9 ms | 15 |
| Jev, one answer order | 185.6 ms | 10 |
| Jev, both answer orders | 417.6 ms | 10 |

[Reproduce the benchmark](examples/benchmark.py) with `python -m examples.benchmark` after setup. Measurements used Python 3.13.17 and MLX 0.33.0, repeating the same clip with cached audio features. New recordings require encoding.

## Privacy and licensing

Audio stays on your machine. Blind-test HTML embeds recordings, so share it deliberately. The [MIT code](LICENSE) supports signal checks and blind tests without a model. Optional Jev inference needs Apple Silicon and Metal. The [weights](notices/LICENSE) have separate **CC BY-NC-SA 4.0** terms restricting commercial use.

[Credits and upstream projects](docs/guide.md#credits) · [Releases](https://github.com/b1rdmania/earshot/releases)
