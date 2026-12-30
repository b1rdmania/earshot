# Earshot

[![Tests](https://github.com/b1rdmania/earshot/actions/workflows/test.yml/badge.svg)](https://github.com/b1rdmania/earshot/actions/workflows/test.yml)
[![Code licence](https://img.shields.io/badge/code-MIT-18775b)](LICENSE)

**Earshot is a local quality checker for generated speech.** Run it between generating a voiceover and publishing it. It compares the recording with your script, flags audio problems and returns JSON that an agent or build script can act on.

Suppose a voice generator drops “terms apply” from a 90-second ad. The overall word error rate could still look excellent. With Earshot, you can require that phrase, flag the missing words and send the affected line back for another take.

Earshot works with WAV exports from any generator. You decide which failures should block a render. Your pipeline handles regeneration.

[Quick start](#quick-start) · [Agent guide](docs/evaluate.md) · [Reliability tests](validation/README.md) · [Comparing takes](#can-it-pick-the-best-take)

## Quick start

From a checkout with Python 3.11 or newer, try a two-second demo. It needs no dependencies, model downloads or API keys.

```sh
git clone --branch research/dialog-dcn https://github.com/b1rdmania/earshot.git
cd earshot
python3 -m examples.demo
```

The demo flips one stereo channel halfway through. Both seconds have the same peak level, but the second disappears when played in mono.

```text
0.0–1.0 s  -12.04 dBFS  ok
1.0–2.0 s  -12.04 dBFS  mono_null
```

Check your own mono or stereo PCM WAV in one-second windows. This example blocks on silence or complete cancellation in mono.

```sh
python3 -m earshot evaluate voice.wav --seconds 1 --fail-on silence mono_null
```

For a visual inspection, run `python3 -m earshot studio` and open the local URL it prints. [Studio](docs/guide.md#studio) displays a mono waveform. Use the CLI to check the original stereo channels.

## Check a voiceover against its script

For transcription, set up [Whisper](docs/evaluate.md#optional-evaluators) once in a virtual environment. Setup downloads the model. Evaluation runs locally.

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[speech]'
earshot setup-models whisper
```

Save the approved script as UTF-8 text. For the ad example, include “terms apply” in `approved.txt`.

```sh
earshot evaluate voice.wav --script approved.txt \
  --require-phrase "terms apply" --max-missing-words 2 --max-wer 0.10 \
  > report.json
```

This example requests another take if Whisper misses a required occurrence, detects three or more consecutive missing words, or reports a word error rate above 10%. The report includes word edits and approximate times for omissions. A transcription mistake can also trigger a failure. [Test your thresholds](docs/evaluate.md#catch-a-dropped-line) on approved recordings before enabling retries.

In a [single-voice test](validation/README.md#can-an-agent-catch-a-dropped-ending), we grouped six lines into each script and cut the ending of one line. A 10% word error threshold caught **0 of 20** cuts. Requiring the affected line’s final three words caught **20 of 20**. That rule needed the important words specified in advance.

## Use the result in an agent

Read `verdict` and `issues` from stdout. Keep the previous good render and cap retries.

| Verdict | Exit | Agent action |
|---|---:|---|
| `measured` | 0 | Store the measurements. No acceptance rule was supplied. |
| `pass` | 0 | Continue. The selected rules passed. |
| `retry` | 1 | Inspect blocking issues, regenerate the affected line and check again. |
| `error` | 2 | Fix the input or setup before retrying. |

Treat missing or invalid JSON as an error. [The agent guide](docs/evaluate.md#agent-contract) covers the output schema, input limits and optional evaluators.

| Question | Check | Can block a render? |
|---|---|---|
| Does the audio disappear in mono or contain silent windows? | [Signal checks](docs/guide.md#signal-checks) | Yes, with `--fail-on` |
| Did the duration drift from the approved recording? | `--reference approved.wav --max-duration-delta 0.25` | Yes, measured in seconds |
| Are words missing or changed? | [Whisper script comparison](docs/evaluate.md#catch-a-dropped-line) | Yes, with script rules |
| Where might a click, dropout or exact repeat occur? | [Glitch timestamps](docs/evaluate.md#locate-possible-digital-glitches) | Advisory |
| Does a second listener hear the required phrase? | [Dialog-DCN on Apple silicon](docs/dcn.md) | Advisory |
| How natural or consistent does a voice sound? | [Quality and speaker estimates](docs/evaluate.md#voice-and-recording-quality) | Advisory |

## Can it pick the best take?

**Take ranking is experimental.** Use it to shortlist recordings. A higher score alone is weak evidence for replacing an approved take.

- [Earshot-2 synthetic speech](docs/synthetic-takes.md) agreed with listeners on 63.2% of decisive English comparisons with the same voice, line and base model. The synthesis settings varied. Choosing by each setting’s historical rating scored 64.2%.
- [Earshot-2 multilingual audio quality](docs/earshot2.md) compares different processing of the same recording across nine languages. It measures the effect of changes such as noise reduction.
- [Earshot-3 seed trials](docs/earshot3.md) hold the voice, text, model and settings fixed. The tools generate repeatable takes, build short blind listening tests and score returned ballots. Human agreement on seed-only retries is still unknown.

The research guides include training and evaluation instructions. **Trained checkpoints are separate from this checkout.** For pronunciation experiments, see the [Jev listening study](validation/jev.md) and [blind test guide](docs/guide.md#make-a-blind-test).

## Privacy and licensing

Audio evaluation runs on your machine. Reports can contain script text. Blind-test HTML embeds the recordings, so treat those files as copies of the audio.

Earshot’s [source code is MIT licensed](LICENSE). Optional models and datasets have [separate terms](docs/evaluate.md#model-files). Jev’s [weights](notices/LICENSE) and the Earshot research checkpoints carry non-commercial restrictions. The basic signal checks require no model weights.

[Full guide](docs/guide.md) · [Research results](validation/README.md) · [Credits](docs/guide.md#credits)
