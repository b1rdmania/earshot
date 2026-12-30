# Earshot

**Catch mistakes in AI voiceovers before you publish.**

Earshot checks voice recordings on your computer. Give it a WAV file from any voice generator and it can flag silences and sudden clicks. Add your script and it can also spot words the voice may have skipped or changed.

That saves you time when you have dozens of takes to review. Earshot tells you what might be wrong and where to listen, so you can skip straight to the spot. Your AI agent can also check each take automatically and ask the voice generator to try again.

## What can I check?

| You’re making | Ask Earshot to… |
|---|---|
| **Ads** | Check each version for the offer, deadline and disclaimer. Compare its length with the approved cut. |
| **Podcasts** | Flag dead air and sections that vanish in mono. Check the sponsor read for the promo code. |
| **Audiobooks** | Compare each passage with the manuscript and point you to words the narrator may have skipped. |
| **Training videos** | Check that a crucial phrase like “do not restart” survived the edit. |
| **Dubbing and voice clones** | Compare a retake’s timing with the original. Flag possible clicks, gaps and repeated audio in short clips. |

## Try it on a podcast

Install with Python 3.11 or newer. Run this on a mono or stereo PCM WAV. No API key or model download needed for these checks.

```sh
python -m pip install "earshot-local @ https://github.com/b1rdmania/earshot/releases/download/v3.1.0/earshot_local-3.1.0-py3-none-any.whl"
earshot evaluate episode.wav --seconds 1 --fail-on silence mono_null
```

Earshot checks the whole episode in one-second windows. Here’s what it found in a three-second test clip.

| Time | Finding | What to check |
|---|---|---|
| 0:01–0:02 | Audio disappears in mono | Check whether the left and right channels cancel each other out. |
| 0:02–0:03 | Complete silence | Listen for a missing edit or an intentional pause. |

The agent gets `retry` and both timestamps in JSON.

## Check a 15-second ad

Install the speech tools and download Whisper once.

```sh
python -m pip install "earshot-local[speech] @ https://github.com/b1rdmania/earshot/releases/download/v3.1.0/earshot_local-3.1.0-py3-none-any.whl"
earshot setup-models whisper
```

Put the approved script in `ad.txt`. Use a 15-second recording as your timing reference.

```sh
earshot evaluate ad.wav --script ad.txt \
  --require-phrase "ends tonight" --require-phrase "terms apply" \
  --reference approved.wav --max-duration-delta 0.25
```

If Whisper misses either phrase or the new cut is more than a quarter-second longer or shorter, Earshot returns `retry`. Both phrases must appear in the script.

For a podcast sponsor read, use the same check with the promo code written the way it’s spoken. For an audiobook, [check for skipped passages](docs/evaluate.md#catch-a-dropped-line) in sections of up to ten minutes.

## Put it in your workflow

Run Earshot after each export. Your agent reads the JSON report and decides what happens next.

| Result | Exit code | What to do |
|---|---:|---|
| `measured` | 0 | Save the report. You set no pass or fail rules. |
| `pass` | 0 | Continue. Your checks passed. |
| `retry` | 1 | Review the flagged line or generate another take. |
| `error` | 2 | Check the file and setup. |

Speech recognition can get words wrong. Limit automatic retries and keep the last good take.

## Pick a take

Recorded the same line three times in the same voice? The two bundled ranking models are for **non-commercial research**. The checks above run without them.

```sh
earshot rank take1.wav take2.wav take3.wav --json
```

Use clips of 0.5 to 30 seconds. Earshot suggests a take or returns a null `preference` when it’s too close to call. The default model learned from one English voice. Use it to shortlist takes. [See the listening results](docs/synthetic-takes.md).

## Run a blind test

Earshot v3 lets you compare takes without seeing which is which. Keep the voice, words and settings fixed. Change only the random seed and listen to two takes at a time.

Earshot builds the listening tests and counts the votes. Automatic ranking is experimental. We haven’t yet measured how often it agrees with people when only the seed changes.

[Run a blind test](docs/earshot3.md) · [Automate your checks](docs/evaluate.md) · [See the test results](validation/README.md) · [Open Studio](docs/guide.md#studio)

## Privacy and licensing

Audio stays local during evaluation. Reports can include your script. Blind tests contain copies of your audio.

The [code is MIT licensed](LICENSE). [Optional models](docs/evaluate.md#model-files) have separate terms. The [bundled ranking weights](earshot/weights/README.md) were trained on SOMOS audio features and human ratings. They are for non-commercial research under CC BY-NC-SA 4.0.
