# Earshot

**Catch mistakes in AI voiceovers before you publish.**

Earshot listens to AI voiceovers and helps you decide which takes to keep. It estimates how natural the voice sounds, rates the quality of the recording and checks what was said against your script.

A voice can sound convincing and still get the price wrong. Another take can get every word right and sound robotic. Earshot checks both, so your AI agent can flag missing lines, request a retake and narrow down what you need to hear.

## What can I check?

| You’re making | What Earshot can help you answer |
|---|---|
| **Ads** | Did the voice get the price, deadline and disclaimer right? Does the new read still fit the slot? |
| **Podcasts** | Does the sponsor read sound as natural as the intro? Did the host say the promo code? |
| **Audiobooks** | Did the narrator skip a passage? Does a replacement line sound like the same narrator? |
| **Training videos** | Did the voice say “do **not** restart” or “do restart”? |
| **Dubbing and voice clones** | How close is the new voice to the reference? Does the line fit the original timing? |

## Check how a voice sounds

Install with Python 3.11 or newer. Download the two speech quality models once. After that, Earshot runs on your computer.

```sh
python -m pip install "earshot-local[speech] @ https://github.com/b1rdmania/earshot/releases/download/v3.1.0/earshot_local-3.1.0-py3-none-any.whl"
earshot setup-models utmos dns
earshot evaluate sponsor.wav --mos utmos dns
```

Use a 1–30 second WAV clip. You get two scores. **UTMOS** estimates how natural the voice sounds. **DNSMOS** estimates overall speech quality. Run the same check on an intro you like to see how the sponsor read compares. Use the scores to decide what to listen to before you approve a take.

## Check a 15-second ad

Download Whisper once to check the words.

```sh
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

## Check a full podcast episode

You can check a whole episode for silence and audio that disappears in mono without downloading any models.

```sh
earshot evaluate episode.wav --seconds 1 --fail-on silence mono_null
```

Earshot checks the whole episode in one-second windows. Here’s what it found in a three-second test clip.

| Time | Finding | What to check |
|---|---|---|
| 0:01–0:02 | Audio disappears in mono | Check whether the left and right channels cancel each other out. |
| 0:02–0:03 | Complete silence | Listen for a missing edit or an intentional pause. |

The agent gets `retry` and both timestamps in JSON.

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
