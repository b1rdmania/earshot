# Earshot

**Check an AI voiceover before it goes live.**

Your script says “The offer ends **tonight**.” The voice says “The offer ends.”

One missing word changes the message. Earshot can flag it, show you where to listen and tell your agent to try again.

Earshot runs on your machine. Give it a WAV file from any voice generator. You choose what counts as a failure.

## Pick a take

Install Earshot with Python 3.11 or later. Both ranking models are included for **non-commercial research**. No API key, model download or training required.

```sh
python -m pip install "earshot-local @ https://github.com/b1rdmania/earshot/releases/download/v3.1.0/earshot_local-3.1.0-py3-none-any.whl"
earshot rank take1.wav take2.wav take3.wav
```

Use the same voice and the same line in each file. Each take can be 0.5 to 30 seconds long. Earshot suggests a take or says **too close to call**. Add `--json` for an agent. A null `preference` means there’s no clear pick.

The scorer learned from one English voice. Use it to shortlist takes. [See the listening results](docs/synthetic-takes.md).

## Try the audio checks

You can also run the signal checks from source with Python alone.

```sh
git clone https://github.com/b1rdmania/earshot.git
cd earshot
python3 -m examples.demo
```

The demo creates two seconds of stereo audio. Both seconds are equally loud. Switch to mono and the second goes silent. Earshot flags the exact second.

To check your own recording for silence or sound that disappears in mono, run this from the same folder.

```sh
python3 -m earshot evaluate voice.wav --seconds 1 --fail-on silence mono_null
```

## Catch a missing word

Install the speech tools and download Whisper once.

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[speech]'
earshot setup-models whisper
```

Now tell Earshot which word matters.

```sh
earshot evaluate voice.wav \
  --transcript "The offer ends tonight." \
  --require-phrase "tonight"
```

If Whisper misses “tonight”, Earshot returns `retry`. For a full voiceover, use `--script approved.txt` in place of `--transcript`.

## Put it in your workflow

Run Earshot after each export. Your agent reads the JSON report and decides what happens next.

| Result | Exit code | What to do |
|---|---:|---|
| `measured` | 0 | Save the report. You set no pass or fail rules. |
| `pass` | 0 | Continue. Your checks passed. |
| `retry` | 1 | Review the flagged line or generate another take. |
| `error` | 2 | Check the file and setup. |

Speech recognition can get words wrong. Limit automatic retries and keep the last good take.

## Run a blind test

Earshot v3 lets you compare takes without seeing which is which. Keep the voice, words and settings fixed. Change only the random seed and listen to two takes at a time.

Earshot builds the listening tests and counts the votes. Automatic ranking is experimental. We haven’t yet measured how often it agrees with people when only the seed changes.

[Run a blind test](docs/earshot3.md) · [Automate your checks](docs/evaluate.md) · [See the test results](validation/README.md) · [Open Studio](docs/guide.md#studio)

## Privacy and licensing

Audio stays local during evaluation. Reports can include your script. Blind tests contain copies of your audio.

The [code is MIT licensed](LICENSE). [Optional models](docs/evaluate.md#model-files) have separate terms. The [bundled ranking weights](earshot/weights/README.md) were trained on SOMOS audio features and human ratings. They are for non-commercial research under CC BY-NC-SA 4.0.
