# Earshot field guide

[Quickstart](../README.md) · [Bench](#bench) · [Signal checks](#signal-checks) · [Blind tests](#make-a-blind-test)

## Install

With [uv](https://docs.astral.sh/uv/) installed, run these commands in the same shell. The base package uses only the Python standard library.

```sh
git clone https://github.com/b1rdmania/earshot.git
cd earshot
uv venv --python 3.13
source .venv/bin/activate
uv pip install .
earshot studio
```

## Studio

Drop one or more audio files on the waveform panel and select **Analyze clips**. Pick a filename to replay it, review side-by-side measurements and export the session as JSON. The browser decodes supported formats to mono 16 kHz PCM16, up to 60 seconds and 32 MB per file. Peak, RMS, DC offset and full-scale sample counts describe that converted signal. A full-scale sample alone cannot establish clipping in the source.

Studio binds to 127.0.0.1 and writes temporary WAVs only for analysis. Stop the server with Ctrl+C. Use `earshot studio --no-open --port 8879` to choose a port and skip launching a browser. Keep it on loopback. There is no hosted service.

## Enable the optional model

On an Apple Silicon Mac with Metal, curl and FFmpeg, review the [weight licence](../notices/LICENSE) before continuing. From the activated environment, install the pinned inference wheels. The local tokenizer needs no Hub integration.

```sh
uv pip install --only-binary :all: --no-deps -r requirements.txt
earshot setup
earshot doctor
earshot listen local/tiny/waves16.wav --suite custom --order fixed \
  --question 'Which sound is most prominent in audio_0?' --choices 'sea waves' dog
```

Setup downloads about 1.9 GB from a [pinned official snapshot](https://huggingface.co/FunAudioLLM/Qwen-Audio-3.1-Jev-Tiny/tree/9d1c31040040095f59c4dd2d9c2b05c1be824ef6). It verifies SHA-256 digests and converts the reference recording. Earshot uses MLX and a Metal kernel. It never imports code from the checkpoint. After setup, scoring runs offline. The default model directory is `local/tiny` relative to your working directory. To share one cache between projects, set `EARSHOT_MODEL_DIR` to an absolute path before setup and use the same setting for inference.

The doctor checks the authors’ published sea-wave probability of 0.9978 within 0.001. This checks one example. Full numerical parity and agreement with listeners remain unverified.

## Core

```python
import earshot

result = earshot.listen(
    "recording.wav",
    question="What is most prominent in audio_0?",
    choices=["speech", "traffic", "silence"],
)
print(result.probabilities, result.stable)
print(earshot.inspect_audio("recording.wav"))
```

Use mono PCM16 WAVs at 16 kHz for the CLI and API. Each clip must have 201 to 960,000 samples. For example, convert with `ffmpeg -i original.flac -ar 16000 -ac 1 recording.wav`. Model prompts and audio must fit in 2,048 tokens.

| Suite | Method |
|---|---|
| signal | Direct measurements, no model |
| classify, events, activity | Choice among sound categories, events or speech presence |
| defects | Experimental choice of audible defect or none |
| prosody | Experimental pitch-direction judgement |
| pronunciation, emphasis | Supply competing pronunciations or words with `--choices` |
| quality, naturalness | Ordered score head, probability-weighted rating from 1 to 5 |
| speaker | Provide the first recording with `--reference`. Experimental two-clip similarity judgement. Never use this for identity or access decisions. |
| custom | Supply `--question` and `--choices` |
| intelligibility | Dedicated word-pair bench with blind playback |

```sh
earshot listen voice.wav --suite emphasis --choices blue cup table unclear
earshot listen voice.wav --suite speaker --reference reference.wav
earshot listen voice.wav --suite pronunciation --choices sip zip unclear
```

Choice tasks use all permutations for two or three labels and cyclic rotations for larger sets by default. Use `--order all` for exhaustive tests up to four labels or `--order fixed` for one pass. Ordinal levels always keep their semantic order. A single pass cannot measure position bias. Its swing and stability are null. The general API measures the largest swing among labels. The dedicated word-pair report uses the target label only. Studio supports up to 12 labels, the API up to 64 choices or 10 rating levels. Model probabilities depend on the prompt and alternatives. Ratings are experimental and have no human calibration.

For a different backend, pass a callable as `backend=` to `listen`. It receives the clip path plus keyword arguments `question`, `candidate_labels`, `reference_path` and `ordinal`. Return one dictionary per label with keys `label` and `score`. Scores must be nonnegative and sum to one. See [the test backend](../test_core.py).

## Signal checks

Use `earshot mix voice.wav` on a full-length mono or stereo integer PCM WAV (16, 24 or 32 bits, up to 384 kHz). This command uses the source sample rate and channels. It reads five seconds at a time and includes the final partial window. Change the interval with `--seconds` (0.1 to 60). Each JSON window includes start and end times in seconds, peak and RMS in dBFS, and flags.

| Flag | Definition |
|---|---|
| `silence` | Every sample is zero |
| `full_scale` | At least one sample hits either integer rail. This alone does not prove clipping. |
| `mono_null` | The stereo signal has energy, but averaging the two channels gives exact silence |
| `mono_loss` | Averaging the channels loses more than `--max-mono-loss` dB (default 12), relative to their mean power |

Mono loss is undefined for single-channel audio, silence or a complete null. Those values appear as JSON null. The measurements are sample-based. They do not estimate LUFS or true peak. A long window can mask brief problems. Select flags explicitly with `--fail-on` to make them block a build. Allow for intentional pauses in narration.

For model judgements, use a separate mono copy. Studio accepts short clips. For longer files, run this pipeline on your own local recordings.

```sh
ffmpeg -v error -i voice.wav -ar 16000 -ac 1 -f s16le - | earshot stream --suite activity --seconds 10
```

## Bench

Use matching relative WAV filenames under two folders for comparisons. These commands evaluate new recordings and write local reports.

```sh
earshot bench ./voices --suite quality --output local/quality
earshot compare ./baseline ./candidate --suite quality --tolerance 0.25 \
  --fail-on-regression --output local/check
earshot report local/check/run.json
```

Add `--json` to `compare` to print a compact verdict for an agent. For each clip, inspect `baseline_stable` and `candidate_stable`. False indicates an order-sensitive answer or a tie. Null means a single pass, including ordered ratings. These fields indicate consistency only. The exit code depends solely on your tolerance. If an input fails, ignore previous reports left in the folder.

The default comparison is speech quality. The CLI writes **report.html**, **summary.csv** and **run.json** with the underlying predictions and hashes. The report command rebuilds HTML and CSV from that JSON without the GPU. Use separate output folders to preserve runs. Choice comparisons require a desired label, for example `--suite defects --target none`. Tolerances are rating points or probability fractions. A drop larger than the tolerance on **any** clip triggers exit code 1 with `--fail-on-regression`. Success returns 0. Invalid commands and input errors return 2.

For word-pair comparisons, put the requested target WAVs directly in each directory. Each file is scored against its own intended word. Extra files are ignored in this mode.

```sh
earshot compare ./baseline ./candidate --suite intelligibility --pairs pack/back \
  --tolerance 0.05 --fail-on-regression
```

## Live input

In Studio, select a task and click **Start live listening**. Grant microphone access only when you want to listen. Studio scores two-second windows, skips new windows while the model is busy and retains the latest window. Stop the microphone with the same button. Paired speaker checks require files.

For pipelines, feed raw signed little-endian mono PCM16 at 16 kHz on stdin. Each complete non-overlapping window produces a JSON line. The final partial window is dropped. The model processes windows independently, so latency depends on hardware and answer count. This is windowed inference without a streaming model cache.

```sh
ffmpeg -v error -i long.wav -ar 16000 -ac 1 -f s16le - | earshot stream --suite activity --seconds 2
```

## Make a blind test

Use Python 3.11 or later. Record or render two sentences such as “I said pack” and “I said back”. Use mono 16 kHz, 16-bit PCM WAV files, up to 60 seconds each. Keep the lead-in and recording conditions consistent.

Put one folder per voice or version under `local/clips`. A single voice is enough. Each folder needs one file per target word.

```text
local/clips/
  baseline/
    pack.wav
    back.wav
  candidate/
    pack.wav
    back.wav
```

```sh
earshot bench local/clips --pairs pack/back --blind-only
```

Open **local/results/Listen.html** in a browser. Listen, vote, and download the results before closing the tab. The page shuffles clips and word choices. It hides answers in the interface until the last vote, although the page source contains the answers.

For a larger study, add more files and pass `--pairs pack/back sip/zip`. Use distinct lowercase English words. Without this option, the bench expects pack/back, coat/goat, fan/van, sip/zip and cheap/jeep. A human control works like any other voice folder.

**Privacy** · Generated HTML embeds your recordings. Keep reports and votes private unless you intend to share them. The default `local/` folder is ignored by Git. Use `--output local/run-02` to keep successive runs separate. Reusing a directory replaces reports with the same names.

Remove `--blind-only` to score the same study with Jev. This study has its own report format.

| Output under local/results | Contents |
|---|---|
| Probabilities.html | Filter by voice or pair, play a clip and expand the word to inspect all six orders |
| Jev.html | Blind test with Jev scores revealed after voting |
| jev.json | Per-order probabilities, input hashes, model revision and question |
| probabilities.csv | Per-clip metrics as fractions |
| results.md | Summary by voice and word pair |

Compare downloaded votes with the same set of clips. Earshot checks the audio hashes and labels before counting agreement.

```sh
python3 compare.py ~/Downloads/listening-results.json local/results/jev.json
```

## Read the scores

Each clip gets three possible answers, the target word, its rival and “unclear”. Earshot scores all six permutations, then averages each label’s probability. The largest mean wins. These are model preferences among the supplied choices. They do not estimate the fraction of people who will understand a word.

- **Gap** subtracts the rival probability from the target probability. A negative gap means the rival scored higher.
- **Swing** is the range of target probabilities across orders. A large swing warrants a listen even if the target wins.
- **Stable** means the same answer led in every order. That answer can still be wrong.
- **Entropy** measures how evenly the three mean probabilities are distributed, from zero to one. A confident “unclear” can have low entropy.

For regression checks, keep the words, prompt, signal preparation and model revision fixed. Review changes clip by clip. Never treat a choice score alone as proof of intelligibility or physical accuracy.

## Development

Run `python3 -m unittest -v` without any model. Use `python3 check_kernel.py` in the native environment to compare the Metal recurrence to NumPy. The larger Jev model is outside this implementation.

## Credits

Earshot is an independent implementation informed by [Qwen-Audio-Jev](https://github.com/QwenAudio/Qwen-Audio-Jev) and its published model interface. The [MLX port by vanch007](https://github.com/vanch007/mlx-qwen-audio-jev) inspired this project. Earshot has no runtime dependency on that port.

See the [upstream notices](../notices/THIRD_PARTY_NOTICES.md) and [reference audio credits](../notices/AUDIO_CREDITS.md). The setup command resamples the sea-wave recording by ikbenraar to mono 16 kHz for local testing.

## Ask several questions about one clip

```sh
earshot listen line.wav --suite activity --also prosody defects
```

With `--also`, JSON results are keyed by suite. Without it the existing single-result format is unchanged. Custom wording, choices and reference audio apply to the primary suite only. Additional suites must have their own default labels and need no reference. The order setting applies to all choice prompts.

Native Jev keeps two audio encodings in memory, keyed by file contents. The command reuses that cache within one process. Each question still has its own prompt, answer scores and order checks. No server or persistent cache is required.
