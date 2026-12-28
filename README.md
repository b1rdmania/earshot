# Earshot

Can a listener tell “pack” from “back”? Earshot builds a blind listening test from your WAV files. On Apple Silicon, it can also ask Jev-Tiny the same question and show how the answer changes when the choices move.

The blind test uses standard Python and a browser. The optional model runs locally on MLX with a Metal kernel for recurrent attention. Earshot loads the official tensor and tokenizer data directly. It does not execute Python from a model repository.

**Licensing** · Earshot code is [MIT](LICENSE). The optional [Jev weights](notices/LICENSE) are CC BY-NC-SA 4.0, which restricts commercial use. This repository contains no weights or recordings.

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
python3 bench.py local/clips --pairs pack/back
```

Open **local/results/Listen.html** in a browser. Listen, vote, and download the results before closing the tab. The page shuffles clips and word choices. It hides answers in the interface until the last vote, although the page source contains the answers.

For a larger study, add more files and pass `--pairs pack/back sip/zip`. Use distinct lowercase English words. Without this option, the bench expects pack/back, coat/goat, fan/van, sip/zip and cheap/jeep. A human control works like any other voice folder.

**Privacy** · Generated HTML embeds your recordings. Keep reports and votes private unless you intend to share them. The default `local/` folder is ignored by Git. Use `--output local/run-02` to keep successive runs separate. Reusing a directory replaces reports with the same names.

## Score the same clips with Jev-Tiny

Tested on Apple Silicon with Python 3.13, Metal, uv, curl and FFmpeg. Review the [weight terms](notices/LICENSE) before downloading. The setup fetches about 1.9 GB, including a reference recording. It pins the [official snapshot](https://huggingface.co/FunAudioLLM/Qwen-Audio-3.1-Jev-Tiny/tree/9d1c31040040095f59c4dd2d9c2b05c1be824ef6) and checks SHA-256 digests. The wheel-only install skips unused Hub integrations.

```sh
uv venv --python 3.13 .venv
uv pip install --python .venv/bin/python --only-binary :all: --no-deps -r requirements.txt
.venv/bin/python assets.py
ffmpeg -loglevel error -i local/tiny/5-200461-A-11.wav -ar 16000 -ac 1 local/tiny/waves16.wav
.venv/bin/python bench.py local/clips --pairs pack/back --native
```

After setup, scoring works offline. Each run first checks the published sea-waves example within 0.001 of 0.9978. This is a smoke test. Full numerical parity and agreement with human listeners remain unverified.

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

Run `python3 -m unittest -v` without model downloads. Run `.venv/bin/python check_kernel.py` on a Metal device to compare the GPU recurrence with NumPy. The inference API is `native.Tiny()`, callable with a WAV path, question and list of candidate labels. It handles a single audio window and up to 2,048 tokens. Streaming and the larger Jev model are outside this implementation.

## Credits

Earshot is an independent implementation informed by [Qwen-Audio-Jev](https://github.com/QwenAudio/Qwen-Audio-Jev) and its published model interface. The [MLX port by vanch007](https://github.com/vanch007/mlx-qwen-audio-jev) inspired this project. Earshot has no runtime dependency on that port.

See the [upstream notices](notices/THIRD_PARTY_NOTICES.md) and [reference audio credits](notices/AUDIO_CREDITS.md). The setup command resamples the sea-wave recording by ikbenraar to mono 16 kHz for local testing.
