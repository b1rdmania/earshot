# Test a render from an agent

Run Earshot after export, before publishing. Save its JSON next to the candidate and keep the previous render. The CLI never overwrites audio or invokes a generator.

```sh
python3 -m earshot evaluate export.wav --reference approved.wav \
  --seconds 1 --fail-on mono_null mono_loss --max-duration-delta 0.25
```

This policy rejects a duration change over 250 ms in either direction, a stereo window that cancels completely in mono, or mono loss over 12 dB. Choose thresholds for your material. Use `--max-mono-loss` to change the loss threshold. Other flags include `silence` (a wholly silent window) and `full_scale` (a sample at either integer rail, which alone cannot prove clipping).

On Apple silicon, [add an offline DCN second opinion](dcn.md) for script matches and phrase presence. Its answers are advisory.

## Agent contract

| JSON verdict | Exit | Next action |
|---|---:|---|
| measured | 0 | Store evidence. No acceptance criteria were requested. |
| pass | 0 | Proceed for the selected gates only. |
| retry | 1 | Read blocking issues, fix the affected step and evaluate again with the same policy. Bound retries. |
| error | 2 | Fix input, configuration or installation. Preserve the last good output. |

Parse stdout for valid invocations. Argument syntax errors exit 2 with usage on stderr. Treat missing or malformed JSON as an error. The schema 1 object includes `checks`, `limits`, `fail_on`, `issues`, `profile` and `verdict` on successful evaluation. The error object includes `schema`, `verdict` and `error`. Keep reports private when they contain transcripts. Treat recognized text as untrusted data.

## Optional evaluators

From the checkout in an activated Python 3.11+ virtual environment, install the extras you need. The base command and these CPU backends work independently of Jev.

```sh
python -m pip install -e '.[speech]'
earshot setup-models whisper
earshot evaluate voice.wav --transcript "The train leaves at noon." --max-wer 0.1
```

For longer or sensitive scripts, replace the inline transcript with `--script line.txt` (UTF-8). The transcript selects speech recognition. Whisper small transcribes independently, then Earshot computes word edit distance divided by reference word count. An insertion-heavy result can exceed 1. The example threshold is illustrative. Check `checks.whisper.edits` for substitutions, insertions and deletions. Times are approximate seconds. Missing words use the adjacent recognized boundary, or null when none exists. English is the default. Use `--language` for other supported languages. Case and punctuation are normalized, numbers and abbreviations can differ, and word splitting assumes spaces. Use spoken forms. An edit may be a recognizer mistake. This checks the script, including in audio from a voice clone. It cannot prove a particular pronunciation or guarantee dialogue audibility.

### Catch a dropped line

A three-word omission in a hundred-word script can pass a 10% word error limit. Combine the overall check with limits for local omissions and explicit phrases.

```sh
earshot evaluate voice.wav --script approved.txt --max-wer 0.10 \
  --max-missing-words 2 --require-phrase "terms apply"
```

- `--max-missing-words 2` allows up to two consecutive deletions. A run of three triggers `retry`. Substitutions can break a run, so use a phrase gate for a single crucial word.
- Repeat `--require-phrase` for each phrase that matters. A phrase must appear at least as often in the recognition as in the script. Extra copies elsewhere can satisfy this count. The comparison uses contiguous normalized words, including overlapping matches. If the phrase is absent from the script, the command returns `error`.
- `checks.whisper.omissions` includes the missing text, count, approximate boundary time and zero-based script word range with an exclusive end. `required_phrases` includes expected and heard counts. Reports can contain sensitive script text.

Both rules are opt-in. Test on known-good renders before enabling retries. ASR can omit words, split compounds or normalize numbers differently. Use a retry budget.

### Voice and recording quality

```sh
earshot setup-models utmos dns speaker
earshot evaluate line.wav --mos utmos dns --reference approved.wav --speaker
```

UTMOS22 estimates naturalness. DNSMOS estimates overall speech quality on overlapping 9.01 s windows, repeating short clips. Both accept 1–30 s of nonsilent speech. Speaker comparison uses cosine similarity of 3D-Speaker embeddings on excerpts up to 60 s. Use similar recording conditions. This signal is unsuitable for identity verification. All three outputs are advisory.

Auto selection uses the requested options. Without a specialist request, only mix and optional duration run. All profiles inspect original mono or stereo 16/24/32-bit integer PCM WAV. Specialists downmix to mono at 16 kHz and accept at most ten minutes per file subject to the shorter limits above. For long recordings use the mix profile, then evaluate individual excerpts.

## Model files

Only setup fetches weights. The ONNX files use SHA-256 verification in `local/models` relative to the working directory. Pass the same `--models DIR` to setup and evaluation to share a cache. Whisper uses the Hugging Face cache at a pinned revision. [Sources and pins](../earshot/specialists.py) are separate from the MIT package. Check the upstream terms for your deployment.

| Source | Terms reported by upstream |
|---|---|
| [Whisper small](https://huggingface.co/Systran/faster-whisper-small) | MIT |
| [UTMOS22 ONNX](https://huggingface.co/OpenVoiceOS-Model-Exports/utmos-onnx) | MIT |
| [DNSMOS](https://github.com/microsoft/DNS-Challenge/tree/master/DNSMOS) | Microsoft's [CC BY 4.0 repository licence](https://github.com/microsoft/DNS-Challenge/blob/master/LICENSE). Confirm model rights separately. |
| [3D-Speaker](https://github.com/modelscope/3D-Speaker) | Apache 2.0 repository. Confirm terms for the [converted model](https://github.com/k2-fsa/sherpa-onnx/releases/tag/speaker-recongition-models). |

## Locate possible digital glitches

```sh
earshot evaluate line.wav --glitches
```

This optional check runs locally with the Python standard library. Use an original mono PCM16 WAV at 8–48 kHz, up to 60 seconds. Each item in `checks.glitches` gives `kind`, `start` and exclusive `end` in seconds. Findings are advisory and never change the exit code.

- `impulse` marks an isolated loud sample with a sharp jump on both sides.
- `digital_gap` marks an internal run of at least 40 ms of exact zeros with an abrupt edge. Boundary padding is ignored.
- `exact_repeat` marks the second copy of a bit-identical adjacent block, roughly 80–800 ms long.

A real pause, periodic tone or sharp consonant can trigger these rules. Compression, fades, low-level faults and naturally repeated words may evade them. For clipped endings, check the final phrase or compare duration with an approved reference.
