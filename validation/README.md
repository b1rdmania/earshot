# Earshot reliability

[Full Jev study](jev.md) · [Evaluator setup and terms](../docs/evaluate.md)

Each task has its own metric. A script mismatch, a low naturalness score and an uncertain instrument label call for different actions. Earshot lets agents apply explicit gates while keeping speaker, instrument and quality estimates advisory.

## Can an agent catch a dropped ending?

We transcribed 120 original LJS recordings, selected every sixth line by sorted ID starting with the first, and cut each selected waveform at the estimated start of Whisper’s third-to-last word. We transcribed those 20 shortened waveforms again. The cut point is approximate. For longer scripts we grouped each affected transcript with the next five unchanged transcripts and repeated the comparison against the six-line script. These are the same 20 cuts. Recognition ran per line, so this measures alignment policy on grouped text, not continuous long-form decoding.

| Rule | Cuts flagged, one line | Cuts flagged, six lines | Intact groups flagged, six lines |
|---|---:|---:|---:|
| Any word edit | 20/20 | 20/20 | 14/20 |
| WER above 10% | 19/20 | 0/20 | 0/20 |
| Three or more consecutive deletions | 17/20 | 17/20 | 0/20 |
| Require the affected line’s final three words | 20/20 | 20/20 | 0/20 |

The phrase check was told which words mattered in advance. Use it for known requirements. The general deletion check missed three cuts and had no triggers on any of the 120 intact lines. Whisper still made 37 edits in 1,817 reference words. This one-voice pilot cannot establish error rates on other voices, accents or naturally occurring mistakes.

After speech setup and the speech dataset download below, run these once in a fresh output folder. The first two commands create private transcript caches and refuse to overwrite them.

```sh
python validation/omissions.py --transcribe
python validation/omissions.py --crop
python validation/omissions.py
```

## Which listeners agree?

On [LJS-MOS-120](https://huggingface.co/datasets/stefantaubert/ljs-mos-120), compare the predicted ranking of two versions of the same sentence against their mean naturalness ratings. Human ties are excluded. The 95% intervals resample the 120 sentences 2,000 times. The final column removes the human recording and compares the three synthetic versions only.

| Evaluator | All non-tied pairs | 95% interval | Synthetic pairs |
|---|---:|---:|---:|
| UTMOS22 | 519/692 (75.0%) | 71.7–78.4% | 205/342 (59.9%) |
| DNSMOS overall | 400/692 (57.8%) | 52.6–62.5% | 158/342 (46.2%) |
| Jev-Tiny | 235/692 (34.0%) | 29.3–39.0% | 143/342 (41.8%) |

DNSMOS estimates overall speech quality. This test measures how far that transfers to naturalness. UTMOS helps prioritize listening, but choosing between generated versions remains difficult. This is one English speaker, with unknown training overlap. There were no ElevenLabs renders in this test.

## Other tasks

| Check | Result | What to watch |
|---|---|---|
| Whisper small vs supplied scripts on 120 original LJS recordings | 37 edits in 1,817 words (2.04% WER), 99 exact sentences | A zero-error rule flags 21 originals. This does not estimate recall for real omissions. |
| 3D-Speaker ERes2Net on [spoken digits](https://github.com/Jakobovski/free-spoken-digit-dataset) | ROC AUC 0.842 across 270 same and 1,500 different speaker pairs | All pairs reuse the same 60 recordings from six speakers. AUC measures ranking, not identity accuracy. |
| YAMNet on [VSCO samples](https://github.com/sgossner/VSCO-2-CE) | 28 correct out of 30 answered, 30 abstentions on 60 clips | Coverage is 50%. Jev answered 34/60 correctly. The two models use different label sets. |

Instrument labels come from the sample library. We averaged YAMNet class scores over frames and used the strongest class in each family. The 0.1 cutoff is exploratory. No test here measures musical taste or the accuracy of key detection. The tempo unit test uses synthetic clicks.

## Local resource use

| CPU backend | Clips | Wall time | Peak process RSS |
|---|---:|---:|---:|
| Whisper small int8 | 120 | 544 s | 936 MiB |
| UTMOS22 | 480 | 590 s | 727 MiB |
| DNSMOS | 480 | 518 s | 2,121 MiB |
| 3D-Speaker | 60 | 2.1 s | 169 MiB |
| YAMNet | 60 | 4.0 s | 176 MiB |

Apple M3, Python 3.13.17. One process per backend including initial model load and WAV checks. Whisper and UTMOS ran concurrently with other workloads, so these are observed run costs, not controlled speed comparisons. [Aggregate JSON](leaderboard.json) · [Model terms](../docs/evaluate.md#model-files)

## Can a bigger score gap identify the better take?

On the synthetic versions alone, we tested abstaining unless the UTMOS gap exceeded 0.3. Split the 120 sorted sentence IDs with a seeded shuffle (713), keeping all versions together. The cutoff was exploratory. Agreement rose from 106/170 to 45/67 on the first half. On the other half it fell from 99/172 (57.6%) to 37/65 (56.9%) while leaving 107 comparisons unanswered. Both halves were already in the published aggregate study. This offers no evidence for a new automatic selection rule. Run `python validation/margin.py` after preparing inputs and running UTMOS.

## Reproduce specialist results

Use Python 3.11+ on macOS or Linux with curl and FFmpeg. These CPU checks run independently of Jev. From the checkout in an activated virtual environment, run the following commands. The dataset files and local predictions stay in `local/validation03`. The speech metadata includes participant information. Keep the raw files private.

```sh
python -m pip install -e '.[speech,music]'
earshot setup-models whisper utmos dns speaker yamnet
python validation/fetch.py speech
python validation/fetch.py digits
python validation/fetch.py notes
python validation/prepare.py speech digits notes
for backend in whisper utmos dns speaker yamnet; do
  python validation/specialists.py "$backend"
done
python validation/leaderboard.py
```

Run individual backends with just the corresponding datasets. Whisper, UTMOS and DNSMOS need speech, 3D-Speaker needs digits and YAMNet needs notes. Only run the aggregate script after all five finish. WAV hashes are checked against the manifest created by prepare. Use a fresh output directory when you change source data.

## Reproduce the Jev baseline

Local evaluation of commit 4fdb0d9 with the original pinned Jev-Tiny model, MLX float32 and FFmpeg. Start in the Earshot checkout with the native environment activated. Run `earshot doctor` first.

The commands below fetch only the public datasets described in the report. Run the stages in sequence. The output folder is `local/validation03`. Use an empty folder for a fresh model or prompt. Scoring resumes by clip ID, so reusing old predictions for a changed model or prompt would invalidate the comparison.

```sh
python validation/fetch.py speech
python validation/fetch.py notes
python validation/fetch.py digits
python validation/pilot.py
python validation/check_score.py
python validation/score.py speech notes digits pilot
python validation/measure.py speech notes digits pilot
python validation/listeners.py
python validation/report.py
```

The scoring script imports the checkout's installed Earshot package and reads only WAVs and candidate lists for inference. File labels, public sources and expected answers are in the manifests. The report checks WAV hashes and inference counts, joins predictions with human labels and exports summary.json and scores.csv. The evaluator does not train or tune the model. The report records what the data support. It does not authorize an agent to change a render or promote a voice.
