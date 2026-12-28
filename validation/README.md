# Earshot reliability

[Full Jev study](jev.md) · [Evaluator setup and terms](../docs/evaluate.md)

Each task has its own metric. A script mismatch, a low naturalness score and an uncertain instrument label call for different actions. Earshot lets agents apply explicit gates while keeping speaker, instrument and quality estimates advisory.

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
