# A second opinion on short scripts

On Apple silicon, set up [speech and Whisper](evaluate.md#optional-evaluators) first. With the trusted bundle below, run

```sh
python3 -m earshot evaluate take.wav --script approved.txt \
  --require-phrase "Monday" --dcn "$HOME/earshot-dcn"
```

Use a clip of up to 60 seconds, a script of up to 2,000 characters and up to 12 required phrases of 200 characters each. Omit the phrase option for a script-only opinion. Questions are in English. Evidence for single words doesn't establish reliability for longer phrases, pronunciations or other languages.

Read `checks.dcn.script` and `checks.dcn.phrases[]`. Each contains the following fields.

- `yes_by_order` gives the probability of yes with yes first, then with no first.
- `yes_probability` is their mean. It isn't a calibrated probability of correctness.
- `answer` is yes or no when both orders agree, otherwise unclear. Ties count as unclear.

Use disagreement to prioritize inspection. DCN can reject correct lines. It checks presence only. **Whisper still enforces every required occurrence** and supplies edits and approximate times. DCN answers never change the verdict. A requested worker that fails produces exit 2.

## Prepare a separate local bundle

Only use a directory you control. The worker runs its Python environment with your filesystem permissions. Earshot checks the weights, selected source files, notices and configuration for drift. Those checks cannot authenticate a third-party environment.

From the checkout, use a fresh directory and Python 3.13. Review the [exact dependencies](../tools/dcn-macos-py313.txt) and audit before installation. The tested lock had one Pillow advisory (CVE-2026-137940). The audio path doesn't use ImageMath. Resolve or assess any findings before proceeding.

```sh
B="$HOME/earshot-dcn"
mkdir "$B" && mkdir "$B/model"
uv venv --python 3.13 "$B/dcn"
uvx pip-audit --no-deps --disable-pip -r tools/dcn-macos-py313.txt
```

Install only the locked wheels. No server or vLLM is required.

```sh
set -e
uv pip sync --python "$B/dcn/bin/python" --only-binary :all: tools/dcn-macos-py313.txt
git clone --no-checkout https://github.com/PolyAI-LDN/dialog-dcn-1.git "$B/code"
git -C "$B/code" checkout --detach 8ddbe262661352a960d804e97622bae68aba41e8
rev=014d2986c9a2f305f92824ab85ba97a83eeb9d03
for file in LICENSE LICENSE-Qwen3-ASR NOTICE config.json processor_config.json \
  generation_config.json chat_template.jinja tokenizer.json tokenizer_config.json model.safetensors
do
  curl -fL "https://huggingface.co/PolyAI/Dialog-DCN-1-1.7B/resolve/$rev/$file" -o "$B/model/$file"
done
python3 -c 'from earshot.dcn import verify; from pathlib import Path; verify(Path.home() / "earshot-dcn")'
```

Evaluation downloads nothing. Earshot starts the HF worker under macOS sandbox-exec with networking denied, checks that denial, and uses MPS. The worker exits before Whisper starts. Allow for checksum and startup time per clip. Omitting `--dcn` skips this entire path.

The [DCN code](https://github.com/PolyAI-LDN/dialog-dcn-1/tree/8ddbe262661352a960d804e97622bae68aba41e8) and [weights](https://huggingface.co/PolyAI/Dialog-DCN-1-1.7B/tree/014d2986c9a2f305f92824ab85ba97a83eeb9d03) use Apache 2.0, which allows commercial use subject to its terms. Keep the upstream licenses and NOTICE. Jev weights have a noncommercial restriction. Earshot ships neither model.
