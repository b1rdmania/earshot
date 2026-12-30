#!/bin/sh
# From a checkout with the speech dependencies and eSpeak NG.
set -eu
export PYTHONPATH="$PWD" PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1
PY=${PYTHON:-.venv/bin/python}
out=${1:-local/v3/pilot}
if test -e "$out"; then echo "Choose a fresh output path" >&2; exit 1; fi
if ! test -x /usr/bin/sandbox-exec; then echo "Requires macOS sandbox-exec" >&2; exit 1; fi
command -v espeak-ng >/dev/null
rev=b35e8d70c72a6e090b48d2886a80bce91d8a9593
tmp=$(mktemp -d)
cleanup() {
  for name in en_US-ljspeech-medium de_DE-thorsten-medium es_ES-sharvard-medium; do
    rm -f "$tmp/$name.onnx" "$tmp/$name.onnx.json"
  done
  rmdir "$tmp"
}
trap cleanup EXIT
for model in en/en_US/ljspeech/medium/en_US-ljspeech-medium de/de_DE/thorsten/medium/de_DE-thorsten-medium es/es_ES/sharvard/medium/es_ES-sharvard-medium; do
  for ext in onnx onnx.json; do
    curl -fsSL --max-time 180 "https://huggingface.co/rhasspy/piper-voices/resolve/$rev/$model.$ext" -o "$tmp/${model##*/}.$ext"
  done
done
policy='(version 1)(allow default)(deny network*)'
/usr/bin/sandbox-exec -p "$policy" "$PY" tools/v3/render.py "$tmp" "$out"
"$PY" -m earshot.earshot3 prepare "$out"
