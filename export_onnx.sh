#!/usr/bin/env bash
set -euo pipefail
# Accept the former leading source-root argument for existing recipes.
if (( $# == 5 )); then shift; fi
if (( $# != 4 )); then
    echo "Usage: $0 CHECKPOINT CODEC_DIR OUTPUT_DIR {base8|dmd4}" >&2
    exit 2
fi
checkpoint="$(realpath "$1")"
codec="$(realpath "$2")"
output="$(realpath -m "$3")"
case "$4" in
    base8) branches=3; steps=8 ;;
    dmd4) branches=1; steps=4 ;;
    *) echo "Unknown preset: $4" >&2; exit 2 ;;
esac
[[ ! -e "$output" ]] || { echo "Output exists: $output" >&2; exit 1; }
here="$(cd "$(dirname "$0")" && pwd)"
export PYTHONPATH="$here${PYTHONPATH:+:$PYTHONPATH}"
work="$(mktemp -d "$(dirname "$output")/.onnx-build.XXXXXXXX")"
trap 'echo "Build files retained in $work" >&2' ERR
export PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES=
unset ONNX_REUSE
py="${PYTHON:-python}"
"$py" "$here/onnx/export.py" "$checkpoint" "$work" "$branches"
"$py" "$here/onnx/export_stream.py" "$checkpoint" "$work" "$branches" "$steps"
cp "$codec/"{redae_encoder,redae_decoder}.onnx "$work/"
vocab="$("$py" -c 'from rill_tts_onnx.torch_model.text_encoder import VOCAB_PATH; print(VOCAB_PATH)')"
cp "$vocab" "$work/"
"$py" "$here/onnx/make_manifest.py" "$work" "$4" "$(basename "$checkpoint")"
cp "$here/"{LICENSE,MODEL_LICENSE.md,THIRD_PARTY_NOTICES.md} "$work/"
cp -r "$here/licenses" "$work/"
mv -Tn "$work" "$output"
[[ ! -e "$work" ]] || { echo "Output appeared during export: $output" >&2; exit 1; }
