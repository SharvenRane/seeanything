#!/bin/bash
# Download the exported model files the app loads, and check every file against scripts/models.sha256.
#
#   scripts/get_models.sh [RECIPE ...] [--dir DIR]
#
# RECIPE is edgetam (NPU default, the default here), fp16 (GPU default, MobileSAM masks) or
# int8dyn (CPU default). Files land in DIR (default models/), which git ignores. Push them to a
# phone afterwards with:  spike/push_models.sh <serial> models <recipe>
#
# The files are LiteRT conversions of public checkpoints and keep the upstream licenses:
# OWL-ViT B/32 (Apache 2.0), EdgeTAM (Apache 2.0), MobileSAM (Apache 2.0). See MODELS.md.
# To build them yourself from the original checkpoints instead, see "Export the models" in README.md.
set -euo pipefail

BASE=${SEEANYTHING_MODELS_URL:-https://github.com/SharvenRane/seeanything/releases/download/models-v1}
HERE=$(cd "$(dirname "$0")" && pwd)
MANIFEST=$HERE/models.sha256
DEST=models
RECIPES=()
while [ $# -gt 0 ]; do
  case "$1" in
    --dir) DEST=$2; shift 2 ;;
    -h|--help) sed -n 2,12p "$0"; exit 0 ;;
    *) RECIPES+=("$1"); shift ;;
  esac
done
[ ${#RECIPES[@]} -gt 0 ] || RECIPES=(edgetam)

files_for() {
  case "$1" in
    edgetam) echo owl_image_fp16 owl_text_fp16 edgetam_encoder_fp16 edgetam_decoder_fp16d ;;
    fp16) echo owl_image_fp16 owl_text_fp16 sam_encoder_fp16 sam_decoder_fp16 ;;
    int8dyn) echo owl_image_int8dyn owl_text_int8dyn sam_encoder_int8dyn sam_decoder_int8dyn ;;
    *) echo "unknown recipe '$1' (edgetam, fp16 or int8dyn)" >&2; exit 2 ;;
  esac
}

if command -v sha256sum >/dev/null 2>&1; then SHA="sha256sum"; else SHA="shasum -a 256"; fi
command -v curl >/dev/null 2>&1 || { echo "curl is required" >&2; exit 2; }

mkdir -p "$DEST"
for r in "${RECIPES[@]}"; do
  for stem in $(files_for "$r"); do
    for ext in tflite io.json; do
      name=$stem.$ext
      want=$(awk -v n="$name" '$2 == n {print $1}' "$MANIFEST")
      [ -n "$want" ] || { echo "$name is not in $MANIFEST" >&2; exit 1; }
      if [ -f "$DEST/$name" ] && [ "$($SHA "$DEST/$name" | cut -d' ' -f1)" = "$want" ]; then
        echo "ok      $name"
        continue
      fi
      echo "get     $name"
      curl -fL --retry 3 --progress-bar -o "$DEST/$name.part" "$BASE/$name"
      got=$($SHA "$DEST/$name.part" | cut -d' ' -f1)
      if [ "$got" != "$want" ]; then
        rm -f "$DEST/$name.part"
        echo "checksum mismatch for $name: got $got, want $want" >&2
        exit 1
      fi
      mv "$DEST/$name.part" "$DEST/$name"
    done
  done
done
cp "$HERE/../MODELS.md" "$DEST/MODELS.md"
cp "$HERE/../licenses/Apache-2.0.txt" "$DEST/LICENSE-Apache-2.0.txt"
echo "done: ${RECIPES[*]} in $DEST"
