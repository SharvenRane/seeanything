#!/bin/bash
# Push exported models (and optional test frames) into the app's private external folder.
#
#   spike/push_models.sh SERIAL MODEL_DIR RECIPE [RECIPE ...] [--frames DIR]
#
# SERIAL is required (never defaults to "whatever device is attached"). RECIPE is one of
# fp32 fp16 int8dyn w8a16 w8a8 fp16i8 edgetam; the mixed recipes pull the files the app's ModelStore.RECIPES names.
set -euo pipefail
export MSYS_NO_PATHCONV=1  # Git Bash on Windows would rewrite /sdcard paths
ADB=${ADB:-adb}
PKG=io.github.sharvenrane.seeanything
SERIAL=${1:?serial required, see adb devices}
SRC=${2:?model dir required}
shift 2
FRAMES=""
RECIPES=()
while [ $# -gt 0 ]; do
  case "$1" in
    --frames) FRAMES=$2; shift 2 ;;
    *) RECIPES+=("$1"); shift ;;
  esac
done
[ ${#RECIPES[@]} -gt 0 ] || { echo "name at least one recipe"; exit 2; }

files_for() {
  case "$1" in
    w8a16) echo owl_image_w8a16 owl_text_fp16 sam_encoder_w8a16 sam_decoder_fp16 ;;
    w8a8) echo owl_image_w8a8 owl_text_fp16 sam_encoder_fp16 sam_decoder_fp16 ;;
    fp16i8) echo owl_image_fp16i8 owl_text_fp16 sam_encoder_fp16i8 sam_decoder_fp16 ;;
    edgetam) echo owl_image_fp16i8 owl_text_fp16 edgetam_encoder_fp16i8 edgetam_decoder_fp16d ;;
    *) echo owl_image_$1 owl_text_$1 sam_encoder_$1 sam_decoder_$1 ;;
  esac
}

DEST=/sdcard/Android/data/$PKG/files
# let the app create its own folders (folders made by the adb shell user are not listable by the app)
if ! "$ADB" -s "$SERIAL" shell ls -ld $DEST/models 2>/dev/null | grep -q -v "shell "; then
  "$ADB" -s "$SERIAL" shell rm -rf $DEST/models $DEST/frames $DEST/bench >/dev/null 2>&1 || true
  "$ADB" -s "$SERIAL" shell am start -W -n $PKG/.MainActivity --ez prepare true >/dev/null
  for i in $(seq 1 20); do "$ADB" -s "$SERIAL" shell ls -d $DEST/models >/dev/null 2>&1 && break; sleep 1; done
fi
for r in "${RECIPES[@]}"; do
  for f in $(files_for "$r"); do
    for ext in tflite io.json; do
      [ -f "$SRC/$f.$ext" ] || { echo "missing $SRC/$f.$ext"; exit 1; }
      remote_size=$("$ADB" -s "$SERIAL" shell stat -c %s "$DEST/models/$f.$ext" 2>/dev/null | tr -d '\r' || true)
      local_size=$(stat -c %s "$SRC/$f.$ext")
      if [ "$remote_size" = "$local_size" ]; then echo "up to date $f.$ext"; continue; fi
      "$ADB" -s "$SERIAL" push "$SRC/$f.$ext" "$DEST/models/" >/dev/null && echo "pushed $f.$ext"
    done
  done
done
if [ -f "$(dirname "$0")/../MODELS.md" ]; then "$ADB" -s "$SERIAL" push "$(dirname "$0")/../MODELS.md" "$DEST/models/" >/dev/null; fi
if [ -n "$FRAMES" ]; then
  for f in "$FRAMES"/*.jpg "$FRAMES"/*.png; do
    if [ -f "$f" ]; then "$ADB" -s "$SERIAL" push "$f" "$DEST/frames/" >/dev/null; echo "frame $(basename "$f")"; fi
  done
fi
exit 0
