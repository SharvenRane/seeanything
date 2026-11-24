#!/bin/bash
# Phase 2 phone spike: install the debug APK, push models, run scripted benchmarks, pull JSON.
#
#   spike/run_spike.sh SERIAL MODEL_DIR [--plan quick|full] [--apk PATH] [--source camera|images]
#                      [--frames DIR] [--allow-emulator] [--out DIR]
#
# Safety: a physical phone is only touched when SEEANYTHING_PHONE_GO=yes is set by the owner for
# that run. SERIAL is always explicit. Emulators need --allow-emulator and give functional results
# only (x86, no Snapdragon NPU or GPU), never performance numbers.
#
# Plans (each run: bench mode, masks on, words switch on a schedule, JSON pulled after):
#   quick  60 s each: npu/fp16 camera, images, and camera with masks every 3rd frame, npu/w8a8,
#          gpu/fp16, cpu/int8dyn (about 12 minutes with cool downs)
#   full   quick + a 600 s soak on npu/fp16 camera, masks every 3rd frame, word switch every 30 s
#          (about 25 minutes)
#   retest after the speed fixes, all on the NPU with the FP16 weight recipe in RETEST_VARIANT (default
#          edgetam: float input OWL-ViT fp16, EdgeTAM masks; fp16 = the same detector with MobileSAM): 60 s camera,
#          60 s images, 60 s camera with masks every 3rd frame, then a 300 s camera soak with masks every
#          3rd frame (about 15 minutes with warm up and cool downs)
#   soak   edgetam, thermal_policy adaptive, one 600 s camera run with masks every 3rd frame; run it
#          with the phone UNPLUGGED (charging heat skews the thermal result)
#
# NPU_PERF (sustained, burst, high, default; default sustained) sets the HTP performance mode of every run,
# THERMAL_POLICY (adaptive, off; default adaptive) the app's thermal policy. Every run also logs
# dumpsys battery (temperature, power source) every 30 s into <tag>_battery_temps.txt.
set -euo pipefail
export MSYS_NO_PATHCONV=1
ADB=${ADB:-adb}
PKG=io.github.sharvenrane.seeanything
HERE=$(cd "$(dirname "$0")" && (pwd -W 2>/dev/null || pwd))  # pwd -W: Windows path for adb.exe under Git Bash
SERIAL=${1:?serial required (adb devices -l)}
MODELS=${2:?model dir required}
shift 2
PLAN=quick; APK="$HERE/../app/build/outputs/apk/debug/seeanything-debug.apk"; SOURCE=camera; FRAMES=""; ALLOW_EMU=0
# results folder: an ip:port serial (wireless debugging) has a colon, which a Windows folder name cannot hold
SAFE_SERIAL=$(printf %s "$SERIAL" | tr -c 'A-Za-z0-9._-' _)
OUT="$HERE/results/$(date +%Y%m%d-%H%M%S)-$SAFE_SERIAL"
while [ $# -gt 0 ]; do
  case "$1" in
    --plan) PLAN=$2; shift 2 ;;
    --apk) APK=$2; shift 2 ;;
    --source) SOURCE=$2; shift 2 ;;
    --frames) FRAMES=$2; shift 2 ;;
    --allow-emulator) ALLOW_EMU=1; shift ;;
    --out) OUT=$2; shift 2 ;;
    *) echo "unknown option $1"; exit 2 ;;
  esac
done
a() { "$ADB" -s "$SERIAL" "$@"; }

[ "$(a get-state 2>/dev/null)" = "device" ] || { echo "device $SERIAL not available"; exit 1; }
QEMU=$(a shell getprop ro.kernel.qemu | tr -d '\r')
MODEL=$(a shell getprop ro.product.model | tr -d '\r')
SOC=$(a shell getprop ro.soc.model | tr -d '\r')
if [ "$QEMU" = "1" ] || [[ "$SERIAL" == emulator-* ]]; then
  [ $ALLOW_EMU = 1 ] || { echo "$SERIAL is an emulator; pass --allow-emulator (functional results only)"; exit 1; }
  KIND=emulator
else
  [ "${SEEANYTHING_PHONE_GO:-}" = "yes" ] || { echo "$SERIAL is a physical device ($MODEL, $SOC). Set SEEANYTHING_PHONE_GO=yes only with the owner's go."; exit 1; }
  KIND=phone
fi
mkdir -p "$OUT"
echo "device $SERIAL kind=$KIND model=$MODEL soc=$SOC plan=$PLAN source=$SOURCE" | tee "$OUT/device.txt"
a shell getprop > "$OUT/getprop.txt"

echo "== install"
a install -r -t "$APK" | tail -1
a shell pm grant $PKG android.permission.CAMERA || true

case "$PLAN" in
  quick) RUNS="npu:fp16:60:10:camera npu:fp16:60:10:images npu:fp16:60:10:camera:3 npu:w8a8:60:10:camera gpu:fp16:60:10:camera cpu:int8dyn:60:10:camera" ;;
  full) RUNS="npu:fp16:60:10:camera npu:fp16:60:10:images npu:fp16:60:10:camera:3 npu:w8a8:60:10:camera gpu:fp16:60:10:camera cpu:int8dyn:60:10:camera npu:fp16:600:30:camera:3" ;;
  retest) RV=${RETEST_VARIANT:-edgetam}
          RUNS="npu:$RV:60:10:camera npu:$RV:60:10:images npu:$RV:60:10:camera:3 npu:$RV:300:30:camera:3" ;;
  soak) RUNS="npu:edgetam:600:30:camera:3" ;;
  emu) RUNS="cpu:int8dyn:60:10:images" ;;
  *) echo "plan must be quick, full, retest, soak or emu"; exit 2 ;;
esac
if [ "$PLAN" = soak ]; then
  echo ">> soak plan: run it with the phone UNPLUGGED (no charger, no USB power), on wireless debugging"
  if a shell dumpsys battery | grep -q -E "(AC|USB|Wireless) powered: true"; then
    echo ">> the phone reports it is powered right now: unplug it, then press enter (or ctrl c to stop)"; read -r _
  fi
fi
RECIPES=$(for r in $RUNS; do echo "$r" | cut -d: -f2; done | sort -u | tr '\n' ' ')
if echo "$RUNS" | grep -q images && [ -z "$FRAMES" ] && [ "$SOURCE" != images ]; then
  echo "note: the images run needs frames on the device; pass --frames DIR (COCO val images with cats, cups, books)"
fi
echo "== push models ($RECIPES)"
if [ -n "$FRAMES" ]; then
  bash "$HERE/push_models.sh" "$SERIAL" "$MODELS" $RECIPES --frames "$FRAMES"
else
  bash "$HERE/push_models.sh" "$SERIAL" "$MODELS" $RECIPES
fi

# keep the screen on for the whole spike, restore afterwards
OLD_TIMEOUT=$(a shell settings get system screen_off_timeout | tr -d '\r')
a shell svc power stayon true
a shell settings put system screen_off_timeout 1800000
restore() { a shell svc power stayon false || true; a shell settings put system screen_off_timeout "${OLD_TIMEOUT:-60000}" || true; }
trap restore EXIT
a shell input keyevent KEYCODE_WAKEUP
if a shell dumpsys window | grep -q -E "mDreamingLockscreen=true|mShowingLockscreen=true"; then
  echo "the phone is locked: unlock it on the device, then press enter"; read -r _
fi

# Warm up: the first NPU load compiles each graph on the phone (AI Hub saw 342 s for the SAM encoder),
# and LiteRT caches the result in the app's cache dir. Do it once per NPU recipe before any timing.
for VAR in $(for r in $RUNS; do case "$r" in npu:*) echo "$r" | cut -d: -f2 ;; esac; done | sort -u); do
  echo "== warm up npu/$VAR (on device compilation, up to 15 minutes)"
  a shell am force-stop $PKG
  a logcat -c
  a shell "am start -W -n $PKG/.MainActivity --es backend npu --es variant $VAR --es words 'cup' --es npu_perf ${NPU_PERF:-sustained} --ez selftest true" >/dev/null
  t0=$(date +%s)
  until a logcat -d -s seeanything | grep -q -E "SELFTEST_DONE|SEEANYTHING_ERROR"; do
    [ $(( $(date +%s) - t0 )) -lt 900 ] || { echo "warm up timed out"; break; }
    sleep 10
  done
  a logcat -d -s seeanything | grep -E "loaded|failed|pipeline ready" > "$OUT/warmup_npu_${VAR}.txt" || true
  echo "warm up took $(( $(date +%s) - t0 )) s"; cat "$OUT/warmup_npu_${VAR}.txt" | cut -c1-200
done

# camera runs: everyday objects to put in front of the phone (cup, bottle, book, phone, keys, a plant)
SWITCH="cup|bottle|book|keys,phone|potted plant|cup,bottle,book"
# image runs: words that exist in the pushed COCO frames, so the mask stages are always measured
SWITCH_IMAGES="cat|cup,bottle|person|book,chair|dog|cat,remote control"
n=0
for r in $RUNS; do
  IFS=: read -r BACK VAR DUR EVERY SRC ME <<< "$r"
  ME=${ME:-1}  # mask encoder cadence: every frame, or every ME-th frame
  [ "$SOURCE" = images ] && SRC=images  # --source images forces every run onto the pushed frames
  if [ "$SRC" = images ]; then SW="$SWITCH_IMAGES"; else SW="$SWITCH"; fi
  n=$((n + 1))
  TAG="run${n}_${BACK}_${VAR}_${SRC}_m${ME}_${DUR}s"
  echo "== $TAG"
  if [ "$SRC" = camera ]; then
    echo ">> point the camera at real objects now (a cup, a bottle, a book, a phone or keys, a plant), not a blank surface"
  fi
  a shell am force-stop $PKG
  a logcat -c
  a shell dumpsys battery > "$OUT/${TAG}_battery_before.txt"
  # one quoted string: words with spaces must survive adb's shell join
  a shell "am start -W -n $PKG/.MainActivity --es backend $BACK --es variant $VAR --es source $SRC \
    --es words '${SW%%|*}' --es npu_perf ${NPU_PERF:-sustained} --es thermal_policy ${THERMAL_POLICY:-adaptive} --ez bench true --ei mask_every $ME --ei duration_s $DUR --ei switch_every_s $EVERY \
    --es switch_words '$SW' --es tag $TAG" >/dev/null
  deadline=$(( $(date +%s) + DUR + 180 ))
  next_batt=0
  mid=$(( $(date +%s) + DUR / 2 ))
  shot=0
  while :; do
    if a logcat -d -s seeanything | grep -q "SEEANYTHING_BENCH_DONE"; then break; fi
    if a logcat -d -s seeanything | grep -q "SEEANYTHING_ERROR"; then echo "app reported an error"; break; fi
    if [ $shot = 0 ] && [ "$(date +%s)" -ge $mid ]; then
      a exec-out screencap -p > "$OUT/${TAG}_screen.png" || true
      a shell dumpsys meminfo $PKG > "$OUT/${TAG}_meminfo.txt" || true
      shot=1
    fi
    if [ "$(date +%s)" -ge $next_batt ]; then
      { echo "t=$(date +%H:%M:%S)"; a shell dumpsys battery | grep -E "temperature|health|status|powered|level" || true; } >> "$OUT/${TAG}_battery_temps.txt"
      next_batt=$(( $(date +%s) + 30 ))
    fi
    [ "$(date +%s)" -lt $deadline ] || { echo "timed out waiting for $TAG"; break; }
    sleep 5
  done
  a logcat -d > "$OUT/${TAG}_logcat.txt"
  a shell dumpsys thermalservice > "$OUT/${TAG}_thermal.txt" || true
  a shell dumpsys battery > "$OUT/${TAG}_battery_after.txt"
  MSYS_NO_PATHCONV=1 a pull "/sdcard/Android/data/$PKG/files/bench/$TAG.json" "$OUT/$TAG.json" >/dev/null 2>&1 || echo "no JSON for $TAG"
  [ -s "$OUT/$TAG.json" ] || echo "WARNING: $TAG.json is missing or empty in $OUT"
  grep -E "FATAL EXCEPTION|SIGSEGV|SIGABRT" "$OUT/${TAG}_logcat.txt" | head -3 || true
  a shell am force-stop $PKG
  if [ "$KIND" = phone ]; then echo "cool down 90 s"; sleep 90; fi
done
echo "results in $OUT"
ls -1 "$OUT"
