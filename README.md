<p align="center"><img src="docs/img/banner.png" alt="seeanything: type any word, the phone finds it and outlines it" width="100%"></p>

# seeanything

Type any word and your Android phone finds that object in the camera view and outlines it. Everything
runs on the phone, offline, on the Snapdragon NPU. There is no fixed class list and no retraining: a new
word costs one pass of a small text model (about 1.3 ms).

It is a reference app and toolkit for open vocabulary detection plus segmentation on a phone:

* **OWL-ViT B/32** finds boxes for the words you type. Its image tower and its text tower are exported
  as two separate graphs, and the prompt head (one dot product per patch and word) runs in Kotlin, so
  any word works at runtime.
* **EdgeTAM** (image mode) turns each box into a mask outline. MobileSAM is the fallback.
* **LiteRT** runs the graphs on the Qualcomm NPU through its CompiledModel API, with GPU and CPU fallback.
* A **Python export toolkit** converts the public checkpoints to LiteRT (FP32, FP16, INT8) and reports
  how much each conversion changes the answers, image by image.

Everyday uses: finding your keys or glasses on a cluttered desk, checking whether a cup is in view for
someone with low vision, or as a starting point for your own on device open vocabulary app.

## Measured on a phone

Samsung Galaxy S24+ (Snapdragon 8 Gen 3, Hexagon V75 NPU), inside the app, 2026-11-23. All four graphs
ran on the NPU with no CPU fallback. Medians from the app's benchmark JSON (`docs/STATUS.md` has the raw
runs and the full log).

| stage | first build | now (default `edgetam` recipe) |
|---|---|---|
| detector, OWL-ViT image tower (FP16) | 108 ms | **23.9 ms** |
| mask encoder | 609 ms (MobileSAM) | **23.6 ms** (EdgeTAM) |
| mask decoder, per object | 25 ms | **5.2 ms** |
| live camera, masks on | 6.6 fps | **14.8 fps** |
| 300 s run, first and last minute | 6.6 / 6.6 fps | 14.8 / 14.9 fps |
| peak memory (PSS) | 626 MB | 593 to 615 MB |

Those runs used the NPU's burst mode with the phone plugged in, and the battery reached 56 C. The app
now defaults to sustained mode with a thermal policy that limits work instead. In a 10 minute camera
run, unplugged, with that policy: about 19.5 fps for the first 80 s, about 8.5 fps for most of the
run, 5.8 fps in the last minute, battery 34 C to 45 C, Android thermal status never above 2 (moderate),
peak PSS 638 MB. **Expect 6 to 9 fps in long sessions** until the throttle thresholds are tuned.

Accuracy checks (details in `docs/STATUS.md`):

| check | result |
|---|---|
| EdgeTAM masks vs COCO ground truth, 43 boxes, CPU | mean IoU 0.830 (MobileSAM 0.816) |
| FP16 graphs on the S24 NPU vs the PyTorch FP32 reference, 30 COCO images | mask IoU 0.985, 0 of 30 images with a real answer change (6 differ only by boxes near the 0.10 score threshold used for this check; the app draws from 0.16 by default) |
| INT8 (w8a8) detector on the same images | 28 of 30 answers changed, so INT8 is an option, not the default |
| OWL-ViT wrappers vs Hugging Face `OwlViTForObjectDetection` | logits within 3.8e-6, identical boxes |

Per graph timings from Qualcomm AI Hub profiles of the same `.tflite` files on a cloud Galaxy S24 are in
`docs/STATUS.md` and `docs/results/aihub/` (text tower 1.26 ms, EdgeTAM decoder 5.50 ms, INT8 detector
9.69 ms).

## Supported devices

| device | status |
|---|---|
| Snapdragon 8 Gen 3 phones (Galaxy S24 family) | tested: NPU path, numbers above |
| other Android 12+ arm64 phones | should run on CPU (and GPU where LiteRT accepts a graph); untested and slow. The APK only packs the Hexagon V75 NPU libraries; adding other Snapdragon generations is a one line change in `app/build.gradle.kts` |
| Android emulator (x86_64) | functional checks only, CPU, no performance meaning |

Minimum Android version: 12 (API 31), which LiteRT's NPU path needs.

## Quick start

You need `adb`, a USB or wireless debugging connection to the phone, and about 400 MB free on it.

```bash
# 1. models (about 335 MB for the default recipe, checked against scripts/models.sha256)
bash scripts/get_models.sh edgetam

# 2. app: the APK from the Releases page, or build it (next section)
adb install seeanything-release.apk

# 3. push the models into the app's private folder and start it
bash spike/push_models.sh <serial> models edgetam
adb shell am start -n io.github.sharvenrane.seeanything/.MainActivity --es words "cup,keys"
```

Type words into the box at the top, separated by commas. Find `<serial>` with `adb devices -l`.
Other recipes: `fp16` (MobileSAM masks) and `int8dyn` (the CPU default); pass them to both scripts.

Launch options are intent extras, all optional (full list at the top of `MainActivity.kt`):
`backend` (npu, gpu, cpu), `variant` (recipe), `words`, `masks` (true or false), `mask_every` (run the
mask encoder every Nth frame), `npu_perf` (sustained, burst, high), `thermal_policy` (adaptive, off).

## Build

Requirements: JDK 17 and the Android SDK (platform 36). Windows, macOS and Linux all work.

```bash
cd app
./gradlew testDebugUnitTest      # 45 JVM unit tests
./gradlew assembleDebug          # app/build/outputs/apk/debug/seeanything-debug.apk
./gradlew assembleRelease        # app/build/outputs/apk/release/seeanything-release.apk
```

* **Release signing:** put a `keystore.properties` next to `app/build.gradle.kts` with `storeFile`,
  `storePassword`, `keyAlias` and `keyPassword`. Without it, `assembleRelease` gives an unsigned APK.
  Git ignores the file.
* **Without the Qualcomm runtime:** `./gradlew assembleRelease -Pqnn=false` leaves out the proprietary
  QNN libraries (see Licenses). The app then runs on GPU or CPU only.
* The release APK is about 72 MB; 90 MB of the uncompressed native code is Qualcomm's on device graph
  compiler. Model files are never inside the APK.
* The first launch of each recipe compiles the graphs for the NPU on the phone (up to a few minutes)
  and LiteRT caches the result.

## Export the models yourself

The prebuilt files come from the toolkit in `toolkit/`. To rebuild them from the original checkpoints
(Linux, CPU is enough, about an hour; so far this has only been run in the original build container,
so expect to adjust versions):

```bash
pip install -e "toolkit[test]"
pip install git+https://github.com/ChaoningZhang/MobileSAM.git        # Apache 2.0
git clone https://github.com/facebookresearch/EdgeTAM work/EdgeTAM     # code and checkpoint, Apache 2.0
pip install -e work/EdgeTAM
# OWL-ViT and MobileSAM graphs (fp16, int8dyn recipes); calibration images: COCO coco128
python -m seeanything_export.export --what all --variants fp16,int8dyn --out out/models --work work \
    --calib <coco128 images folder>
# EdgeTAM encoder and decoder (edgetam recipe)
python -m seeanything_export.export_fast --steps export --out out/models_fast --tmp out/fp32 \
    --work work --edgetam work/EdgeTAM --calib <coco128 images folder>
```

The tokenizer files the export writes (`vocab.json`, `merges.txt`) ship in the app gzipped as
`app/src/main/assets/tokenizer/*.gzip`.

The calibration and evaluation data are public COCO images (coco128 for calibration, val2017 for the
checks). `toolkit/src/seeanything_export/drift.py` produces the per image drift report and
`spike/run_spike.sh` runs the scripted phone benchmarks used for the tables above.

## Tests

```bash
cd app && ./gradlew testDebugUnitTest                       # tokenizer, prompt head, masks, quantization, thermal policy
pip install numpy pytest && PYTHONPATH=toolkit/src pytest toolkit/tests   # matcher and statistics
```

The Kotlin CLIP tokenizer is checked against Hugging Face token ids on 40 texts, and the Kotlin prompt
head against the Python head on a golden case. CI runs both on every push.

## Limits

* OWL-ViT B/32 knows object names, not long descriptions. "mug" works; "the blue mug next to the
  laptop" does not. Small objects are weak at its 768 px input with 32 px patches.
* Speed drops to about 8 fps once the phone is warm (see above).
* Look alike objects score low but not zero: in a live S24 test a mouse and a keyboard scored 0.11 to
  0.25 as "remote control". The default cutoff is 0.16; the slider under the word box moves it between
  0.05 and 0.60. On 466 COCO images with 15 everyday words, 0.16 gives precision .67 and recall .49
  (0.10 finds more and draws twice the wrong boxes; 0.20 is cleaner and misses more). Per word cutoffs
  did not beat one shared cutoff on held out images.
* "phone" also fires on screens, clocks and other dark rectangles, sometimes above 0.5; no cutoff fixes
  that. "mouse" means the animal to OWL-ViT, so the app prompts it as "computer mouse" (1 of 42 mice
  found before, 39 of 42 after).
* Boxes can blink between frames: in public desk and kitchen clips 8 to 11% of boxes on a still scene
  were gone by the next sampled frame. Holding a box for a frame or two is on the list.
* Masks are recomputed for the top 4 boxes; nothing tracks objects between frames yet.
* Models are installed over `adb`; there is no in app download yet.
* The GPU path is unproven: the TFLite GPU delegate rejected these transformer graphs in AI Hub profiles.
* Only one phone model has been measured.

## Licenses

* App code and toolkit: MIT (`LICENSE`).
* Model weights keep their own licenses, all Apache 2.0 for the files `get_models.sh` downloads:
  OWL-ViT B/32 (Google), EdgeTAM (Meta), MobileSAM. The CLIP tokenizer vocabulary is MIT (OpenAI).
  `MODELS.md` lists each source, the license check, and what was changed.
* The APK includes Qualcomm's QNN runtime, which is under Qualcomm's own license: it may only be
  distributed inside an application, and it lists uses it does not allow. Details in `MODELS.md`.
  Build with `-Pqnn=false` to leave it out.
* Weights under research only or AGPL terms (YOLOE, MobileCLIP, EdgeSAM) are never bundled.

## Related

[exportdiff](https://github.com/SharvenRane/exportdiff) measures how often a model's answer changes
after export, image by image. Its matcher and statistics are vendored in `toolkit/.../diff/`.
