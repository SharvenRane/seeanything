# seeanything: status after phase 1 (2026-11-22)

Phase 1 is everything that does not need the owner's phone. It ran on the build server (Docker,
8 CPUs, 12 GB), on this PC (Gradle assembleDebug, a headless emulator for functional checks only),
and on a cloud Samsung Galaxy S24 in Qualcomm AI Hub (real Snapdragon 8 Gen 3 silicon, profiling
and inference jobs). No physical phone was touched.

Working name check (2026-11-22): no Play listing titled SeeAnything or See Anything; on GitHub only
zero star repos use the name, but a small `SeeAnything` organisation exists (website repo, 3
commits) and seeanything.org is taken. Usable for a repo under the owner's account; if a fully
clean name is wanted, three alternatives with no Play title match and only 0 to 2 star GitHub
repos on the same day: **typeseek**, **spotword**, **findframe**. Not checked against trademarks
or domains.

## What works

* **Runtime text prompts on device, no re export.** OWL-ViT B/32 (Apache 2.0) is exported as two
  graphs: an image tower that outputs per patch class embeddings, logit shift, logit scale and
  boxes, and a text tower that turns 16 CLIP token ids into one embedding. The prompt dependent
  head is one dot product per patch and word, done in Kotlin (`core/OwlPost.kt`), the same math as
  `OwlViTClassPredictionHead`. Any typed word works; a new word costs one text tower run (1.26 ms
  on the S24 NPU in FP16, AI Hub) and switching back to a cached word is free.
* **Wrappers proven equal to upstream** (`toolkit/.../check.py`, 3 COCO images): OWL-ViT logits
  within 3.8e-6 of `OwlViTForObjectDetection`, boxes identical; MobileSAM low resolution mask logits
  within 1.5e-5 of `SamPredictor.predict(box=..., multimask_output=False)`.
* **Export toolkit** (`toolkit/`): LiteRT via litert-torch 0.10.0 (the renamed ai-edge-torch, which
  is deprecated on PyPI since 2026-01-29) in FP32, FP16 weights (float casting), int8 dynamic,
  static w8a16 and static w8a8 (ai-edge-quantizer 0.10.1, 128 coco128 calibration images, a
  separate word list for the text tower), ONNX FP32 of every graph as the ONNX Runtime fallback,
  and a `.io.json` sidecar per file with the integer I/O scale and zero point (LiteRT's Kotlin
  `TensorType` does not expose quantization parameters, so the app reads the sidecar).
* **Drift report** (`toolkit/.../drift.py`) reusing exportdiff's Hungarian matcher, noise floor,
  hard flip rule, probe set and exact intervals (vendored in `toolkit/.../diff/`, its own tests
  copied), plus mask IoU agreement (isolated on ground truth boxes, and pipeline end to end).
* **On device numbers without the owner's phone**: every exported graph profiled on a cloud
  Samsung Galaxy S24 (Snapdragon 8 Gen 3) in Qualcomm AI Hub with NPU (TFLite QNN delegate), GPU and
  CPU compute units, plus op level placement (which ops fall back to CPU).
* **Android app** (`app/`, Kotlin, CameraX 1.7.0, LiteRT 2.4.0 CompiledModel API): live preview, a
  word box (comma separated words), the detector every frame, MobileSAM masks for the top 4 boxes,
  outlines and labels, a HUD with fps and per stage ms. NPU then GPU then CPU fallback per graph,
  with the Qualcomm NPU runtime (`litert-npu-runtime-qualcomm` 2.4.0 plus QAIRT `qnn-runtime`
  2.52.0, matching LiteRT's QAIRT pin, Hexagon V75 only). Optional YOLOE backend is a stub.
  `./gradlew assembleDebug` builds `app/build/outputs/apk/debug/seeanything-debug.apk` (about
  120 MB, 90 MB of it libQnnHtpPrepare for on device NPU compilation; `-Pqnn=false` drops QNN).
* **Unit tests**: 29 JVM tests pass (`./gradlew testDebugUnitTest`): the Kotlin CLIP tokenizer
  matches Hugging Face ids on 40 golden texts (accents, emoji, apostrophes, truncation), the
  Kotlin head and decode match the Python head on a golden case, plus NMS, IoU, preprocessing
  layout and padding, mask outlines, quantize and dequantize rounding, stats, LRU cache, JSON.
* **Headless emulator functional pass** (Android 16 x86_64 AVD `seeanythingtest`, no window): the
  app loads the models, finds both cats and both remotes in COCO image 39769 with mask outlines
  (`docs/img/emulator_cats_cpu_int8dyn.png`), the integer I/O w8a16 recipe gives the same
  answers, the live CameraX path ran 297 frames from the emulated camera, scripted word switches
  landed every time, no crash in logcat. Emulator latency is x86 CPU and is **not** a performance
  result.
* **Phase 2 spike kit** (`spike/run_spike.sh`, `spike/push_models.sh`,
  `toolkit/.../spike_report.py`): installs the debug APK over adb, pushes the models, runs scripted
  benchmarks (per stage latency, fps per 10 s window, word switch latency, PSS memory, thermal
  status, a mid run screenshot and meminfo), pulls the JSON, and grades it against the deep check
  table. Refuses a physical phone unless `SEEANYTHING_PHONE_GO=yes` is set for that run. Tested end
  to end on the emulator.

## Numbers

PLACEHOLDER_NUMBERS

## What is stubbed or not done

* **No phone numbers inside the app yet.** All S24 numbers below are AI Hub profiles of the same
  .tflite files through the TFLite QNN delegate. The app uses LiteRT's CompiledModel NPU path (QNN
  HTP through LiteRT's dispatch library), which is close but not the same code path. Phase 2
  measures inside the app.
* **NPU path in the app is wired but unproven.** `Environment.create(BuiltinNpuAcceleratorProvider)`,
  `Accelerator.NPU` with CPU fallback disabled, then GPU, then CPU, and the QAIRT libraries are in
  the APK. On the emulator NPU and GPU fail to compile (expected on x86) and CPU takes over. JIT
  NPU compilation on first run, its cache, and whether the w8a8 graph compiles under LiteRT's own
  compiler plugin are phase 2 questions.
* **GPU path is unproven.** AI Hub's `--compute_unit gpu` placed every OWL-ViT layer on CPU for the
  FP16 weight cast graphs (578 ms) and only 24 of 823 SAM encoder layers on GPU. The FP32 graphs
  did the same (OWL-ViT image 580 ms, text 7.2 ms, all on CPU), so the TFLite GPU delegate in AI Hub
  takes none of these transformer graphs whatever the precision. LiteRT's newer ML Drift GPU
  accelerator (what the app's `Accelerator.GPU` uses) may behave differently; phase 2 records which
  backend each graph actually compiled on (`active_backends` in the bench JSON).
* **YOLOE fast path** is an interface stub (`YoloeDetector`), never bundled (AGPL 3.0 weights,
  MobileCLIP text encoder under Apple research only terms).
* **EdgeTAM** (tracking between detector frames) is not exported; masks are recomputed per frame
  for the top 4 boxes and nothing tracks between frames.
* **Static INT8 text towers** (w8a16, w8a8) abort in the desktop LiteRT interpreter and fail on the
  S24 QNN delegate. The text tower stays FP16 in every NPU recipe: it runs once per new word.
* **The w8a16 MobileSAM decoder is numerically broken** (mask IoU about 0.51 against the
  reference). The quantizer's own per tensor validation puts the first collapse in the box
  positional encoding at the graph's start (cosine about 0.31). Keeping LayerNorm, softmax,
  GELU or the transposed convolutions float does not help. The decoder stays FP16 (4.05 ms per
  object on the S24 NPU). The fix to try: compute the two corner embeddings in Kotlin and feed
  them to the decoder instead of the raw box.
* **Static INT8 MobileSAM encoders are not usable**: w8a8 fails in the desktop interpreter (a DIV
  with a zero quantized divisor; keeping DIV and SQRT float makes it run but mask IoU drops to
  0.55) and w8a16 fails in the QNN delegate.
* **ONNX Runtime fallback**: FP32 .onnx of every graph is exported and timed on desktop CPU only;
  the app has no ONNX Runtime backend.
* **Preprocessing parity**: the app resizes with Android's filtered bitmap scaling, the toolkit
  with OpenCV bilinear. On the emulator the same boxes come out with scores 0.05 to 0.08 apart on
  the cats image; one word near the 0.10 threshold (couch, 0.12) appears only on Android.
* **No README, no demo video, no GitHub repo, no push.** Local git only, per the brief.

## Risks

1. **The mask encoder is the bottleneck.** MobileSAM's TinyViT encoder runs once per frame when
   masks are on and keeps 70 layers on CPU on the S24 NPU (199 ms in FP16). The 70 are 40 RESHAPE
   and 20 TRANSPOSE from TinyViT's rank 6 window partition plus 10 FULLY_CONNECTED. Rewriting the
   partition in rank 4 tensors (`wrappers.py`, `load_mobilesam(rank4=True)`, numerically identical,
   max difference 0.0) put all 833 layers on the NPU, but the FP16 encoder still takes **155.9 ms**
   (AI Hub, S24; first load with on device compilation 342 s). The w8a8 rank 4 encoder runs in
   63.8 ms fully on the NPU, but static INT8 encoders lose too much mask accuracy (above). So masks
   on every frame cannot reach 15 fps with MobileSAM at 1024 px: masks have to run at a lower
   cadence (encoder every few frames, decoder per object on the newest boxes), on tap, at a smaller
   encoder input, or with a faster mask model (EdgeTAM's RepViT encoder is the next candidate).
2. **w8a16 is not the NPU friendly precision for these graphs** with ai-edge-quantizer 0.10.1 and
   the TFLite QNN delegate: all 77 OWL-ViT FULLY_CONNECTED ops with int16 activations fell back to
   CPU (8.3 s). Qualcomm's own published 15.7 ms w8a16 OWL-ViT used their quantizer and QNN
   context binaries, not this path. w8a8 runs fully on the NPU (9.7 ms) but its drift decides
   whether it can be the default (see the drift table).
3. **OWL-ViT B/32 accuracy is modest** and small objects are weak at 768 px with 32 px patches; the
   pitch must be "any object name", not "anything you can describe".
4. **Thermal and memory** are unmeasured on a real phone: AI Hub peak memory estimates are 300 to
   350 MB for the OWL-ViT image tower alone, and the emulator run peaked at 613 MB PSS with the
   int8dyn CPU recipe, close to the 600 MB go line.
5. **Proprietary runtime in the APK**: the QAIRT libraries carry Qualcomm's license; fine for a
   private debug APK, to be reviewed before any public release.
6. **Google could ship typed find in Lookout or Gallery** (deep check section 1); unchanged.

## Phase 2: exact steps (needs the owner's go)

What the owner does: say go, plug in or pair the S24, unlock it when the script asks, and put a few
everyday objects in front of the camera for the camera runs (a cup, a bottle, a book, a phone or
keys, a plant). About 25 minutes with the full plan. Nothing is installed from Play; the debug APK
is sideloaded and can be removed afterwards with `adb uninstall io.github.sharvenrane.seeanything`.

1. Build (already done once, repeat after any change), from `app/`:
   `./gradlew.bat --no-daemon --max-workers=3 assembleDebug` gives
   `app/build/outputs/apk/debug/seeanything-debug.apk`.
2. Model bundle on the PC: `spike/bundle/models` (copied from the build server,
   `/srv/mistiq/agent/seeanything-dev/out/phase2_bundle/`, with the `.io.json` sidecars) and
   `spike/bundle/frames` (9 COCO val2017 images with cats, cups, bottles, books, dogs, chairs,
   remotes, people). Git ignores the model files.
3. Find the serial: `adb devices -l` (the S24 shows as `SM-S926U1`; over wireless debugging the
   serial looks like `adb-R5CX22EK2HE-..._adb-tls-connect._tcp`).
4. Run, from the repo root in Git Bash, with the owner's go for that run:
   `SEEANYTHING_PHONE_GO=yes ADB="$LOCALAPPDATA/Android/Sdk/platform-tools/adb.exe" bash spike/run_spike.sh <serial> spike/bundle/models --plan full --frames spike/bundle/frames`
   The script installs the APK, grants the camera permission, pushes the w8a8, fp16 and int8dyn
   recipes and the frames, keeps the screen on, and runs: npu/w8a8 camera 60 s, npu/w8a8 images
   60 s (masks always exercised), npu/fp16 camera 60 s, gpu/fp16 camera 60 s, cpu/int8dyn camera
   60 s, then a 600 s npu/w8a8 soak with a word switch every 30 s, with 90 s cool downs. Results go
   to `spike/results/<timestamp>-<serial>/` (one JSON per run, logcat, meminfo, thermal, battery,
   a mid run screenshot).
5. Grade: copy the results folder to the build server and run
   `python -m seeanything_export.spike_report <folder> --out report.md` in the container (no Python
   on the PC). It fills the deep check table: detector p50 (go 25 ms or less), mask per object p50
   (go 8 ms or less), word switch to first frame (go under 150 ms), end to end fps (go 15 or more),
   fps in the last minute of the soak (go 12 or more), peak PSS (go 600 MB or less).
6. Read `active_backends` and `fallback_notes` in each JSON first: if the NPU did not compile a
   graph under LiteRT, the numbers are GPU or CPU numbers and the AI Hub figures above are the only
   NPU evidence until that is fixed.
7. Clean up: `adb uninstall io.github.sharvenrane.seeanything` (removes the models too) if the
   owner wants the phone back to how it was.

Work to do before or during phase 2, in order of value: ship the rank 4 TinyViT encoder in the
app bundle if its AI Hub profile confirms the CPU fallback is gone; move the box positional
encoding out of the MobileSAM decoder and retry w8a8 or w8a16 there; export EdgeTAM for tracking
between detector frames; then a README with the demo video, and only then a public repo.
