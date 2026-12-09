# seeanything: development log

This is the running engineering log from the build (phase 1 on 2026-11-22, phone tests on 2026-11-23). Some sections describe plans that later sections supersede; the measured S24+ results are at the bottom. Start with the README for the current state.

## Phase 1 status (2026-11-22)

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

## Speed fixes (2026-11-23): what changed and what to expect

Baseline on the owner's S24+ the same day (`spike/results/20261123-130228-*`, NPU fp16 recipe): 6.6 fps
in every camera run, `owl_image` p50 108 ms, `sam_encoder` 609 ms, `sam_decoder_per_object` 25 ms; the
600 s soak (run 7) held 6.6 fps to the end with a peak PSS of 626 MB. Plan and sources:
`docs/research/speed-and-quality-2026-11-23.md`. Five changes landed, in this order:

1. **NPU performance mode.** Every NPU graph now gets `CompiledModel.QualcommOptions` (LiteRT 2.4.0
   Kotlin API, checked in the AAR's classes): HTP `SUSTAINED` by default since the thermal soaks (burst was the first default), `burst`, `high` or `default`
   through the `npu_perf` intent extra (and `NPU_PERF` in the spike script), QNN log level error. This
   should remove the `Null Qualcomm options` line from logcat. The bench JSON records `npu_perf`.
2. **Cheap input path.** Int8 image inputs are packed through a 256 entry lookup table (no floats, no
   doubles, no allocation); this covers the w8a8 detector (its 118 ms preprocess) and new byte pixel
   graphs (`*_fp16i8`: int8 input holding byte minus 128, scaled inside the graph, FP16 weights). One
   rotate plus scale bitmap step per model input into reused bitmaps and pixel arrays, the camera frame
   copied into one reused bitmap. GPU runs now read their outputs inside the timed run, so `owl_image`
   on the GPU is real time instead of 1 ms. `owl_image_native` records LiteRT's own inference time.
3. **Mask decoder.** The image embedding (and for EdgeTAM the two feature maps) is written once per
   mask frame instead of once per object. A 4 box decoder exists and works (identical masks), but on
   the S24 NPU it took 46.9 ms (MobileSAM) and 48.9 ms (EdgeTAM) per call against 4.05 ms and 5.50 ms
   for one box, so the recipes keep the single box decoders; the app picks the batch size from the box
   input shape, so either file works.
4. **Two threads.** The camera thread copies, rotates, scales and packs into one of three reused slots;
   the inference thread (display priority) only writes tensors and runs models. A waiting frame is
   replaced by a newer one, so latency never grows; `frames_dropped` is in the bench JSON.
5. **EdgeTAM masks** (Apache 2.0 code and checkpoint, `MODELS.md`). New NPU default recipe `edgetam`:
   `owl_image_fp16`, `owl_text_fp16`, `edgetam_encoder_fp16`, `edgetam_decoder_fp16d`, all float input,
   packed into the reused float buffers on the camera thread. MobileSAM stays selectable as `variant=fp16`
   (same detector, with the app side fixes above). `variant=fp16i8` (byte input graphs) is experimental.

**Byte input graphs do not compile on the phone (first retest, 2026-11-23).** Under LiteRT on the S24,
`owl_image_fp16i8` and `edgetam_encoder_fp16i8` both log `NPU failed: LiteRtException: Failed to compile
model` during warm up, while the float input graphs compile. Likely cause: the graph starts with a plain
int8 to float32 `CAST` (an int8 tensor with no quantization parameters). It is the one layer AI Hub
put on CPU for both files (`aihub layers`: CPU `CAST` 1, everything else NPU), and the app disables CPU
fallback, so LiteRT's Qualcomm plugin has nothing to run it on. Untested idea for later: declare the
input as a real quantized int8 tensor (scale 1/255, zero point minus 128) followed by `DEQUANTIZE`,
which the HTP does take (the w8a8 graphs start that way and compile). Until then the float path is the
only NPU path; the lookup table packing still serves the w8a8 recipe.

Export and checks ran on the build server (`toolkit/.../export_fast.py`, report in
the build server, not committed):

| check | result |
|---|---|
| EdgeTAM wrappers vs the upstream `SAM2ImagePredictor` (PyTorch, 3 images) | embedding max diff 2.2e-5, mask logit max diff 1.2e-4 |
| MobileSAM 4 box decoder vs single box decoder (PyTorch) | max diff 2.9e-4 |
| `edgetam_encoder_fp16` (float input, the recipe's file) vs PyTorch | max abs feature diff 0.018 (FP16 weights), mask IoU mean 0.9992, vs ground truth 0.830 |
| `owl_image_fp16i8` vs `owl_image_fp16` (LiteRT CPU, 12 COCO images) | class embedding cosine at least 0.9999999, box max diff 1.0e-4 |
| MobileSAM byte pixel encoder vs PyTorch, mask IoU (43 objects) | mean 0.9997 |
| EdgeTAM `fp16d` LiteRT vs EdgeTAM PyTorch, mask IoU | mean 0.999, 5th percentile 0.997 |
| mask IoU against COCO ground truth, same 43 boxes | **EdgeTAM 0.830** (5th pct 0.650), MobileSAM 0.816 (5th pct 0.690) |
| EdgeTAM decoder without the dynamic multimask switch, vs ground truth | 0.807, so the app uses the switch (`fp16d`) |

AI Hub profiles on the cloud S24 (Snapdragon 8 Gen 3, TFLite QNN delegate, burst):

| graph | ms | layers |
|---|---|---|
| `owl_image_fp16` (float input, phase 1) | 24.41 | NPU 790 |
| `owl_image_fp16i8` | 25.53 | NPU 792, CPU 1 (the input cast) |
| `edgetam_encoder_fp16i8` | **19.53** | NPU 408, CPU 1 (the input cast) |
| `edgetam_encoder_fp16` (float input, the recipe's file) | **16.58** | NPU 406 |
| `edgetam_decoder_fp16d` (one box) | **5.50** | NPU 437 |
| `edgetam_decoder_fp16` (one box, no switch) | 5.16 | NPU 409 |
| `edgetam_decoder_fp16b4n` (4 boxes, no switch) | 48.94 | NPU 449 |
| `edgetam_decoder_fp16b4` (4 boxes, with switch) | failed to invoke | |
| `sam_encoder_fp16i8` (MobileSAM, rank 4) | 146.12 | NPU 835, CPU 1 |
| `sam_decoder_fp16b4` (MobileSAM, 4 boxes) | 46.94 | NPU 449 |

**Expected on the phone (expectations only, not measured yet; the retest decides):**

| number | today | expected after the fixes |
|---|---|---|
| `owl_image` p50 | 108 ms | 25 to 45 ms |
| `owl_preprocess` (tensor write on the inference thread) | 15 ms | about 3 to 6 ms (7 MB of floats, no packing any more); packing moves to `prepare` on the camera thread, 10 to 25 ms, overlapped |
| `text_encode` | 9 ms | 2 to 4 ms |
| `sam_encoder` p50 | 609 ms (MobileSAM) | 20 to 40 ms (EdgeTAM, plus writing 12 MB of float pixels); about 150 ms with MobileSAM (`fp16`) |
| `sam_decoder_per_object` p50 | 25 ms | 6 to 9 ms (EdgeTAM, one box per call) |
| `sam_decoder_write` per mask frame | (inside the per object time) | 5 to 15 ms: EdgeTAM's three feature maps are 13 MB of floats read back and written once |
| camera fps, masks every 3rd frame | 6.6 | 15 to 22 |
| camera fps, masks every frame | not measured with real objects | 9 to 13 |
| fps in the last minute of the 300 s soak | 6.6 (600 s run) | 12 or more if burst does not throttle; if it does, rerun the soak with `NPU_PERF=sustained` |
| peak PSS | 626 MB | about 600 MB: no per frame bitmaps or pixel arrays any more, but three float slots hold about 60 MB |

The first launch of each new recipe compiles its graphs on the phone again (new files); the spike
warm up step covers that. Whether the log level option changes LiteRT's compile cache key was not
checked, so the old `fp16` recipe may recompile once as well.

**Thermal policy (2026-11-23, second version).** With burst on every graph, the 300 s soak held about
15 fps but took the S24+ battery to 56 C while charging, Android flagged battery health "overheat" and
stopped charging, thermal status reached 4 to 5, and on a later 90 s run One UI killed 6 apps for
overheating.

The first policy (burst, then sustained, then detector on every 2nd camera frame) failed its unplugged
600 s soak (`spike/results/20261123-181840-<serial>`): 4 s burst, 60 s sustained, 535 s
throttled, yet the battery rose from 35.9 to 51.7 C and the status reached 4 and stayed. Why:

* Skipping every 2nd camera frame did not reduce work: the camera delivers about 30 frames a second and
  the pipeline only takes about 15, so 7,902 camera frames were skipped while inference still ran at
  14.9 fps.
* The switch to sustained fired at 4.9 s on an instant headroom of 0.75 with the battery at 35.9 C. NPU
  load alone does that.
* The switch reloaded the NPU graphs and LiteRT **compiled them again** (owl_image 9.1 s, EdgeTAM encoder
  9.6 s, 23.4 s in all): the HTP mode is part of the compile cache key. Native heap went from 28 MB to
  758 MB and stayed there, so peak PSS went from about 593 MB to 1,126 MB.

The second version, in the app now:

* **The HTP mode is fixed for the session**, sustained by default (`npu_perf`, and `NPU_PERF` in the spike
  script, which the warm up uses too, so the sustained graphs are compiled and cached before any timing).
  No reloads at all, so no compile on the frame path and no doubled graphs in memory.
* **Levels limit work** (`core/ThermalPolicy.kt`):

| level | enters when (any of) | work | leaves for the level below when (all of, for 30 s) |
|---|---|---|---|
| normal | start | every frame the pipeline takes, masks every `mask_every` frames | |
| throttled | status 2 (moderate) or more, battery 42 C or more, headroom 30 s average 0.95 or more | at most 10 inferred frames a second, mask encoder half as often | status 1 or less, battery under 40 C, headroom average under 0.85 |
| cool | status 3 (severe) or more, battery 45 C or more | at most 7 inferred frames a second, masks only after a word change or every 2 s, camera analysis at 640 x 480 | status 2 or less, battery under 43 C |
| paused | status 5 (emergency) or more, battery 50 C or more | no inference, an on screen "Paused to cool down" note | status 3 or less, battery under 47 C |

* **Frames that will not be inferred are not converted.** The camera thread checks the cap and the pause
  before copying, rotating, scaling or packing a frame (about 33 ms of CPU each), and it also skips the
  conversion while a converted frame is still waiting for the inference thread, instead of converting it
  and throwing it away.
* **Honest frame numbers in the bench JSON**: `camera_frames`, `converted_frames`, `skipped_busy`,
  `skipped_thermal_cap`, `skipped_thermal_paused`, `camera_fps_mean`, `inferred_fps_mean` and
  `displayed_fps_mean` (the overlay is redrawn once per inferred frame, so the two are equal). Each 10 s
  window has `inferred_fps`, `camera_fps` and `thermal_mode`; the old `fps` field is the inferred rate.
* Each `thermal_events` entry has time, from, to, reason, status, instant headroom, the 30 s headroom
  average, battery C, the limits applied and **PSS in MB at the switch**. `thermal_mode_seconds` holds the
  time per level. While paused, a 2 s timer keeps the readings and the bench clock going.

**Expected (not measured):** sustained from the start costs a little speed against burst (the camera runs
earlier today measured about 15 fps in burst; sustained is unmeasured). Unplugged, the policy should move
to throttled or cool within a few minutes and keep the battery under about 47 C over 600 s, with
inferred fps of 7 to 10 in the last minute and peak PSS back near 600 MB. The thresholds are first
guesses and the next soak tunes them.

Thermal soak (phone UNPLUGGED, wireless debugging, real objects in view):

    SEEANYTHING_PHONE_GO=yes ADB="$LOCALAPPDATA/Android/Sdk/platform-tools/adb.exe" bash spike/run_spike.sh <serial> spike/bundle/models --plan soak

`THERMAL_POLICY=off` runs the same soak without the policy for comparison (let the phone cool first).
Every run also writes `dumpsys battery` every 30 s to `<tag>_battery_temps.txt`. A serial with a colon
(`ip:port`) now gets a Windows safe results folder (`192.168.1.20_44231` style); the old folder name with a colon
is why today's JSON pulls silently failed.

Retest (owner's go, phone unlocked, real objects in front of the camera), from the repo root in Git Bash:

    SEEANYTHING_PHONE_GO=yes ADB="$LOCALAPPDATA/Android/Sdk/platform-tools/adb.exe" bash spike/run_spike.sh <serial> spike/bundle/models --plan retest --frames spike/bundle/frames

The bundle `spike/bundle/models` now holds the new files too (876 MB in all; the retest pushes only the `edgetam` files: `owl_image_fp16`, `owl_text_fp16`, `edgetam_encoder_fp16`, `edgetam_decoder_fp16d`, about 335 MB). `RETEST_VARIANT=fp16` runs the same plan with MobileSAM; `NPU_PERF=sustained` changes the HTP mode.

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
  2.52.0, matching LiteRT's QAIRT pin, Hexagon V75 only). Default recipe per backend: NPU fp16
  (all four graphs), GPU fp16, CPU int8dyn; `variant=w8a8` gives the w8a8 OWL-ViT image tower with
  the rest FP16. `mask_every=N` runs the mask encoder on every Nth frame and keeps the last outlines
  in between. Optional YOLOE backend is a stub.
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

Versions checked live on 2026-11-22: litert-torch 0.10.0 (torch below 2.15, so the image pins torch
2.14.1 CPU), ai-edge-litert 2.3.0, ai-edge-quantizer 0.10.1 (itself now deprecated in favour of
litert-quantizer), transformers 5.24.0, onnxruntime 1.32.0, LiteRT Android 2.4.0, CameraX 1.7.0,
Kotlin 2.4.21 (LiteRT 2.4.0's metadata needs Kotlin 2.3 or later), QAIRT qnn-runtime 2.52.0
(LiteRT pins QAIRT 2.52.1), qai-hub 0.58.0. ExecuTorch was not evaluated in phase 1.

### On a Snapdragon 8 Gen 3 (cloud Samsung Galaxy S24, Qualcomm AI Hub, TFLite + QNN delegate)

Per inference estimates from AI Hub profile jobs on our exact .tflite files. "NPU n" is how many
layers ran on the HTP.

| graph | precision | compute unit | ms | layers | verdict vs deep check |
|---|---|---|---|---|---|
| OWL-ViT image tower | w8a8 | NPU | **9.69** | NPU 715 | detector p50 go (25 ms or less) |
| OWL-ViT image tower | fp16 | NPU | **24.41** | NPU 790 | detector p50 go, just |
| OWL-ViT image tower | w8a16 | NPU | 8,268.8 | NPU 718, CPU 78 (all FC ops) | no go on this path |
| OWL-ViT text tower | fp16 | NPU | **1.26** | NPU 742 | runtime prompt go (switch well under 150 ms) |
| OWL-ViT text tower | w8a16, w8a8 | NPU | failed (runtime error) | | not used |
| MobileSAM encoder | fp16 | NPU | 198.83 | NPU 753, CPU 70 | too slow for every frame |
| MobileSAM encoder, rank 4 partition | fp16 | NPU | 155.90 | NPU 833 | too slow for every frame |
| MobileSAM encoder, rank 4 partition | w8a8 | NPU | 63.79 | NPU 764 | fast, but INT8 encoders lose accuracy |
| MobileSAM encoder | w8a8 / w8a16 | NPU | 1,072.1 / failed | | not used |
| MobileSAM box decoder | fp16 | NPU | **4.05** | NPU 411 | mask per object go (8 ms or less) |
| MobileSAM box decoder | w8a8 | NPU | 1.78 | NPU 370 | fast; accuracy see on device drift |
| MobileSAM box decoder | w8a16 | NPU | 618.68 | CPU 397 | no go |
| all four graphs | fp16 / fp32 | GPU | 7 to 580 | almost all CPU | GPU delegate rejected them |
| OWL-ViT image / text, SAM encoder / decoder | int8dyn | CPU | 185.1 / 1.78 / 292.2 / 11.9 | CPU | CPU fallback numbers |
| OWL-ViT image / text, SAM encoder / decoder | fp32 | CPU | 575.6 / 7.39 / 545.0 / 24.1 | CPU | |

Reading: the license clean detector meets the deep check's detector line on the NPU (9.7 ms in
w8a8, 24.4 ms in FP16) and a new word costs about 1.3 ms of text tower. Masks are the problem: the
decoder is fast (4 ms per object), but the encoder costs 156 ms per frame in FP16 even with every
layer on the NPU. A rough end to end budget with the w8a8 detector, the FP16 encoder every third
frame and 4 objects: about 10 + 156 / 3 + 4 x 4 = 78 ms of model time per frame, about 13 fps
before preprocessing and drawing; without masks the detector alone allows well over 30 fps. These
are AI Hub estimates of the TFLite QNN delegate, not app measurements.

### Desktop CPU sanity numbers (build server, AMD Ryzen 7 9700X, Docker capped at 7 CPUs)

p50 ms per inference, `toolkit/.../bench.py`, LiteRT through `ai_edge_litert` (XNNPACK), ONNX
Runtime CPU for the FP32 .onnx fallback, PyTorch for the reference.

| graph | runtime | precision | MB | 1 thread | 4 threads | 8 threads |
|---|---|---|---|---|---|---|
| owl_image | PyTorch | fp32 | | 841.4 | 324.9 | 250.6 |
| owl_image | ONNX Runtime | fp32 | 358 | 418.1 | 140.7 | 143.7 |
| owl_image | LiteRT | fp32 | 358.2 | 425.3 | 126.7 | 113.1 |
| owl_image | LiteRT | fp16 | 180.5 | 418.4 | 140.7 | 102.1 |
| owl_image | LiteRT | int8dyn | 92.6 | 169.0 | 51.4 | 41.7 |
| owl_image | LiteRT | w8a16 | 93.1 | 12,952 | 12,872 | 12,302 |
| owl_image | LiteRT | w8a8 | 92.3 | 759.3 | 682.1 | 645.4 |
| owl_text | LiteRT | fp32 / fp16 / int8dyn | 254 / 127 / 65 | 7.5 / 7.9 / 2.0 | 4.5 / 4.0 / 1.1 | 3.8 / 3.6 / 1.2 |
| sam_encoder | PyTorch | fp32 | | 945.0 | 402.5 | 323.4 |
| sam_encoder | LiteRT | fp32 / fp16 / int8dyn | 28.1 / 16.8 / 11.3 | 387 / 387 / 309 | 134 / 134 / 155 | 113 / 113 / 128 |
| sam_encoder | LiteRT | w8a16 / w8a8 | 9.3 / 7.9 | 9,977 / 628 | 9,951 / 547 | 9,918 / 543 |
| sam_decoder | LiteRT | fp32 / fp16 / int8dyn | 24.8 / 16.7 / 12.8 | 25.1 / 24.9 / 12.9 | 7.6 / 8.8 / 5.7 | 5.6 / 5.6 / 3.4 |
| sam_decoder | LiteRT | w8a16 / w8a8 | 8.8 / 6.7 | 539 / 96 | 542 / 92 | 541 / 91 |

Static INT8 graphs run on reference kernels on x86 (w8a16 is 30 to 100 times slower than FP32
there), which is a desktop artifact, not a phone number. Full table: `docs/results/bench.md`.

### Drift on the S24 NPU (AI Hub inference jobs, against the PyTorch FP32 reference)

30 COCO val2017 images for the detector (80 COCO class prompts, a different draw from the CPU run),
12 images with their 4 largest ground truth boxes (43 objects) for masks. Same decode, matcher and
hard flip rule as the CPU report. With 30 images the intervals are wide; this is a sanity check
that the phone NPU behaves like the CPU report, not a substitute for it.

| target on the NPU (image / text / encoder / decoder) | text cos | images whose answer changed | hard flips | box changes | mask IoU vs reference (mean, 5th pct) |
|---|---|---|---|---|---|
| fp16 / fp16 / fp16 / fp16 | 0.99999 | 6 of 30 = 20% (7.7% to 38.6%) | 0 of 30 (0% to 11.6%) | 8 | **0.985**, 0.950 |
| w8a8 / fp16 / fp16 / fp16 | 0.99999 | 28 of 30 = 93% (78% to 99%) | 23 of 30 = 77% (58% to 90%) | 197 | 0.985, 0.950 |
| w8a8 / fp16 / fp16 / w8a8 | 0.99999 | as above | as above | 197 | 0.377, 0.000 |

Against the deep check: FP16 masks on the NPU are a **go** (mean mask IoU 0.985, line is 0.90).
The w8a8 SAM decoder is a **no go** (0.377). The FP16 detector only changes answers by boxes
grazing the 0.10 threshold; the w8a8 detector changes most answers for real, so it stays an
option, not the default. The AP cost of each is in the CPU table below.

The larger CPU drift report (COCO val2017, more images, AP per recipe) was not finished for this release; the on device table above is the only drift evidence so far.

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
* **No phone demo video yet.** The README carries the measured numbers and an emulator screenshot.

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
   the build server, with the `.io.json` sidecars) and
   `spike/bundle/frames` (9 COCO val2017 images with cats, cups, bottles, books, dogs, chairs,
   remotes, people). Already copied on 2026-11-22: 589 MB, the fp16, w8a8 and int8dyn recipes; its
   `sam_encoder_fp16.tflite` is the rank 4 TinyViT export (no CPU fallback on the S24 NPU). Git
   ignores the whole folder.
3. Find the serial: `adb devices -l` (the S24 shows as `SM-S926U1`; over wireless debugging the
   serial looks like `adb-<device id>-..._adb-tls-connect._tcp`).
4. Run, from the repo root in Git Bash, with the owner's go for that run:
   `SEEANYTHING_PHONE_GO=yes ADB="$LOCALAPPDATA/Android/Sdk/platform-tools/adb.exe" bash spike/run_spike.sh <serial> spike/bundle/models --plan full --frames spike/bundle/frames`
   The script installs the APK, grants the camera permission, pushes the fp16, w8a8 and int8dyn
   recipes and the frames, keeps the screen on, warms up each NPU recipe once (the first NPU load
   compiles every graph on the phone and LiteRT caches it; up to 15 minutes, AI Hub saw 342 s for
   the SAM encoder), and then runs 60 s each: npu/fp16 camera, npu/fp16
   images (masks always exercised), npu/fp16 camera with the mask encoder every third frame,
   npu/w8a8 camera, gpu/fp16 camera, cpu/int8dyn camera; then a 600 s npu/fp16 soak with masks
   every third frame and a word switch every 30 s, with 90 s cool downs between runs. Results go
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

## Measured on the S24+ after the speed fixes (2026-11-23 evening, wireless debugging)

| | First phone test (morning) | fp16 + MobileSAM, burst | edgetam, burst |
|---|---|---|---|
| detector owl_image p50 | 108 ms | 24.0 ms | 23.9 ms |
| mask encoder p50 | 609 ms | 143.5 ms | 23.6 ms |
| mask decoder per object | 25 ms | 4.4 ms | 5.2 ms |
| images run with masks, fps | 3.7 | 12.6 | 14.9 |
| camera run, fps | 6.6 | 14.8 | 14.8 |
| 300 s soak, first and last minute fps | 6.6 / 6.6 (600 s) | 14.8 / 15.0 | 14.8 / 14.9 |
| peak PSS | 626 MB | 623 MB | 593 to 615 MB |

All graphs ran on the NPU with no fallback. The byte input (fp16i8) graphs do not compile on the phone (see above).
Open items: the camera conversion (`prepare`, about 40 ms on its own thread) is now the frame rate ceiling; the camera faced a dark surface in every camera run, so camera masks are still unmeasured; thermal status reached 4 and 5 (severe and emergency) by the end of the edgetam soak while charging, without a drop in fps, so check `NPU_PERF=sustained` and an unplugged soak before launch.
Note: a serial with a colon (ip:port) makes the results folder name invalid on Windows and the JSON pull fails silently; pull from /sdcard/Android/data/io.github.sharvenrane.seeanything/files/bench/ with MSYS_NO_PATHCONV=1, or use the mdns serial.
