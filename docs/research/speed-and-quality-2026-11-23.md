# seeanything: how to make it much faster and better (research, 2026-11-23)

Read only research. Nothing in the repo was changed apart from this file, nothing was built, and the
phone was not touched. Inputs: `docs/STATUS.md`, `MODELS.md`, the app code under `app/`, the export
toolkit under `toolkit/`, and the phone results in
`spike/results/20261123-130228-adb-R5CX22EK2HE-cOz25Z._adb-tls-connect._tcp/` (runs 1 to 6, their
logcat, warmup logs and screenshots). External numbers were checked live on 2026-11-23; every number
below either has a source link or is marked **(assumption)**.

## 1. Plain language summary

The phone is not slow and the models are not the main problem. The app runs the NPU in its default
power mode, moves big float buffers through Kotlin loops on every frame, and does all camera work and
all model work one after the other on a single thread. Qualcomm's own published numbers for the very
same OWL-ViT B/32 graph on the same chip are 22 ms, and we measured 108 ms. The text tower shows the
same 7x gap (9 ms measured, 1.26 ms on AI Hub), which points at runtime settings, not at the model.

Three findings from today's data matter most:

1. **The NPU runs without any Qualcomm options.** Every NPU run logs
   `[dispatch_api.cc:151] Failed to parse qnn options, using default settings. Null Qualcomm options`
   (run1 logcat). AI Hub measures with `htp_performance_mode = BURST` (visible in the
   [EdgeTAM S24 profile job](https://aihub.qualcomm.com/jobs/jp3o0qn3p)); LiteRT's own default is
   `default` ([options reference](https://github.com/google-ai-edge/LiteRT/blob/main/litert/vendors/qualcomm/doc/OPTIONS_REFERENCE.md)).
   The Kotlin API exposes the switch: `CompiledModel.Options.qualcommOptions =
   QualcommOptions(htpPerformanceMode = BURST)` ([Model.kt](https://github.com/google-ai-edge/LiteRT/blob/main/litert/kotlin/src/main/kotlin/com/google/ai/edge/litert/Model.kt)).
   The mode is applied at dispatch time, so the cached compiled graphs do not need recompiling.
2. **The w8a8 "preprocess 118 ms" is a Kotlin bug, not the NPU.** `LiteRtModel.setFloat` calls
   `Quant.toInt8`, which allocates a new 1.77 M element `ByteArray` and does a double precision
   `round` plus `coerceIn` per element on every frame, inside the timed `owl_preprocess` stage. The
   sidecar says the input scale is 0.0039155 and zero point is minus 128, so the whole thing is a
   256 entry lookup table from the camera byte to the int8 byte (about 2 ms).
3. **The masks numbers are the same story, plus a wrong model for this runtime.** The MobileSAM
   encoder took 609 ms in app versus 156 ms on AI Hub (same file, BURST). Qualcomm's own MobileSAM
   page shows the TinyViT encoder is simply poor on the TFLite path (490 ms TFLite float, 80 ms QNN
   DLC float on the 8 Gen 3), while EdgeTAM's RepViT encoder takes **16.0 ms TFLite float and 4.5 ms
   w8a8** on the same chip, Apache 2.0
   ([qualcomm/EdgeTAM](https://huggingface.co/qualcomm/EdgeTAM),
   [qualcomm/MobileSam](https://huggingface.co/qualcomm/MobileSam)). The decoder took 25 ms per object
   in app versus 3.4 to 4.1 ms published, largely because the 4 MB image embedding is copied from the
   encoder output into a Kotlin `FloatArray` and back into the decoder input once per object.

Also worth knowing before re reading the camera numbers:

* **Runs 1 and 3 never exercised masks.** The screenshot of run 1 shows the camera facing a blank
  surface, every 10 s window has 0 detections, so `sam_encoder` never ran in those runs. The camera
  mask numbers are still unmeasured; only the `images` run (run 2) and the w8a8 run (run 4) ran masks.
* **The GPU "owl_image 1 ms, owl_head 89 ms" is timing attribution, not a fast GPU.** On the GPU the
  `run` call returns before the work is done and the first `readFloat` in the head stage blocks until
  it finishes, so the real GPU detector time is about 90 ms. GPU also peaked at 1,533 MB PSS and the
  text tower failed to compile there. GPU is not a path to the targets.
* **About 26 ms per frame is spent outside the timed pipeline.** Measured fps 6.59 means 152 ms per
  frame, but `frame_total` p50 is 126 ms. The gap is `ImageProxy.toBitmap`, the rotation copy, and the
  overlay, all on the same `seeanything-infer` thread before and after `process`.
* **The 600 s soak (run 7) has no JSON**, so the soak and thermal lines are still unmeasured.

### Ranked table of changes

Detector ms is the `owl_image` p50 on the S24+ NPU. Fps is the expected camera fps with masks on at a
cadence of one mask frame in three, unless the row says otherwise. Baseline today: detector 108 ms,
6.6 fps without any masks actually running. Ranges are estimates from the published numbers; the
spike must confirm them.

| rank | change | detector ms | expected fps | effort (h) | risk | license | evidence |
|---|---|---|---|---|---|---|---|
| 1 | NPU `htpPerformanceMode = BURST` (or `SUSTAINED_HIGH_PERFORMANCE` for the soak), `logLevel = OFF`, on all four graphs | 25 to 45 **(assumption)**, floor 22.3 (Qualcomm TFLite float, 8 Gen 3) | 9 to 12 alone | 1 | low | n/a | [qualcomm/OWL-ViT](https://huggingface.co/qualcomm/OWL-ViT), [options reference](https://github.com/google-ai-edge/LiteRT/blob/main/litert/vendors/qualcomm/doc/OPTIONS_REFERENCE.md), run1 logcat "Null Qualcomm options" |
| 2 | Replace MobileSAM encoder and decoder with EdgeTAM (image mode) | unchanged | masks stop costing 156 to 609 ms; mask frame adds about 16 + 4 ms | 16 to 24 | medium (new export, mask quality to verify) | Apache 2.0 code and weights | [qualcomm/EdgeTAM](https://huggingface.co/qualcomm/EdgeTAM) encoder 16.0 ms float, 4.5 ms w8a8, decoder 4.1 ms float on 8 Gen 3; [EdgeTAM repo](https://github.com/facebookresearch/EdgeTAM) |
| 3 | Fix the w8a8 input path (byte lookup table, no per frame allocation) and the general input path (uint8 input baked into the graph) | unchanged; preprocess 15 ms to about 3 ms, w8a8 118 ms to about 3 ms | +2 to +4 fps on top of rank 1 | 3 to 5 | low | n/a | `Quant.kt`, `LiteRtModel.kt`, `owl_image_w8a8.io.json` (this repo) |
| 4 | Batch the mask decoder: one decoder call for up to 4 boxes, embedding written once (or the EdgeTAM decoder with the same batching) | unchanged | mask per object 25 ms to about 4 ms | 4 to 6 | low | n/a | run2 `sam_decoder_per_object` 25.2 ms vs [qualcomm/MobileSam](https://huggingface.co/qualcomm/MobileSam) decoder 3.4 ms TFLite float |
| 5 | Two stage pipeline: camera conversion and preprocessing on their own thread, NPU on the inference thread, one combined rotate plus scale bitmap op | unchanged | frame interval becomes max(NPU stage, CPU stage) instead of the sum: about +30% fps | 6 to 10 | low to medium (threading) | n/a | run1: 152 ms per frame vs 126 ms `frame_total` (26 ms serial overhead) |
| 6 | Run the detector every 2nd frame, track boxes in between (EdgeTAM memory path, or a cheap optical flow box shift) | effective 12 to 20 per frame | +40 to +70% fps over rank 1 to 5 | 12 to 30 | medium (box lag on fast motion) | Apache 2.0 (EdgeTAM) | EdgeTAM memory_encoder 5.9 ms w8a8, video_decoder 4.1 ms float on 8 Gen 3 ([qualcomm/EdgeTAM](https://huggingface.co/qualcomm/EdgeTAM)) |
| 7 | AOT compile each graph for SM8650 on the build server, ship the compiled `.tflite` | same or a little lower **(assumption)** | first launch 120 s compile (SAM encoder alone 111 s) goes away; lower memory | 6 to 10 | low | n/a | [LiteRT NPU guide](https://ai.google.dev/edge/litert/next/npu) (AOT "reduces initialization costs and lowers memory usage"); [LiteRT segmentation codelab](https://developers.google.com/codelabs/litert-image-segmentation-cpp) S24 AOT about 17 ms vs JIT about 28 ms end to end; warmup log here |
| 8 | OWL-ViT image tower at 640 or 576 input instead of 768 (interpolated position embeddings) | about 0.55 to 0.7 of the 768 time **(assumption, token count 400 or 324 vs 576)** | +15 to +30% | 4 to 8 | medium to high (accuracy, small objects get worse) | Apache 2.0 | OWL-ViT trained at 768 ([AI Hub OWL-ViT](https://aihub.qualcomm.com/models/owl_vit)); accuracy at lower size not published, drift report must decide |
| 9 | w8a16 OWL-ViT image tower through Qualcomm's toolchain (AI Hub quantize job, QNN DLC or context binary) instead of ai-edge-quantizer | 14.7 to 15.7 | +10 to +20% over rank 1 | 20 to 40 | high (different runtime path, LiteRT int16 FC fell back to CPU here) | Apache 2.0 weights; QAIRT runtime proprietary | [qualcomm/OWL-ViT](https://huggingface.co/qualcomm/OWL-ViT) w8a16 14.7 ms ONNX, 15.7 ms QNN DLC on 8 Gen 3; STATUS.md risk 2 |
| 10 | Move the prompt head into the NPU graph (query embeddings as a second input, fixed max 8 words), read back only 576 x 8 logits and boxes | saves the 1.2 MB class embedding readback and Kotlin math: head 3 ms to under 1 ms | +3% | 4 to 6 | low | n/a | run1 `owl_head` p50 3.3 ms, p90 6.2 ms |
| 11 | Model swap to a YOLO-World style detector | about 69 ms on 8 Gen 3 for YOLO-Worldv2-S (not faster) | no gain | 40+ | high | **GPL 3.0** (YOLO-World, DOSOD, YOLO-UniOW), **AGPL 3.0** (YOLOE), **CC BY-NC** (OV-DEIM); none usable | [qualcomm/YOLO-WORLD](https://huggingface.co/qualcomm/YOLO-WORLD), repo license pages linked in section 3 |

With ranks 1 to 5 the expected steady state is a detector of 25 to 45 ms, 3 ms of input packing,
under 1 to 3 ms of head, masks at about 20 ms every third frame (7 ms amortized) plus 4 ms per object,
and CPU work overlapped with the NPU: **about 15 to 22 fps with masks on**, which reaches the 15 fps
line. Rank 6 adds the margin needed for the soak line (12 fps in the last minute of 10 minutes) and for
thermal throttling. Rank 8 or 9 is only needed if rank 1 leaves the detector above 25 ms.

## 2. Recommended plan, in order

Each step is small enough to land and spike on its own. Steps 1 to 4 touch only the app and need no
new export. Spike after step 4, then decide on the rest from real numbers.

### Step 1. Turn on the NPU performance mode (1 hour, quick win)

* `app/src/main/java/io/github/sharvenrane/seeanything/runtime/LiteRtModel.kt`, in `load`, NPU branch:
  set `opts.qualcommOptions = CompiledModel.QualcommOptions(htpPerformanceMode =
  CompiledModel.QualcommOptions.HtpPerformanceMode.BURST, logLevel =
  CompiledModel.QualcommOptions.LogLevel.OFF)`. Add an intent extra (`npu_perf=burst|sustained|default`)
  so the spike can compare BURST against `SUSTAINED_HIGH_PERFORMANCE` for the 600 s soak; BURST may
  throttle over 10 minutes **(assumption)**.
* Check that the warning `Failed to parse qnn options` disappears from logcat. That is the proof the
  options reached the dispatch library.
* Fix the GPU timing attribution in the same file: in `run()`, time until the first output is ready
  (for example read output 0 inside the timed block on the GPU backend), so the bench stops reporting
  1 ms detectors.
* Expected: `owl_image` 108 ms to 25 to 45 ms, `text_encode` 9 ms to 2 to 4 ms, `sam_decoder` 25 ms to
  about 10 ms, `sam_encoder` 609 ms to about 160 ms **(assumption, scaled from AI Hub BURST numbers)**.

### Step 2. Make the input path cheap (3 to 5 hours, quick win)

* `core/Quant.kt` and `runtime/LiteRtModel.kt`: add `setPixelsInt8(i, px: IntArray)` that builds a
  256 entry table once from the input scale and zero point (`round(b / 255 / scale) + zp`, clamped)
  and writes R, G, B bytes into a reused `ByteArray`, then `writeInt8`. No `FloatArray`, no doubles,
  no allocation per frame. This alone takes the w8a8 preprocess from 118 ms to about 2 to 3 ms.
* For the FP16 path, re export `owl_image` and `sam_encoder` with a uint8 NHWC input (cast and divide
  by 255 inside the graph) in `toolkit/src/seeanything_export/wrappers.py` (`OwlImage.forward` and the
  SAM encoder wrapper) and `export.py`, so the app writes 1.77 MB of bytes through `writeInt8` instead
  of 7 MB of floats through `writeFloat`. Keep a sidecar flag (`"dtype": "uint8"` in the `.io.json`)
  so `LiteRtModel` picks the byte path. The HTP runs fp16 internally either way, so this does not
  change accuracy **(assumption; check with the drift report)**.
* `pipeline/Pipeline.kt`: allocate the `IntArray` for pixels once (today it allocates 590 K ints per
  frame for OWL and 1 M for SAM), and reuse the scaled `Bitmap`. The native heap swings between 25 MB
  and 87 MB every 5 s in run 1; this churn is part of the 602 MB PSS peak, which is above the 600 MB
  line.
* `MainActivity.kt` `analyze` and `upright`: replace `toBitmap` + rotate + `createScaledBitmap`
  (three full copies) with one `Bitmap.createBitmap(src, 0, 0, w, h, matrix, true)` whose matrix
  rotates and scales straight to 768 x 768, and keep the rotation so boxes come back in display
  coordinates.

### Step 3. Stop copying the SAM embedding per object (4 to 6 hours)

* Today `Pipeline.process` does `samEncoder.outFloat(0)` (4 MB read into a new `FloatArray`) and then
  `samDecoder.setFloat(0, emb)` once per detection (4 MB written per object).
* Re export the decoder with a box input of `[4, 4]` (pad unused rows, ignore their masks) so one call
  makes all masks; write the embedding once per mask frame. Files: `toolkit/.../wrappers.py` (box
  decoder wrapper), `export.py`, `Pipeline.kt` loop, `ImagePrep.boxToSam`.
* Also try passing the encoder's output `TensorBuffer` straight into the decoder's input list in
  `model.run`, which would skip the round trip through Kotlin entirely. The Kotlin `TensorBuffer` has
  no hardware buffer constructor today (only `write*` and `read*`), so whether a buffer from one
  `CompiledModel` is accepted by another is **unverified**; it is a 30 minute experiment.

### Step 4. Two stage pipeline (6 to 10 hours)

* `MainActivity.kt`: give `ImageAnalysis` its own executor (`seeanything-camera`) that does the
  rotate, scale and byte packing into one of two preallocated input slots, and hand the slot to the
  `seeanything-infer` thread. Keep `STRATEGY_KEEP_ONLY_LATEST` (already set) and drop a frame when
  both slots are busy, so latency never grows.
* `Pipeline.kt`: split `process` into `prepare(frame) -> Slot` (CPU) and `infer(slot)` (NPU plus
  head plus masks). Draw the overlay from the UI thread only.
* Set the inference thread to `Process.THREAD_PRIORITY_URGENT_DISPLAY` or at least
  `THREAD_PRIORITY_DISPLAY` **(assumption: small effect, measure it)**.
* Expected: the 26 ms of serial camera work and the 3 to 15 ms of preprocessing hide behind the NPU.

**Spike here** (owner's go, phone in front of real objects, not a blank surface). Expected with steps
1 to 4 and MobileSAM still in place: detector only about 20 to 30 fps; masks every 3rd frame are still
limited by the MobileSAM encoder (about 160 ms in BURST), so about 8 to 12 fps with masks. That is the
reason for step 5.

### Step 5. Swap MobileSAM for EdgeTAM in image mode (16 to 24 hours, the big model swap)

* Why: on the 8 Gen 3 the EdgeTAM RepViT encoder is 16.0 ms TFLite float and 4.5 ms w8a8, the
  decoder 4.1 ms float ([qualcomm/EdgeTAM](https://huggingface.co/qualcomm/EdgeTAM)); MobileSAM's
  TinyViT encoder is 490 ms TFLite float and 80 ms QNN DLC on the same chip
  ([qualcomm/MobileSam](https://huggingface.co/qualcomm/MobileSam)). Code and weights are Apache 2.0
  ([EdgeTAM repo](https://github.com/facebookresearch/EdgeTAM)), already listed as planned in
  `MODELS.md`.
* What: in `toolkit/src/seeanything_export/wrappers.py` add `load_edgetam()` with an image encoder
  wrapper (pixels uint8 NHWC 1024 to the backbone features and the two high resolution feature maps
  the SAM 2 decoder needs) and a box decoder wrapper (features plus `[4, 4]` boxes to `[4, 256, 256]`
  low resolution logits). Reuse `check.py` to prove equality with the upstream image predictor, then
  run `drift.py` mask IoU against both the PyTorch EdgeTAM reference and the current MobileSAM
  outputs on the same 43 COCO objects.
* App: `Pipeline.kt` loads `edgetam_encoder_*.tflite` and `edgetam_decoder_*.tflite` instead of the
  SAM pair; `ImagePrep.samInput` and `MaskPost` keep working because EdgeTAM uses the same 1024 frame
  and 256 low resolution masks as SAM **(assumption: confirm the output shape of the exported
  decoder)**.
* Accuracy watch: EdgeTAM reports 55.5 one click mIoU on SA 23 versus 61.4 for SAM 2 (README table),
  and MobileSAM has no number on the same table. Box prompts are much easier than one click, and the
  deep check line is mask IoU 0.90 against the reference, so the drift report decides. Try w8a8 for
  the EdgeTAM encoder only if FP16 misses the budget; this repo's own MobileSAM w8a8 encoder lost too
  much accuracy.
* Expected after step 5: masks every frame cost about 20 + 4 ms per mask frame in BURST
  **(assumption scaled from AI Hub)**, so with masks every 3rd frame and 4 objects the average frame
  is about 30 to 45 ms of NPU time, **15 to 22 fps with masks on**.

### Step 6. Detector every second frame with tracking (12 to 30 hours, only if the soak misses)

* Cheapest version: on frames without a detector run, shift last boxes by the median optical flow
  inside each box (OpenCV is not in the app; a tiny Kotlin Lucas Kanade on a 160 x 120 gray image is
  enough) and keep the masks from the last mask frame. Effort about 12 h.
* Better version: EdgeTAM video mode keeps a memory per object and produces the next mask and box in
  about 5.9 ms (memory encoder w8a8) plus 4.1 ms (decoder) on the 8 Gen 3
  ([qualcomm/EdgeTAM](https://huggingface.co/qualcomm/EdgeTAM)); the memory attention graph is not
  profiled there, so its cost is **unknown**. Effort about 30 h.
* Run the detector on every frame for the first second after a word switch, so the 150 ms word
  switch line is not hurt.

### Step 7. AOT compile for SM8650 (6 to 10 hours, any time)

* Use `ai_edge_litert.aot.aot_compile` with `qnn_target.Target(qnn_target.SocModel.SM8650)` on the
  build server ([Qualcomm NPU with LiteRT blog](https://developers.googleblog.com/unlocking-peak-performance-on-qualcomm-npu-with-litert)),
  add it as a toolkit step next to `export.py`, and ship the compiled files through `push_models.sh`.
* Gains: no 8 s plus 111 s first launch compile (warmup log), lower memory per the LiteRT NPU guide,
  and the 90 MB `libQnnHtpPrepare` could leave the APK. Keep JIT as the fallback for other SoCs.

### Step 8. Only if the detector is still above 25 ms after step 1

* First try `optimizationLevel = HTP_OPTIMIZE_FOR_INFERENCE_O3` explicitly and `vtcmSize = 0` (both are
  documented defaults, so this is a check, not a change).
* Then try the 640 input export (rank 8) and grade it with `drift.py` (answer changes and AP on the
  30 image set and the CPU set). Do not ship it if hard flips go above the FP16 768 baseline.
* Then the w8a16 path through Qualcomm's toolchain (rank 9). It is the only published way to about
  15 ms with an accuracy level Qualcomm accepted, but it means a QNN context binary or ONNX Runtime
  QNN EP, which the app does not have.

## 3. Research notes by question

### 3.1 Why `owl_image` takes 108 ms on the NPU, and how to cut it

* The graph is fully on the NPU: logcat shows `Replacing 1 out of 1 node(s) with delegate
  (DispatchDelegate) node, yielding 1 partitions` and one `qnn_partition_0` per model. There is no
  CPU fallback inside the graph, so the time is NPU time plus I/O plus power state.
* Published references for the same checkpoint and input on the Snapdragon 8 Gen 3
  ([qualcomm/OWL-ViT](https://huggingface.co/qualcomm/OWL-ViT)): TFLite float 22.3 ms, QNN DLC float
  32.0 ms, ONNX float 33.5 ms, ONNX w8a16 14.7 ms, QNN DLC w8a16 15.7 ms. This repo's own AI Hub
  profile: fp16 24.4 ms, w8a8 9.7 ms (STATUS.md).
* Gap explained by: default HTP performance mode (no options passed, logged on every load); the text
  tower's 7x gap with tiny I/O shows a large fixed per call cost that a power vote removes
  **(assumption: the exact split between clock and call overhead is not measured)**; 7 MB float32
  input conversion to the fp16 graph; the w8a8 run's 93 ms despite a 9.7 ms AI Hub number confirms
  that compute is not the bottleneck today.
* Input resolution: 768 with 32 px patches gives 24 x 24 = 576 tokens; 640 gives 400 tokens, 512
  gives 256. Attention cost grows with the square of tokens and the MLP cost linearly, so 640 should
  be roughly 0.6 to 0.7 of the 768 cost **(assumption)**. OWL-ViT was trained at 768 and NanoOWL
  (Apache 2.0) also runs B/32 at 768: 95 fps on Jetson AGX Orin, 28 COCO mAP; B/16 at 768 is 25 fps
  and 31.7 mAP ([NanoOWL](https://github.com/NVIDIA-AI-IOT/nanoowl)). B/16 has 4x the tokens and is not
  an option for 25 ms on a phone.
* Precision: w8a8 is fast (9.7 ms) but changed 28 of 30 answers here. w8a16 is the precision Qualcomm
  ships for this model, but with ai-edge-quantizer 0.10.1 all 77 int16 FULLY_CONNECTED ops fell back
  to CPU (STATUS.md). FP16 stays the default.
* QNN HTP options that matter (Kotlin `QualcommOptions`): `htpPerformanceMode`, `logLevel`,
  `optimizationLevel` (default O3), `vtcmSize` (default device max), `useConvHmx` (default true),
  `graphPriority`, `enableWeightSharing`
  ([Model.kt](https://github.com/google-ai-edge/LiteRT/blob/main/litert/kotlin/src/main/kotlin/com/google/ai/edge/litert/Model.kt),
  [options reference](https://github.com/google-ai-edge/LiteRT/blob/main/litert/vendors/qualcomm/doc/OPTIONS_REFERENCE.md)).
* Zero copy: LiteRT supports `TensorBuffer::CreateFromAhwb` for zero copy NPU input in C++
  ([LiteRT NPU guide](https://ai.google.dev/edge/litert/next/npu)), and logcat shows `QnnMem_register`
  so the runtime already uses registered shared memory for its own buffers. The Kotlin `TensorBuffer`
  only has `write*` and `read*` (checked in `TensorBuffer.kt` on main), so true zero copy from the
  camera needs a small JNI layer. Not worth it before steps 1 to 4: the input write is a few ms once it
  is bytes.

### 3.2 Faster open vocabulary detectors for phones

| model | license (code / weights) | published speed | zero shot accuracy | usable here |
|---|---|---|---|---|
| OWL-ViT B/32 (current) | Apache 2.0 / Apache 2.0 | 22.3 ms TFLite float, 15.7 ms w8a16, 8 Gen 3 ([AI Hub](https://huggingface.co/qualcomm/OWL-ViT)) | 28 COCO mAP ([NanoOWL](https://github.com/NVIDIA-AI-IOT/nanoowl)) | yes, keep |
| OWLv2 | Apache 2.0 | vision 748 ms on 8 Gen 3 ([AI Hub](https://huggingface.co/qualcomm/OWL-V2)) | higher than OWL-ViT | no, 30x too slow |
| NanoOWL | Apache 2.0 | same OWL-ViT model, TensorRT only | same | the idea (FP16 engine at 768) is what step 1 does on the HTP |
| YOLO-World v2 S | **GPL 3.0** ([repo](https://github.com/ailab-cvc/yolo-world)); AI Hub lists the weights as GPL 3.0 and will not distribute them | 69 ms ONNX float and 70 ms w8a8 on 8 Gen 3 ([AI Hub](https://huggingface.co/qualcomm/YOLO-WORLD)) | 22.7 LVIS minival AP (Grounding DINO 1.5 paper table) | no: license, and not faster |
| YOLOE | **AGPL 3.0** ([repo](https://github.com/THU-MIG/yoloe)) | real time on T4 and iPhone 12 (paper) | YOLOE v8 S beats YOLO-Worldv2 S by 3.5 LVIS AP | no: license, and needs MobileCLIP (Apple research only weights) |
| DOSOD | **GPL 3.0** ([repo](https://github.com/D-Robotics-AI-Lab/DOSOD)) | 57% faster than YOLO-World v1 S (paper) | 26.7 LVIS minival fixed AP | no: license |
| YOLO-UniOW | **GPL 3.0** ([repo](https://github.com/THU-MIG/YOLO-UniOW)) | 98 fps V100 (S) | 26.2 LVIS minival AP (S) | no: license |
| OV-DEIM | code Apache 2.0, **weights CC BY-NC 4.0**, text tower Apple research only ([LibreYOLO page](https://www.libreyolo.com/docs/models/ov-deim)) | no phone numbers | not published there | no: license |
| OmDet-Turbo T | Apache 2.0 / Apache 2.0 ([repo](https://github.com/om-ai-lab/OmDet), [LibreYOLO page](https://www.libreyolo.com/docs/models/omdet-turbo)) | 100 fps A100 TensorRT (Base); no phone numbers | 30.3 LVIS minival AP (T, per the Grounding DINO 1.5 paper) | maybe later: Swin T plus ROI and deformable style fusion head is unlikely to map well to the HTP **(assumption)**; would need a CLIP text tower export too |
| Grounding DINO T | Apache 2.0 ([repo](https://github.com/IDEA-Research/GroundingDINO)) | far too slow for a phone | 48.4 COCO zero shot | no |
| Grounding DINO 1.5 Edge | API only, no open weights ([paper](https://arxiv.org/abs/2405.10300)) | 75 fps TensorRT | 36.2 LVIS minival AP | no |
| LLMDet | Apache 2.0 ([HF](https://huggingface.co/fushh7/LLMDet)) | Grounding DINO sized | strong | no, too heavy |

Conclusion: there is no permissively licensed open vocabulary detector with published phone NPU
numbers that beats OWL-ViT B/32 on this chip. The YOLO-World "offline vocabulary" trick (bake text
embeddings into the head so a frame costs a plain YOLO) is already what this app does: the text tower
runs once per word and the head is a 3 ms dot product. The model swap is the wrong lever for speed;
the runtime fixes above are the lever. A clean long term option, if accuracy ever needs it, is to
train an own YOLO style detector with a permissive codebase on OWL-ViT pseudo labels, which is weeks
of work and out of scope for the go targets.

### 3.3 Masks

* App 609 ms vs AI Hub 156 ms for the same rank 4 TinyViT file: the same default power mode issue,
  plus 1024 x 1024 x 3 floats (12 MB) written through `writeFloat` and a 4 MB embedding read back.
* The deeper problem is TinyViT on this path. Qualcomm's own export of the same MobileSAM encoder on
  the 8 Gen 3: 490 ms TFLite float, 173 ms ONNX float, 80 ms QNN DLC float
  ([qualcomm/MobileSam](https://huggingface.co/qualcomm/MobileSam)). Our rank 4 rewrite already beats
  their TFLite number, but it cannot reach a frame budget.
* Alternatives, all checked for license:
  * **EdgeTAM** (Apache 2.0): encoder 16.0 ms float, 4.5 ms w8a8 TFLite on 8 Gen 3; video decoder
    4.1 ms float ([qualcomm/EdgeTAM](https://huggingface.co/qualcomm/EdgeTAM)); 16 fps full video
    tracking on iPhone 15 Pro Max ([repo](https://github.com/facebookresearch/EdgeTAM)). Best choice.
  * **NanoSAM** (Apache 2.0, ResNet18 encoder distilled from MobileSAM, same decoder): 4.2 ms encoder
    on Jetson AGX Orin vs 35 ms for MobileSAM, box prompt mIoU 0.706 vs 0.728
    ([NanoSAM](https://github.com/NVIDIA-AI-IOT/nanosam)). Plain convolutions map very well to the
    HTP **(assumption, no phone numbers)**. Good fallback if EdgeTAM's export is painful: it keeps
    the exact MobileSAM decoder already exported and verified here.
  * **RepViT SAM** (Apache 2.0): encoder 48.9 ms on iPhone 12 Core ML
    ([RepViT](https://github.com/THU-MIG/RepViT)). EdgeTAM uses a RepViT backbone too and has the
    Qualcomm numbers, so prefer EdgeTAM.
  * **EfficientViT SAM** (Apache 2.0): Jetson and A100 numbers only, and FP16 encoders L2, XL0 and
    XL1 failed completely (mIoU 0) in a 2025 edge study
    ([Frontiers 2025](https://www.frontiersin.org/journals/robotics-and-ai/articles/10.3389/frobt.2025.1693988/full)). Skip.
  * **EdgeSAM**: 38.7 fps on iPhone 14, but S Lab License 1.0, non commercial
    ([repo](https://github.com/chongzhou96/EdgeSAM)). Already banned in `MODELS.md`.
  * **EfficientSAM**, **TinySAM**: Apache 2.0 but plain ViT or TinyViT encoders at 1024, no better
    than MobileSAM on the HTP **(assumption)**.
* Cropping instead of a full frame encoder: encode only a crop around each box at 512 px. With a
  16 ms EdgeTAM encoder this is no longer needed; with MobileSAM it would cut the encoder about 4x per
  crop but runs once per object, so it only wins for one object **(assumption)**.
* Keyframes: `mask_every=N` already exists. With EdgeTAM, keep N at 1 to 3 and add tracking only for
  the detector (step 6).

### 3.4 Pipeline architecture

* Today one thread does: `toBitmap` (RGBA 960 x 720), a rotated copy, `createScaledBitmap` to 768,
  `getPixels`, a float packing loop, `writeFloat`, NPU, four `readFloat` calls (1.2 MB for the class
  embeddings), the head, then on mask frames another scale to 1024, packing 12 MB of floats, the
  encoder, and per object 4 MB writes. Everything is serial with the camera.
* `STRATEGY_KEEP_ONLY_LATEST` and `OUTPUT_IMAGE_FORMAT_RGBA_8888` are already set, which is right:
  CameraX does the YUV to RGBA conversion, so no RenderScript replacement is needed. The analysis
  stream is 960 x 720 (logcat `ImageAnalysis ... resolution=960x720`), which is enough for 768.
* Preprocessing in the graph (uint8 in, scale inside) is the best trade: one cast and multiply on the
  HTP costs well under a millisecond **(assumption)** and removes 7 MB float writes.
* Async: the Kotlin `CompiledModel` has no `runAsync` on main (only `run`); C++ has `RunAsync`. With
  two threads (step 4) the CPU work overlaps the NPU without async APIs.
* Thermal: runs 1 to 6 stayed at thermal status 0 or 1 with headroom about 0.78 to 0.92 after 60 s,
  but in default power mode. BURST will heat faster; the 600 s soak with BURST vs
  SUSTAINED_HIGH_PERFORMANCE is the deciding run.
* Memory: peak PSS 602 MB (run 1) and 622 MB (run 3) are just over the 600 MB line; GPU was 1,533 MB
  and CPU int8dyn 743 MB. Buffer reuse (step 2), AOT (step 7) and EdgeTAM (smaller than MobileSAM's
  1024 float path) should bring it under **(assumption)**.

### 3.5 Quality

* Re run the camera spike in front of real objects; today's camera runs saw a blank surface.
* Prompt ensembles: encode each word with a few templates ("a photo of a {}", "a {}", "a close up
  photo of a {}", "a photo of the {}") and average the normalized embeddings. CLIP and OWL-ViT both use
  template averaging; cost is a few text tower runs once per word (about 1.3 ms each on the NPU in
  BURST per AI Hub). Change in `Pipeline.setWords`; grade with `drift.py` on the COCO set.
* Thresholds: 0.10 is the Hugging Face default for OWL-ViT post processing (model card example). Keep
  it as the floor but show a box only after it passes 0.10 in 2 of the last 3 frames, and hide it
  after it fails in 3 frames in a row (hysteresis). This kills flicker for words near the line (the
  drift table shows FP16 answer changes are boxes grazing 0.10).
* NMS: make it class agnostic across words with IoU 0.5 and keep the best word per box, so "cup" and
  "mug" do not stack two boxes on one object. Code in `core/OwlPost.kt`.
* Temporal smoothing: exponential moving average of box corners matched by IoU between frames (alpha
  about 0.5), and reuse the last mask when the box moved less than a few pixels.
* Image guided queries: OWL-ViT supports one shot detection from an example crop
  ([OWL-ViT paper](https://arxiv.org/abs/2205.06230)), which would give "tap an object, find more like
  it" for free with the same image tower. A later feature, not a go target.
* Expectation setting stays as in STATUS.md risk 3: B/32 is modest on small objects; 768 input is part
  of why it works at all, which is one more reason to cut time through the runtime rather than the
  resolution.

## 4. What is still unverified

* How much of the 108 ms disappears with BURST. The 22 to 24 ms references are AI Hub runs of the
  TFLite QNN delegate, not LiteRT's CompiledModel dispatch path in an app. Step 1 is one line and the
  spike will answer it.
* Whether a `TensorBuffer` from one `CompiledModel` can be an input to another (step 3).
* EdgeTAM's mask IoU against this repo's MobileSAM reference on box prompts, and the size of the
  exported decoder inputs (two extra high resolution feature maps).
* Whether BURST holds 12 fps for the last minute of a 10 minute soak without throttling.
* Accuracy of OWL-ViT at 640 or 576 input (no published numbers found).
* LVIS numbers for OWL-ViT B/32 could not be confirmed from a primary page in this session; the COCO
  28 mAP figure comes from the NanoOWL README.

## 5. Sources

* LiteRT Kotlin `QualcommOptions` and `Options.qualcommOptions`: https://github.com/google-ai-edge/LiteRT/blob/main/litert/kotlin/src/main/kotlin/com/google/ai/edge/litert/Model.kt
* LiteRT Qualcomm options reference (defaults, dispatch vs compile phase): https://github.com/google-ai-edge/LiteRT/blob/main/litert/vendors/qualcomm/doc/OPTIONS_REFERENCE.md
* LiteRT HTP instructions (JIT, on device AOT cache, burst example): https://github.com/google-ai-edge/LiteRT/blob/main/litert/vendors/qualcomm/doc/HTP_INSTRUCTIONS.md
* LiteRT NPU guide (AOT, zero copy AHardwareBuffer): https://ai.google.dev/edge/litert/next/npu
* LiteRT segmentation codelab (S24 AOT vs JIT, burst in code): https://developers.google.com/codelabs/litert-image-segmentation-cpp
* Google blog, Qualcomm NPU with LiteRT (AOT compile API): https://developers.googleblog.com/unlocking-peak-performance-on-qualcomm-npu-with-litert
* Qualcomm AI Hub OWL-ViT numbers: https://huggingface.co/qualcomm/OWL-ViT
* Qualcomm AI Hub OWL-V2 numbers: https://huggingface.co/qualcomm/OWL-V2
* Qualcomm AI Hub MobileSam numbers: https://huggingface.co/qualcomm/MobileSam
* Qualcomm AI Hub EdgeTAM numbers: https://huggingface.co/qualcomm/EdgeTAM and S24 profile job https://aihub.qualcomm.com/jobs/jp3o0qn3p
* Qualcomm AI Hub YOLO-World numbers and GPL note: https://huggingface.co/qualcomm/YOLO-WORLD
* EdgeTAM: https://github.com/facebookresearch/EdgeTAM
* NanoSAM: https://github.com/NVIDIA-AI-IOT/nanosam
* NanoOWL: https://github.com/NVIDIA-AI-IOT/nanoowl
* EdgeSAM (non commercial): https://github.com/chongzhou96/EdgeSAM
* RepViT and RepViT SAM: https://github.com/THU-MIG/RepViT
* Edge study of NanoOWL, YOLO-World, NanoSAM, EfficientViT SAM: https://www.frontiersin.org/journals/robotics-and-ai/articles/10.3389/frobt.2025.1693988/full
* YOLO-World (GPL 3.0): https://github.com/ailab-cvc/yolo-world
* YOLOE (AGPL 3.0): https://github.com/THU-MIG/yoloe
* DOSOD (GPL 3.0): https://github.com/D-Robotics-AI-Lab/DOSOD
* YOLO-UniOW (GPL 3.0): https://github.com/THU-MIG/YOLO-UniOW
* OV-DEIM (weights CC BY-NC 4.0): https://www.libreyolo.com/docs/models/ov-deim
* OmDet-Turbo (Apache 2.0): https://github.com/om-ai-lab/OmDet and https://www.libreyolo.com/docs/models/omdet-turbo
* Grounding DINO (Apache 2.0): https://github.com/IDEA-Research/GroundingDINO
* Grounding DINO 1.5 (Edge is API only; LVIS minival comparison table): https://arxiv.org/abs/2405.10300
* LLMDet (Apache 2.0): https://huggingface.co/fushh7/LLMDet
* MobileCLIP (weights under Apple ML Research Model terms): https://github.com/apple/ml-mobileclip
