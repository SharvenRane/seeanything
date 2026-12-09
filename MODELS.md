# Models and licenses

The app code and the export toolkit are MIT (see LICENSE). Model weights keep their own licenses.
No weights are committed to git and none are inside the APK: the app loads exported files from its
private storage. Licenses were checked live on 2026-11-22 and again on 2026-12-09 (GitHub repos,
Hugging Face model card metadata, Maven POM).

**Prebuilt files.** `scripts/get_models.sh` downloads LiteRT conversions of the three Apache 2.0
checkpoints below from this repository's `models-v1` release and checks each against
`scripts/models.sha256`. Apache 2.0 allows redistributing modified versions with a copy of the
license and a note of the changes. Changes made: the PyTorch checkpoints were wrapped (OWL-ViT split
into an image tower and a text tower with the prompt head moved to Kotlin; EdgeTAM and MobileSAM in
image mode with a single box decoder), converted to LiteRT with litert-torch, and stored with FP16
weights (`*_fp16*`) or dynamic INT8 weights (`*_int8dyn`). The license text ships next to the files
as `LICENSE-Apache-2.0.txt` (copy in `licenses/`). To rebuild them from the original checkpoints, use
the toolkit (README, "Export the models").

| model | role | code license | weights license | source | bundled in APK | status |
|---|---|---|---|---|---|---|
| OWL-ViT B/32 (`google/owlvit-base-patch32`) | open vocabulary detector, image tower and its own CLIP text tower | Apache 2.0 (google-research/scenic) | Apache 2.0 (Hugging Face card) | https://huggingface.co/google/owlvit-base-patch32 | no | default backend |
| CLIP BPE vocabulary and merges (from the OWL-ViT repo) | tokenizer assets for runtime words | MIT (openai/CLIP) | n/a | same repo | yes, about 1.6 MB, allowed | default backend |
| MobileSAM (`vit_t`) | box prompted masks | Apache 2.0 | Apache 2.0 (weights in the same repo) | https://github.com/ChaoningZhang/MobileSAM | no | masks for the GPU and CPU recipes, and `variant=fp16` on the NPU |
| EdgeTAM (`checkpoints/edgetam.pt`, repo commit 7711e01) | box prompted masks in image mode (encoder plus box decoder); tracking memory later | Apache 2.0 | Apache 2.0 (README: "The EdgeTAM model checkpoints and code are licensed under Apache 2.0", checked 2026-11-23) | https://github.com/facebookresearch/EdgeTAM | no | default mask model (NPU recipe `edgetam`, measured on an S24+ on 2026-11-23) |
| YOLOE seg (Ultralytics) | optional fast path | AGPL 3.0 | AGPL 3.0 (enterprise license for closed use) | https://github.com/ultralytics/ultralytics | never | stub only: user downloaded at their own choice |
| MobileCLIP / MobileCLIP2 (text encoder YOLOE needs) | optional fast path | MIT code | Apple ML Research model terms, research only, no commercial products | https://github.com/apple/ml-mobileclip | never | stub only; the reason YOLOE is not the default |

Runtime libraries (not models, listed because they ship inside the debug APK):

| library | role | license | source | in the APK |
|---|---|---|---|---|
| LiteRT 2.4.0 (`com.google.ai.edge.litert:litert`, `litert-gpu`, `litert-npu-runtime-qualcomm`) | CompiledModel runtime, GPU accelerator, Qualcomm NPU dispatch and on device compiler plugin | Apache 2.0 | Google Maven | yes |
| Qualcomm QAIRT runtime 2.52.0 (`com.qualcomm.qti:qnn-runtime`) | libQnnHtp, libQnnHtpPrepare, Hexagon V75 skel and stub, libQnnSystem | Qualcomm AI Hub Model License (proprietary, per the Maven POM) | Maven Central, pulled at build time, never committed | yes, unless built with `-Pqnn=false` (see below) |

The Qualcomm license (read 2026-12-09, section 1) allows distributing the runtime "solely in object
code format and as incorporated in Your software application", never on its own, and section 2
lists applications it may not be used for (among them biometric identification, law enforcement,
employment, education and critical infrastructure). That is why the libraries are only ever inside
the APK and never in git or a release on their own. Anyone who builds or ships an APK with them
accepts those terms; build with `-Pqnn=false` to leave them out (the app then runs on GPU or CPU).

Rules this repo follows:

* Never bundle non commercial or research only weights (EdgeSAM, MobileCLIP, anything under a
  non commercial license) in the APK, the repo or a release.
* Public data only for calibration and evaluation: COCO train2017 (coco128 subset) for calibration,
  COCO val2017 for the drift report.
* Every exported file carries the license of the weights it came from; the app's model folder
  ships this table as `MODELS.md` next to the files.
