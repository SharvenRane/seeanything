# Models and licenses

The app code and the export toolkit are MIT (see LICENSE). Model weights keep their own licenses.
Nothing in this repository bundles weights: the toolkit downloads them from their official source
at export time, and the app loads exported files from its private storage. Licenses were checked
live on 2026-11-22 (GitHub license API, Hugging Face model card metadata).

| model | role | code license | weights license | source | bundled in APK | status |
|---|---|---|---|---|---|---|
| OWL-ViT B/32 (`google/owlvit-base-patch32`) | open vocabulary detector, image tower and its own CLIP text tower | Apache 2.0 (google-research/scenic) | Apache 2.0 (Hugging Face card) | https://huggingface.co/google/owlvit-base-patch32 | no | default backend |
| CLIP BPE vocabulary and merges (from the OWL-ViT repo) | tokenizer assets for runtime words | MIT (openai/CLIP) | n/a | same repo | yes, about 1.6 MB, allowed | default backend |
| MobileSAM (`vit_t`) | box prompted masks | Apache 2.0 | Apache 2.0 (weights in the same repo) | https://github.com/ChaoningZhang/MobileSAM | no | default backend |
| EdgeTAM (`checkpoints/edgetam.pt`, repo commit 7711e01) | box prompted masks in image mode (encoder plus box decoder); tracking memory later | Apache 2.0 | Apache 2.0 (README: "The EdgeTAM model checkpoints and code are licensed under Apache 2.0", checked 2026-11-23) | https://github.com/facebookresearch/EdgeTAM | no | default mask model of the `edgetam` recipe; MobileSAM stays as the `fp16i8` fallback until EdgeTAM is proven on the phone |
| YOLOE seg (Ultralytics) | optional fast path | AGPL 3.0 | AGPL 3.0 (enterprise license for closed use) | https://github.com/ultralytics/ultralytics | never | stub only: user downloaded at their own choice |
| MobileCLIP / MobileCLIP2 (text encoder YOLOE needs) | optional fast path | MIT code | Apple ML Research model terms, research only, no commercial products | https://github.com/apple/ml-mobileclip | never | stub only; the reason YOLOE is not the default |

Runtime libraries (not models, listed because they ship inside the debug APK):

| library | role | license | source | in the APK |
|---|---|---|---|---|
| LiteRT 2.4.0 (`com.google.ai.edge.litert:litert`, `litert-gpu`, `litert-npu-runtime-qualcomm`) | CompiledModel runtime, GPU accelerator, Qualcomm NPU dispatch and on device compiler plugin | Apache 2.0 | Google Maven | yes |
| Qualcomm QAIRT runtime 2.52.0 (`com.qualcomm.qti:qnn-runtime`) | libQnnHtp, libQnnHtpPrepare, Hexagon V75 skel and stub, libQnnSystem | Qualcomm AI Hub Model License (proprietary, per the Maven POM) | Maven Central, pulled at build time, never committed | yes, unless built with `-Pqnn=false`; read the license before any public release |

Rules this repo follows:

* Never bundle non commercial or research only weights (EdgeSAM, MobileCLIP, anything under a
  non commercial license) in the APK, the repo or a release.
* Public data only for calibration and evaluation: COCO train2017 (coco128 subset) for calibration,
  COCO val2017 for the drift report.
* Every exported file carries the license of the weights it came from; the app's model folder
  ships this table as `MODELS.md` next to the files.
