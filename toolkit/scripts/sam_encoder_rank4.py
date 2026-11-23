"""Re-export the MobileSAM encoder with TinyViT's window partition rewritten in rank 4 tensors,
check it is numerically the same model, and profile it on the S24 NPU in AI Hub."""
import json
from pathlib import Path

import numpy as np
import torch

from seeanything_export.data import load_rgb, sam_input
from seeanything_export.export import calib_images, mobilesam_checkpoint, quantize, to_tflite
from seeanything_export.runtimes import TfliteRunner, io_spec
from seeanything_export.wrappers import SAM_SIZE, SamEncoder, load_mobilesam

torch.set_grad_enabled(False)
torch.set_num_threads(1)
out = Path("/work/models_r4")
out.mkdir(exist_ok=True)
ck = mobilesam_checkpoint(Path("/work"))
ref = SamEncoder(load_mobilesam(ck)).eval()
r4 = SamEncoder(load_mobilesam(ck, rank4=True)).eval()
x, _ = sam_input(load_rgb("/data/val2017/000000039769.jpg"))
a, b = ref(torch.from_numpy(x)), r4(torch.from_numpy(x))
res = {"max_abs_diff_vs_upstream": float((a - b).abs().max())}
print(res, flush=True)
to_tflite(r4, (torch.rand(1, SAM_SIZE, SAM_SIZE, 3),), out / "sam_encoder_fp32.tflite")
cal = [(sam_input(load_rgb(f))[0],) for f in calib_images("/data/coco128/images/train2017", 64)]
for v in ("fp16", "w8a8", "w8a16"):
    quantize(out / "sam_encoder_fp32.tflite", v, cal if v != "fp16" else None, out / f"sam_encoder_{v}.tflite")
for p in sorted(out.glob("*.tflite")):
    (out / (p.stem + ".io.json")).write_text(json.dumps(io_spec(p), indent=1))
t32 = TfliteRunner(out / "sam_encoder_fp32.tflite", 1)(x)[0]
res["tflite_fp32_vs_torch"] = float(np.abs(t32 - a.numpy()).max())

import qai_hub as hub
from seeanything_export.aihub import summarize_profile

dev = hub.Device("Samsung Galaxy S24")
jobs = {}
for v in ("fp16", "w8a8", "w8a16"):
    m = hub.upload_model(str(out / f"sam_encoder_{v}.tflite"))
    jobs[v] = hub.submit_inference_job(m, dev, inputs=None, profile=True, name=f"seeanything sam_encoder rank4 {v} npu",
                                       options="--compute_unit npu")
for v, j in jobs.items():
    st = j.wait()
    res[v] = {"job": j.job_id, **(summarize_profile(j.download_profile()) if st.success else {"error": st.message})}
    res[v].pop("all_times_ms", None)
    print(v, res[v], flush=True)
Path("/out/aihub/sam_encoder_rank4.json").write_text(json.dumps(res, indent=1))
