"""GPU check: does the TFLite GPU delegate on the S24 take the FP32 graphs (the FP16 weight cast
graphs fell back to CPU entirely)?"""
import json
import sys

import qai_hub as hub

from seeanything_export.aihub import summarize_profile

dev = hub.Device("Samsung Galaxy S24")
jobs = {}
for g in sys.argv[1:]:
    m = hub.upload_model(f"/work/models/{g}_fp32.tflite")
    jobs[g] = hub.submit_inference_job(m, dev, inputs=None, profile=True, name=f"seeanything {g} fp32 gpu",
                                       options="--compute_unit gpu")
    print("submitted", g, jobs[g].job_id, flush=True)
res = {}
for g, j in jobs.items():
    st = j.wait()
    res[g] = {"job": j.job_id, **(summarize_profile(j.download_profile()) if st.success else {"error": st.message})}
    print(g, json.dumps({k: v for k, v in res[g].items() if k != "all_times_ms"}), flush=True)
json.dump(res, open("/out/aihub/gpu_fp32.json", "w"), indent=1)
