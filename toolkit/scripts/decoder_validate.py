"""Per tensor cosine similarity of the static w8a16 MobileSAM decoder against its float graph,
in graph order, using ai-edge-quantizer's own validator; prints the first tensors that drift."""
from pathlib import Path

import numpy as np
from ai_edge_quantizer import calibrator, quantizer
from ai_edge_quantizer.utils import validation_utils as vu

from seeanything_export.data import load_rgb, sam_input
from seeanything_export.export import calib_boxes, calib_images, signature, static_recipe
from seeanything_export.runtimes import TfliteRunner

M = Path("/work/models")
enc = TfliteRunner(M / "sam_encoder_fp32.tflite", 8)
cal = []
for f in calib_images("/data/coco128/images/train2017", 24):
    img = load_rgb(f)
    x, s = sam_input(img)
    e = enc(x)[0]
    for b in calib_boxes(f, *img.shape[:2])[:4]:
        cal.append({"args_0": e, "args_1": (b * s).astype(np.float32)[None]})
key, _ = signature(M / "sam_decoder_fp32.tflite")
qt = quantizer.Quantizer(str(M / "sam_decoder_fp32.tflite"))
qt.load_quantization_recipe(static_recipe(16))
res = qt.calibrate({key: cal}, mode=calibrator.CalibrationMode.CALIBRATION_PROFILER_BASED)
qt.quantize(calibration_result=res)
cr = qt.validate(test_data={key: cal[:6]}, error_metrics=[vu.ValidationErrorMetric.COSINE_SIMILARITY], num_threads=1)
d = cr.get_all_tensor_results()
n = 0
for k, v in d.items():
    c = float(np.mean(list(v.values())[0] if isinstance(v, dict) else v))
    if c < 0.995 and n < 40:
        print(f"COS {c:.4f} {k}", flush=True)
        n += 1
print("tensors", len(d))
