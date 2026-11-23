"""Which ops break the MobileSAM static INT8 graphs? Quantize with sets of ops kept float and measure
mask IoU against the PyTorch reference on the drift reference images (ground truth box prompts)."""
import json
import pickle
import sys
from pathlib import Path

import numpy as np
import torch

from seeanything_export.data import Coco, load_rgb, sam_input
from seeanything_export.drift import rle, rle_iou, sam_masks
from seeanything_export.export import calib_boxes, calib_images, mobilesam_checkpoint, quantize
from seeanything_export.runtimes import TfliteRunner
from seeanything_export.wrappers import SamEncoder, load_mobilesam

N = int(sys.argv[1]) if len(sys.argv) > 1 else 4
M = Path("/work/models")
X = Path("/work/maskexp")
X.mkdir(exist_ok=True)
torch.set_grad_enabled(False)
sam = load_mobilesam(mobilesam_checkpoint(Path("/work")))
enc_t = SamEncoder(sam).eval()
cal_enc, cal_dec = [], []
for f in calib_images("/data/coco128/images/train2017", 64):
    img = load_rgb(f)
    x, s = sam_input(img)
    cal_enc.append((x,))
    e = enc_t(torch.from_numpy(x)).numpy()
    for b in calib_boxes(f, *img.shape[:2])[:4]:
        cal_dec.append((e, (b * s).astype(np.float32)[None]))
cal_dec = cal_dec[:160]

R = pickle.load(open(f"/work/drift/ref_{N}.pkl", "rb"))
coco = Coco("/data/annotations/instances_val2017.json", "/data/val2017")
enc32 = TfliteRunner(M / "sam_encoder_fp32.tflite", 8)
dec32 = TfliteRunner(M / "sam_decoder_fp32.tflite", 8)
cache = {}
for i in R["ids"]:
    xs, s = sam_input(load_rgb(coco.path(i)))
    cache[i] = (xs, s, enc32(xs)[0])


def score(enc, dec):
    ious = []
    for i in R["ids"]:
        info = R["img"][i]
        h, w = info["hw"]
        xs, s, e32 = cache[i]
        e = e32 if enc is None else enc(xs)[0]
        vm, _ = sam_masks(None, dec, xs, s, info["boxes"], h, w, emb=e)
        ious += [rle_iou(r, rle(m)) for r, m in zip(info["ref"], vm)]
    return float(np.mean(ious)), len(ious)


res = {}
DEC_SETS = {"none": (), "div_sqrt": ("DIV", "SQRT"), "layernorm": ("DIV", "SQRT", "MEAN", "SQUARED_DIFFERENCE", "RSQRT"),
            "layernorm_softmax": ("DIV", "SQRT", "MEAN", "SQUARED_DIFFERENCE", "RSQRT", "SOFTMAX"),
            "transpose_conv": ("CONV_2D_TRANSPOSE",), "gelu": ("GELU",)}
for name, ops in DEC_SETS.items():
    p = X / f"dec_w8a16_{name}.tflite"
    quantize(M / "sam_decoder_fp32.tflite", "w8a16", cal_dec, p, ops)
    res[f"decoder w8a16 float[{name}]"] = score(None, TfliteRunner(p, 1))
    print(name, res[f"decoder w8a16 float[{name}]"], flush=True)
for name, ops in {"none": (), "div_sqrt": ("DIV", "SQRT"), "layernorm": ("DIV", "SQRT", "MEAN", "SQUARED_DIFFERENCE", "RSQRT")}.items():
    p = X / f"enc_w8a8_{name}.tflite"
    try:
        quantize(M / "sam_encoder_fp32.tflite", "w8a8", cal_enc, p, ops)
        res[f"encoder w8a8 float[{name}]"] = score(TfliteRunner(p, 8), dec32)
    except Exception as ex:
        res[f"encoder w8a8 float[{name}]"] = f"{type(ex).__name__}: {str(ex)[:120]}"
    print(name, res[f"encoder w8a8 float[{name}]"], flush=True)
Path("/out/maskexp.json").write_text(json.dumps(res, indent=1))
print(json.dumps(res, indent=1))
