"""Export the on device models to LiteRT (.tflite) in FP32, FP16 weights and INT8 variants.

Variants (names are used everywhere else, including the app's model folder):
  fp32      litert-torch conversion, float32 weights and compute
  fp16      FP16 weights (float casting recipe); GPU and NPU delegates compute in FP16
  int8dyn   int8 channelwise weights, activations quantized on the fly (CPU / XNNPACK path)
  w8a16     static int8 weights, int16 activations, calibrated (Qualcomm NPU friendly, what
            Qualcomm profiles OWL-ViT with)
  w8a8      static int8 weights and activations, calibrated (fastest, most drift)

ONNX FP32 of every graph is written too, as the ONNX Runtime mobile fallback format.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from .data import CALIB_WORDS, COCO_PROMPT, load_rgb, owl_input, sam_input
from .wrappers import (OWL_ID, OWL_SIZE, OWL_TEXT_LEN, SAM_SIZE, OwlImageTower, OwlTextTower, SamBoxDecoder,
                       SamEncoder, load_mobilesam, load_owl)

VARIANTS = ["fp32", "fp16", "int8dyn", "w8a16", "w8a8"]
MOBILESAM_URL = "https://raw.githubusercontent.com/ChaoningZhang/MobileSAM/master/weights/mobile_sam.pt"


def log(msg: str) -> None:
    print(f"[export {time.strftime('%H:%M:%S')}] {msg}", flush=True)


def tokenizer():
    from transformers import OwlViTProcessor

    return OwlViTProcessor.from_pretrained(OWL_ID).tokenizer


def tokenize(tok, texts: list[str]) -> np.ndarray:
    enc = tok(texts, padding="max_length", max_length=OWL_TEXT_LEN, truncation=True, return_tensors="np")
    return enc["input_ids"].astype(np.int32)


def mobilesam_checkpoint(work: Path) -> str:
    p = work / "weights" / "mobile_sam.pt"
    if not p.exists():
        import urllib.request

        p.parent.mkdir(parents=True, exist_ok=True)
        log(f"downloading {MOBILESAM_URL}")
        urllib.request.urlretrieve(MOBILESAM_URL, p)
    return str(p)


# ---------------------------------------------------------------- conversion

def to_tflite(module: torch.nn.Module, sample: tuple, path: Path) -> None:
    import litert_torch

    t0 = time.time()
    m = litert_torch.convert(module.eval(), sample)
    m.export(str(path))
    log(f"  wrote {path.name} ({path.stat().st_size / 1e6:.1f} MB, {time.time() - t0:.0f} s)")


def to_onnx(module: torch.nn.Module, sample: tuple, path: Path, in_names, out_names) -> None:
    t0 = time.time()
    torch.onnx.export(module.eval(), sample, str(path), input_names=in_names, output_names=out_names,
                      opset_version=18, dynamo=False)
    log(f"  wrote {path.name} ({path.stat().st_size / 1e6:.1f} MB, {time.time() - t0:.0f} s)")


def signature(path: Path) -> tuple[str, list[str]]:
    from ai_edge_litert.interpreter import Interpreter

    it = Interpreter(model_path=str(path))
    sigs = it.get_signature_list()
    key = next(iter(sigs))
    return key, list(sigs[key]["inputs"])


def fp16_recipe():
    from ai_edge_quantizer import algorithm_manager, qtyping, recipe_manager

    rm = recipe_manager.RecipeManager()
    ops = qtyping.TFLOperationName
    for op in (ops.FULLY_CONNECTED, ops.CONV_2D, ops.DEPTHWISE_CONV_2D, ops.CONV_2D_TRANSPOSE, ops.EMBEDDING_LOOKUP):
        rm.add_weight_only_config(regex=".*", operation_name=op, num_bits=16,
                                  algorithm_key=algorithm_manager.AlgorithmName.FLOAT_CASTING)
    return rm.get_quantization_recipe()


def static_recipe(act_bits: int, float_ops: tuple[str, ...] = ()):
    """static_wi8_ai{8,16} for every supported op, except CONCATENATION (and any float_ops), which stay float.

    ai-edge-quantizer 0.10.1 crashes on the ViT class token concatenation ("Ranks of scales (4) and
    zps (4) must be the same as the tensor rank (3)"); that concat runs once per image, so leaving it
    float costs one dequantize and one quantize. float_ops names TFLOperationName members to keep
    float as well (used by the mask model experiments, see FLOAT_OPS).
    """
    from ai_edge_quantizer import algorithm_manager, qtyping, recipe_manager

    rm = recipe_manager.RecipeManager()
    rm.add_static_config(regex=".*", operation_name=qtyping.TFLOperationName.ALL_SUPPORTED,
                         activation_num_bits=act_bits, weight_num_bits=8)
    for op in ("CONCATENATION", *float_ops):
        rm.add_quantization_config(regex=".*", operation_name=qtyping.TFLOperationName[op],
                                   algorithm_key=algorithm_manager.AlgorithmName.NO_QUANTIZE)
    return rm.get_quantization_recipe()


def quantize(fp32: Path, variant: str, calib: list[tuple] | None, out: Path, float_ops: tuple[str, ...] = ()) -> None:
    from ai_edge_quantizer import calibrator, quantizer, recipe

    t0 = time.time()
    qt = quantizer.Quantizer(str(fp32))
    if variant == "fp16":
        qt.load_quantization_recipe(fp16_recipe())
    elif variant == "int8dyn":
        qt.load_quantization_recipe(recipe.dynamic_wi8_afp32())
    elif variant == "w8a16":
        qt.load_quantization_recipe(static_recipe(16, float_ops))
    elif variant == "w8a8":
        qt.load_quantization_recipe(static_recipe(8, float_ops))
    else:
        raise ValueError(variant)
    if qt.need_calibration:
        if not calib:
            raise ValueError(f"{variant} needs calibration data")
        key, names = signature(fp32)
        data = {key: [{n: np.asarray(a) for n, a in zip(names, s)} for s in calib]}
        res = qt.calibrate(data, mode=calibrator.CalibrationMode.CALIBRATION_PROFILER_BASED)
        qt.quantize(calibration_result=res).export_model(str(out), overwrite=True)
    else:
        qt.quantize().export_model(str(out), overwrite=True)
    log(f"  wrote {out.name} ({out.stat().st_size / 1e6:.1f} MB, {time.time() - t0:.0f} s)")


# ---------------------------------------------------------------- calibration sets

def calib_images(calib_dir: str, n: int) -> list[Path]:
    files = sorted(Path(calib_dir).glob("*.jpg"))[:n]
    if not files:
        raise FileNotFoundError(f"no calibration images in {calib_dir}")
    return files


def calib_boxes(img_path: Path, h: int, w: int) -> list[np.ndarray]:
    """YOLO format labels of coco128 (cls cx cy w h, normalised) -> xyxy pixel boxes."""
    lab = Path(str(img_path).replace("/images/", "/labels/")).with_suffix(".txt")
    out = []
    if lab.exists():
        for line in lab.read_text().split("\n"):
            p = line.split()
            if len(p) == 5:
                cx, cy, bw, bh = (float(v) for v in p[1:])
                out.append(np.array([(cx - bw / 2) * w, (cy - bh / 2) * h, (cx + bw / 2) * w, (cy + bh / 2) * h]))
    return out


# ---------------------------------------------------------------- main

def export_owl(out: Path, calib_dir: str, n_calib: int, variants: list[str]) -> dict:
    det = load_owl()
    img_t, txt_t = OwlImageTower(det).eval(), OwlTextTower(det).eval()
    tok = tokenizer()
    out.mkdir(parents=True, exist_ok=True)
    # tokenizer assets for the app (CLIP BPE vocab and merges, straight from the checkpoint repo)
    import shutil

    from huggingface_hub import hf_hub_download

    for name in ("vocab.json", "merges.txt"):
        shutil.copy(hf_hub_download(OWL_ID, name), out / name)
    meta = {"pad_id": int(tok.pad_token_id), "bos_id": int(tok.bos_token_id), "eos_id": int(tok.eos_token_id),
            "max_len": OWL_TEXT_LEN, "prompt": COCO_PROMPT}
    (out / "tokenizer_meta.json").write_text(json.dumps(meta, indent=1))

    sample_img = (torch.rand(1, OWL_SIZE, OWL_SIZE, 3),)
    sample_txt = (torch.from_numpy(tokenize(tok, [COCO_PROMPT.format("cup")])),)
    paths = {"owl_image": out / "owl_image_fp32.tflite", "owl_text": out / "owl_text_fp32.tflite"}
    log("owl image tower -> tflite fp32")
    to_tflite(img_t, sample_img, paths["owl_image"])
    log("owl text tower -> tflite fp32")
    to_tflite(txt_t, sample_txt, paths["owl_text"])
    log("onnx fp32 (fallback format)")
    to_onnx(img_t, sample_img, out / "owl_image_fp32.onnx", ["pixels"], ["class_embeds", "logit_shift", "logit_scale", "boxes"])
    to_onnx(txt_t, sample_txt, out / "owl_text_fp32.onnx", ["input_ids"], ["text_embed"])

    cal_img = [(owl_input(load_rgb(f)),) for f in calib_images(calib_dir, n_calib)]
    cal_txt = [(tokenize(tok, [COCO_PROMPT.format(w)]),) for w in CALIB_WORDS]
    for v in variants:
        if v == "fp32":
            continue
        log(f"owl {v}")
        quantize(paths["owl_image"], v, cal_img, out / f"owl_image_{v}.tflite")
        quantize(paths["owl_text"], v, cal_txt, out / f"owl_text_{v}.tflite")
    return {"calib_images": len(cal_img), "calib_words": len(cal_txt)}


def export_sam(out: Path, work: Path, calib_dir: str, n_calib: int, variants: list[str]) -> dict:
    sam = load_mobilesam(mobilesam_checkpoint(work))
    enc, dec = SamEncoder(sam).eval(), SamBoxDecoder(sam).eval()
    out.mkdir(parents=True, exist_ok=True)
    s_img = (torch.rand(1, SAM_SIZE, SAM_SIZE, 3),)
    with torch.no_grad():
        emb = enc(*s_img)
    s_dec = (emb, torch.tensor([[100.0, 120.0, 400.0, 500.0]]))
    paths = {"sam_encoder": out / "sam_encoder_fp32.tflite", "sam_decoder": out / "sam_decoder_fp32.tflite"}
    log("mobilesam encoder -> tflite fp32")
    to_tflite(enc, s_img, paths["sam_encoder"])
    log("mobilesam box decoder -> tflite fp32")
    to_tflite(dec, s_dec, paths["sam_decoder"])
    log("onnx fp32 (fallback format)")
    to_onnx(enc, s_img, out / "sam_encoder_fp32.onnx", ["pixels"], ["embeddings"])
    to_onnx(dec, s_dec, out / "sam_decoder_fp32.onnx", ["embeddings", "box"], ["mask_logits", "iou"])

    cal_enc, cal_dec = [], []
    files = calib_images(calib_dir, n_calib)
    for f in files:
        img = load_rgb(f)
        x, s = sam_input(img)
        cal_enc.append((x,))
        with torch.no_grad():
            e = enc(torch.from_numpy(x)).numpy()
        for b in calib_boxes(f, *img.shape[:2])[:4]:
            cal_dec.append((e, (b * s).astype(np.float32)[None]))
    for v in variants:
        if v == "fp32":
            continue
        log(f"sam {v}")
        quantize(paths["sam_encoder"], v, cal_enc, out / f"sam_encoder_{v}.tflite")
        quantize(paths["sam_decoder"], v, cal_dec[:256], out / f"sam_decoder_{v}.tflite")
    return {"calib_images": len(cal_enc), "calib_boxes": min(256, len(cal_dec))}


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(prog="seeanything_export.export")
    ap.add_argument("--what", choices=["owl", "sam", "all"], default="all")
    ap.add_argument("--out", default="/work/models")
    ap.add_argument("--work", default="/work")
    ap.add_argument("--calib", default="/data/coco128/images/train2017")
    ap.add_argument("--n-calib", type=int, default=128)
    ap.add_argument("--variants", default=",".join(VARIANTS))
    a = ap.parse_args(argv)
    torch.set_grad_enabled(False)
    out = Path(a.out)
    variants = a.variants.split(",")
    info = {}
    if a.what in ("owl", "all"):
        info["owl"] = export_owl(out, a.calib, a.n_calib, variants)
    if a.what in ("sam", "all"):
        info["sam"] = export_sam(out, Path(a.work), a.calib, a.n_calib, variants)
    # IO sidecars: the app needs scale and zero point to feed integer I/O models (LiteRT's Kotlin
    # TensorType exposes the element type but not the quantization parameters)
    from .runtimes import io_spec

    for p in sorted(out.glob("*.tflite")):
        (out / (p.stem + ".io.json")).write_text(json.dumps(io_spec(p), indent=1))
    info["files"] = {p.name: p.stat().st_size for p in sorted(out.glob("*")) if p.is_file()}
    (out / f"export_{a.what}.json").write_text(json.dumps(info, indent=1))
    log("done")


if __name__ == "__main__":
    main()
