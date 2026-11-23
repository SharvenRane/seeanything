"""Speed variants for the phone (2026-11-23): byte pixel inputs, batched box decoders, EdgeTAM masks.

Files written to --out (all FP16 weights through the same float casting recipe as export.py):

  owl_image_fp16i8         OWL-ViT image tower, int8 pixel input (byte - 128)
  sam_encoder_fp16i8       MobileSAM encoder (rank 4 TinyViT), int8 pixel input
  sam_decoder_fp16b4       MobileSAM box decoder, 4 boxes per call
  edgetam_encoder_fp16i8   EdgeTAM image encoder, int8 pixel input, squashed 1024 x 1024
  edgetam_decoder_fp16b4   EdgeTAM box decoder, 4 boxes per call

Each gets an .io.json sidecar; pixel inputs are declared int8 with scale 1/255 and zero point -128.

Checks written to --report (JSON):
  torch    wrappers against the upstream predictors (EdgeTAM image predictor, single box MobileSAM)
  tflite   each new file against its float reference on COCO val images and ground truth boxes
           (XNNPACK on CPU): detector output differences, mask IoU against the PyTorch reference and
           against the COCO ground truth masks, EdgeTAM against MobileSAM on the same boxes
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from .data import Coco, load_rgb, mask_from_logits, owl_input, sam_input
from .export import mobilesam_checkpoint, quantize, to_tflite
from .wrappers import (MAX_BOXES, OWL_SIZE, PIXEL_SCALE, PIXEL_ZERO_POINT, SAM_SIZE, BytePixels, EdgeTamBoxDecoder,
                       EdgeTamEncoder, OwlImageTower, SamBoxDecoder, SamBoxDecoderBatch, SamEncoder, load_edgetam,
                       load_mobilesam, load_owl)

LOW = 256


def log(msg: str) -> None:
    print(f"[fast {time.strftime('%H:%M:%S')}] {msg}", flush=True)


def to_bytes(x01: np.ndarray) -> np.ndarray:
    """NHWC float 0..1 (from uint8 images) -> the int8 (byte - 128) the byte graphs take."""
    b = np.clip(np.rint(x01 * 255.0), 0, 255).astype(np.int16)
    return (b - 128).astype(np.int8)


def edgetam_input(img: np.ndarray) -> np.ndarray:
    """Squash resize to 1024 x 1024 (SAM2Transforms), NHWC float in 0..1."""
    import cv2

    x = cv2.resize(img, (SAM_SIZE, SAM_SIZE), interpolation=cv2.INTER_LINEAR)
    return (x.astype(np.float32) / 255.0)[None]


def edgetam_box(b, h: int, w: int) -> np.ndarray:
    return np.array([b[0] * SAM_SIZE / w, b[1] * SAM_SIZE / h, b[2] * SAM_SIZE / w, b[3] * SAM_SIZE / h], np.float32)


def edgetam_mask(low: np.ndarray, h: int, w: int) -> np.ndarray:
    import cv2

    return cv2.resize(low.astype(np.float32), (w, h), interpolation=cv2.INTER_LINEAR) > 0.0


def pad_boxes(boxes: list[np.ndarray]) -> np.ndarray:
    out = np.zeros((MAX_BOXES, 4), np.float32)
    out[:, 2:] = 1.0
    for k, b in enumerate(boxes[:MAX_BOXES]):
        out[k] = b
    return out


def write_sidecar(p: Path, pixel_inputs: tuple[int, ...] = ()) -> None:
    from .runtimes import io_spec

    spec = io_spec(p)
    for k in pixel_inputs:
        spec["inputs"][k].update(dtype="int8", scale=PIXEL_SCALE, zero_point=PIXEL_ZERO_POINT, pixels=True)
    (p.parent / (p.stem + ".io.json")).write_text(json.dumps(spec, indent=1))


# ---------------------------------------------------------------- torch checks

def check_torch(et, sam, images: list[Path]) -> dict:
    from sam2.sam2_image_predictor import SAM2ImagePredictor

    enc, dec = EdgeTamEncoder(et), EdgeTamBoxDecoder(et)
    pred = SAM2ImagePredictor(et)
    worst_e, worst_m = 0.0, 0.0
    for f in images:
        x = edgetam_input(load_rgb(f))
        pred.set_image((x[0] * 255.0).round().astype(np.uint8))  # already 1024 x 1024: its resize is a no op
        xb = torch.from_numpy(np.rint(x * 255.0) / 255.0).float()
        e, h0, h1 = enc(xb)
        worst_e = max(worst_e, float((e - pred._features["image_embed"]).abs().max()))
        boxes = np.array([[200, 150, 700, 800], [50, 60, 400, 500]], np.float32)
        _, _, low = pred.predict(box=boxes, multimask_output=False, return_logits=True, normalize_coords=True)
        m, _ = dec(e, h0, h1, torch.from_numpy(boxes))
        worst_m = max(worst_m, float(np.abs(m.numpy() - np.asarray(low)[:, 0]).max()))
    single, batch = SamBoxDecoder(sam), SamBoxDecoderBatch(sam)
    emb = SamEncoder(sam)(torch.from_numpy(sam_input(load_rgb(images[0]))[0]))
    bx = torch.tensor([[100.0, 120.0, 400.0, 500.0], [10, 20, 900, 700], [500, 500, 600, 650], [0, 0, 1, 1]])
    mb, _ = batch(emb, bx)
    worst_b = max(float((mb[k] - single(emb, bx[k:k + 1])[0][0]).abs().max()) for k in range(4))
    return {"edgetam_max_abs_embedding_diff": worst_e, "edgetam_max_abs_mask_logit_diff": worst_m,
            "mobilesam_batch_vs_single_max_abs_diff": worst_b,
            "pass": worst_e < 1e-3 and worst_m < 1e-2 and worst_b < 1e-3}


# ---------------------------------------------------------------- export

def export_all(out: Path, tmp: Path, work: Path, edgetam_repo: str, calib_dir: str) -> dict:
    out.mkdir(parents=True, exist_ok=True)
    tmp.mkdir(parents=True, exist_ok=True)
    det = load_owl()
    sam = load_mobilesam(mobilesam_checkpoint(work), rank4=True)
    et = load_edgetam(edgetam_repo)
    with torch.no_grad():
        s_emb = SamEncoder(sam)(torch.rand(1, SAM_SIZE, SAM_SIZE, 3))
        e_emb = EdgeTamEncoder(et)(torch.rand(1, SAM_SIZE, SAM_SIZE, 3))
    i8 = lambda n: (torch.randint(-128, 128, (1, n, n, 3), dtype=torch.int8),)  # noqa: E731
    boxes = torch.tensor([[100.0, 120.0, 400.0, 500.0]] * MAX_BOXES)
    box1 = boxes[:1].clone()
    jobs = [
        ("owl_image", "fp16i8", BytePixels(OwlImageTower(det)), i8(OWL_SIZE), (0,)),
        ("sam_encoder", "fp16i8", BytePixels(SamEncoder(sam)), i8(SAM_SIZE), (0,)),
        ("sam_decoder", "fp16b4", SamBoxDecoderBatch(sam), (s_emb, boxes), ()),
        ("edgetam_encoder", "fp16i8", BytePixels(EdgeTamEncoder(et)), i8(SAM_SIZE), (0,)),
        # float pixel input, like the old fp16 graphs: on the S24 under LiteRT the byte input graphs fail to
        # compile for the NPU (their int8 to float CAST is the one op AI Hub placed on CPU, and the app
        # disables CPU fallback), so this is the file the edgetam recipe loads
        ("edgetam_encoder", "fp16", EdgeTamEncoder(et), (torch.rand(1, SAM_SIZE, SAM_SIZE, 3),), ()),
        ("edgetam_decoder", "fp16b4", EdgeTamBoxDecoder(et), (*e_emb, boxes), ()),
        # the S24 QNN delegate failed to invoke the batched decoder with the dynamic multimask switch;
        # single box and switch free variants for the NPU
        ("edgetam_decoder", "fp16", EdgeTamBoxDecoder(et, dynamic=False), (*e_emb, box1), ()),
        ("edgetam_decoder", "fp16d", EdgeTamBoxDecoder(et), (*e_emb, box1), ()),
        ("edgetam_decoder", "fp16b4n", EdgeTamBoxDecoder(et, dynamic=False), (*e_emb, boxes), ()),
    ]
    files = {}
    for g, v, mod, sample, pix in jobs:
        f32 = tmp / f"{g}_{v.replace('fp16', 'fp32')}.tflite"
        dst = out / f"{g}_{v}.tflite"
        if dst.exists() and (out / f"{g}_{v}.io.json").exists():
            log(f"have {dst.name}")
        else:
            log(f"{g} {v}: fp32 conversion")
            to_tflite(mod.eval(), sample, f32)
            write_sidecar(f32, pix)
            log(f"{g} {v}: fp16 weights")
            quantize(f32, "fp16", None, dst)
            write_sidecar(dst, pix)
        files[dst.name] = dst.stat().st_size
    return files


# ---------------------------------------------------------------- tflite checks

def check_tflite(out: Path, old: Path, work: Path, edgetam_repo: str, ann: str, images: str, n: int, k: int) -> dict:
    from .drift import gt_objects, mask_iou
    from .runtimes import TfliteRunner, TorchRunner

    coco = Coco(ann, images)
    ids = coco.subset(30, seed=1)[:n]  # the same 12 images as the S24 drift table
    sam = load_mobilesam(mobilesam_checkpoint(work), rank4=True)
    et = load_edgetam(edgetam_repo)
    ref_enc, ref_dec = TorchRunner(SamEncoder(sam)), TorchRunner(SamBoxDecoder(sam))
    ref_eenc, ref_edec = TorchRunner(EdgeTamEncoder(et)), TorchRunner(EdgeTamBoxDecoder(et))
    owl_new, owl_old = TfliteRunner(out / "owl_image_fp16i8.tflite"), TfliteRunner(old / "owl_image_fp16.tflite")
    s_enc = TfliteRunner(out / "sam_encoder_fp16i8.tflite")
    s_dec_b, s_dec_1 = TfliteRunner(out / "sam_decoder_fp16b4.tflite"), TfliteRunner(old / "sam_decoder_fp16.tflite")
    e_enc, e_dec = TfliteRunner(out / "edgetam_encoder_fp16i8.tflite"), TfliteRunner(out / "edgetam_decoder_fp16b4.tflite")
    e_dec1 = TfliteRunner(out / "edgetam_decoder_fp16.tflite")  # single box, no dynamic multimask switch
    e_dec1d = TfliteRunner(out / "edgetam_decoder_fp16d.tflite")  # single box with the switch (the app's file)
    e_encf = TfliteRunner(out / "edgetam_encoder_fp16.tflite")  # float input, the app's file

    enc_diff = []
    owl_diff = {"class_embeds_cos_min": 1.0, "boxes_max_abs": 0.0, "logit_scale_max_abs": 0.0}
    iou = {k2: [] for k2 in ("sam_b4_vs_sam_single", "sam_i8b4_vs_torch", "sam_torch_vs_gt", "sam_i8b4_vs_gt",
                             "edgetam_tflite_vs_torch", "edgetam_torch_vs_gt", "edgetam_tflite_vs_gt",
                             "edgetam_tflite_vs_sam_torch", "edgetam_single_nodyn_vs_torch",
                             "edgetam_single_nodyn_vs_gt", "edgetam_single_dyn_vs_torch", "edgetam_single_dyn_vs_gt",
                             "edgetam_float_enc_vs_torch", "edgetam_float_enc_vs_gt")}
    for i in ids:
        img = load_rgb(coco.path(i))
        h, w = img.shape[:2]
        x = owl_input(img)
        a = owl_new(to_bytes(x))
        b = owl_old(np.rint(x * 255.0).astype(np.float32) / 255.0)
        ca, cb = a[0].reshape(-1, 512), b[0].reshape(-1, 512)
        cos = np.sum(ca * cb, 1) / (np.linalg.norm(ca, axis=1) * np.linalg.norm(cb, axis=1) + 1e-9)
        owl_diff["class_embeds_cos_min"] = min(owl_diff["class_embeds_cos_min"], float(cos.min()))
        owl_diff["boxes_max_abs"] = max(owl_diff["boxes_max_abs"], float(np.abs(a[3] - b[3]).max()))
        owl_diff["logit_scale_max_abs"] = max(owl_diff["logit_scale_max_abs"], float(np.abs(a[2] - b[2]).max()))

        gtb, gtm = gt_objects(coco, i, k)
        if not gtb:
            continue
        xs, s = sam_input(img)
        e_ref = ref_enc(xs)[0]
        e_new = s_enc(to_bytes(xs))[0]
        sb = [(np.array(bb) * s).astype(np.float32) for bb in gtb]
        mb_ref = s_dec_b(e_ref, pad_boxes(sb))[0]
        mb_new = s_dec_b(e_new, pad_boxes(sb))[0]
        xe = edgetam_input(img)
        et_ref = ref_eenc(xe)
        et_new = e_enc(to_bytes(xe))
        et_f = e_encf(np.rint(xe * 255.0).astype(np.float32) / 255.0)
        enc_diff.append(max(float(np.abs(a2 - b2).max()) for a2, b2 in zip(et_f, et_ref)))
        eb = pad_boxes([edgetam_box(bb, h, w) for bb in gtb])
        me_ref = ref_edec(*et_ref, eb)[0]
        me_new = e_dec(*et_new, eb)[0]
        for j, (bb, g) in enumerate(zip(sb, gtm)):
            m_torch = mask_from_logits(ref_dec(e_ref, bb[None])[0][0], s, h, w)
            m_single = mask_from_logits(s_dec_1(e_ref, bb[None])[0].reshape(LOW, LOW), s, h, w)
            m_b4 = mask_from_logits(mb_ref[j], s, h, w)
            m_i8b4 = mask_from_logits(mb_new[j], s, h, w)
            m_et = edgetam_mask(me_ref[j], h, w)
            m_et_new = edgetam_mask(me_new[j], h, w)
            iou["sam_b4_vs_sam_single"].append(mask_iou(m_b4, m_single))
            iou["sam_i8b4_vs_torch"].append(mask_iou(m_i8b4, m_torch))
            iou["sam_torch_vs_gt"].append(mask_iou(m_torch, g))
            iou["sam_i8b4_vs_gt"].append(mask_iou(m_i8b4, g))
            iou["edgetam_tflite_vs_torch"].append(mask_iou(m_et_new, m_et))
            iou["edgetam_torch_vs_gt"].append(mask_iou(m_et, g))
            iou["edgetam_tflite_vs_gt"].append(mask_iou(m_et_new, g))
            iou["edgetam_tflite_vs_sam_torch"].append(mask_iou(m_et_new, m_torch))
            m_1 = edgetam_mask(e_dec1(*et_new, eb[j:j + 1])[0].reshape(LOW, LOW), h, w)
            iou["edgetam_single_nodyn_vs_torch"].append(mask_iou(m_1, m_et))
            iou["edgetam_single_nodyn_vs_gt"].append(mask_iou(m_1, g))
            m_1d = edgetam_mask(e_dec1d(*et_new, eb[j:j + 1])[0].reshape(LOW, LOW), h, w)
            iou["edgetam_single_dyn_vs_torch"].append(mask_iou(m_1d, m_et))
            iou["edgetam_single_dyn_vs_gt"].append(mask_iou(m_1d, g))
            m_f = edgetam_mask(e_dec1d(*et_f, eb[j:j + 1])[0].reshape(LOW, LOW), h, w)
            iou["edgetam_float_enc_vs_torch"].append(mask_iou(m_f, m_et))
            iou["edgetam_float_enc_vs_gt"].append(mask_iou(m_f, g))
        log(f"image {i}: {len(gtb)} objects")
    summ = {k2: {"n": len(v), "mean": float(np.mean(v)), "p05": float(np.percentile(v, 5))} for k2, v in iou.items() if v}
    return {"images": len(ids), "owl_fp16i8_vs_fp16": owl_diff, "edgetam_encoder_fp16_max_abs_vs_torch": max(enc_diff),
            "mask_iou": summ}


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(prog="seeanything_export.export_fast")
    ap.add_argument("--out", default="/work/models_fast")
    ap.add_argument("--tmp", default="/work/models_fast_fp32")
    ap.add_argument("--old", default="/work/models", help="folder with the current fp16 files (float input)")
    ap.add_argument("--work", default="/work")
    ap.add_argument("--edgetam", default="/work/EdgeTAM")
    ap.add_argument("--calib", default="/data/coco128/images/train2017")
    ap.add_argument("--ann", default="/data/annotations/instances_val2017.json")
    ap.add_argument("--images", default="/data/val2017")
    ap.add_argument("--n", type=int, default=12)
    ap.add_argument("--boxes-per-image", type=int, default=4)
    ap.add_argument("--report", default="/out/fast/report.json")
    ap.add_argument("--steps", default="torch,export,tflite")
    a = ap.parse_args(argv)
    torch.set_grad_enabled(False)
    steps = a.steps.split(",")
    rep_f = Path(a.report)
    rep_f.parent.mkdir(parents=True, exist_ok=True)
    rep = json.loads(rep_f.read_text()) if rep_f.exists() else {}
    if "torch" in steps:
        imgs = sorted(Path(a.images).glob("*.jpg"))[:3]
        sam = load_mobilesam(mobilesam_checkpoint(Path(a.work)))
        rep["torch"] = check_torch(load_edgetam(a.edgetam), sam, imgs)
        log(f"torch checks {json.dumps(rep['torch'])}")
        rep_f.write_text(json.dumps(rep, indent=1))
    if "export" in steps:
        rep["files"] = export_all(Path(a.out), Path(a.tmp), Path(a.work), a.edgetam, a.calib)
        rep_f.write_text(json.dumps(rep, indent=1))
    if "tflite" in steps:
        rep["tflite"] = check_tflite(Path(a.out), Path(a.old), Path(a.work), a.edgetam, a.ann, a.images, a.n,
                                     a.boxes_per_image)
        log(f"tflite checks {json.dumps(rep['tflite'])}")
        rep_f.write_text(json.dumps(rep, indent=1))
    log("done")


if __name__ == "__main__":
    main()
