"""Equivalence checks: our wrappers against the upstream forward passes, on real images.

1. OWL-ViT: wrapper image tower + wrapper text tower + our dot product head must reproduce
   OwlViTForObjectDetection(input_ids, pixel_values).logits and .pred_boxes.
2. MobileSAM: wrapper encoder + box decoder must reproduce SamPredictor.predict(box=...,
   multimask_output=False) low resolution logits when fed the same preprocessed pixels.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

from .data import COCO_PROMPT, load_rgb, owl_input, sam_input
from .export import mobilesam_checkpoint, tokenize, tokenizer
from .wrappers import CLIP_MEAN, CLIP_STD, OwlImageTower, OwlTextTower, SamBoxDecoder, SamEncoder, load_mobilesam, load_owl


def owl_logits(ce, shift, scale, te):
    """The app's head: (ce . te + shift) * scale, shapes [P, D], [P], [P], [Q, D] -> [P, Q]."""
    return (ce @ te.T + shift[:, None]) * scale[:, None]


def check_owl(images: list[Path]) -> dict:
    det = load_owl()
    img_t, txt_t, tok = OwlImageTower(det), OwlTextTower(det), tokenizer()
    words = ["cup", "dog", "person", "banana", "traffic light"]
    texts = [COCO_PROMPT.format(w) for w in words]
    ids = torch.from_numpy(tokenize(tok, texts))
    worst_l, worst_b = 0.0, 0.0
    for f in images:
        x = torch.from_numpy(owl_input(load_rgb(f)))
        pv = (x.permute(0, 3, 1, 2) - torch.tensor(CLIP_MEAN).view(1, 3, 1, 1)) / torch.tensor(CLIP_STD).view(1, 3, 1, 1)
        ref = det(input_ids=ids.long(), pixel_values=pv, attention_mask=(ids != 0).long())
        ce, sh, sc, bx = img_t(x)
        te = torch.cat([txt_t(ids[i:i + 1]) for i in range(len(words))])
        lg = owl_logits(ce[0], sh[0], sc[0], te)
        worst_l = max(worst_l, float((lg - ref.logits[0]).abs().max()))
        worst_b = max(worst_b, float((bx[0] - ref.pred_boxes[0]).abs().max()))
    return {"images": len(images), "max_abs_logit_diff": worst_l, "max_abs_box_diff": worst_b,
            "pass": worst_l < 1e-3 and worst_b < 1e-4}


def check_sam(images: list[Path], work: Path) -> dict:
    from mobile_sam import SamPredictor

    sam = load_mobilesam(mobilesam_checkpoint(work))
    enc, dec = SamEncoder(sam), SamBoxDecoder(sam)
    pred = SamPredictor(sam)
    worst_e, worst_m = 0.0, 0.0
    for f in images:
        img = load_rgb(f)
        x, s = sam_input(img)
        # feed SamPredictor the exact same resized image so only the model path differs
        h, w = img.shape[:2]
        nh, nw = int(h * s + 0.5), int(w * s + 0.5)
        resized = (x[0, :nh, :nw] * 255.0)
        t = torch.from_numpy(resized).permute(2, 0, 1)[None].contiguous()
        pred.set_torch_image(t, (h, w))
        e = enc(torch.from_numpy(x))
        worst_e = max(worst_e, float((e - pred.features).abs().max()))
        box = np.array([w * 0.2, h * 0.2, w * 0.7, h * 0.8])
        _, _, low = pred.predict(box=box, multimask_output=False, return_logits=True)
        # SamPredictor scales x and y by their own rounded ratios; mirror it so only the model differs
        sb = box * np.array([nw / w, nh / h, nw / w, nh / h])
        m, _ = dec(e, torch.from_numpy(sb.astype(np.float32))[None])
        worst_m = max(worst_m, float(np.abs(m[0].numpy() - low[0]).max()))
    return {"images": len(images), "max_abs_embedding_diff": worst_e, "max_abs_mask_logit_diff": worst_m,
            "pass": worst_e < 1e-3 and worst_m < 1e-2}


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(prog="seeanything_export.check")
    ap.add_argument("--images", default="/data/val2017")
    ap.add_argument("--n", type=int, default=4)
    ap.add_argument("--work", default="/work")
    ap.add_argument("--out", default="/out/check.json")
    a = ap.parse_args(argv)
    torch.set_grad_enabled(False)
    imgs = sorted(Path(a.images).glob("*.jpg"))[: a.n]
    res = {"owl": check_owl(imgs), "sam": check_sam(imgs, Path(a.work))}
    print(json.dumps(res, indent=1))
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(res, indent=1))
    sys.exit(0 if res["owl"]["pass"] and res["sam"]["pass"] else 1)


if __name__ == "__main__":
    main()
