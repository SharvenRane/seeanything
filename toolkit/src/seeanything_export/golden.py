"""Golden vectors for the app's Kotlin unit tests, produced by the same Python code the drift report uses.

  tokenizer_golden.tsv  text <TAB> 16 input ids from the Hugging Face OWL-ViT tokenizer
  owlpost_golden.txt    a small synthetic head case: inputs, sigmoid scores, decoded detections
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from .data import COCO_PROMPT
from .owl_post import owl_decode, owl_probs

WORDS = ["cup", "keys", "dog", "potted plant", "teddy bear", "hair drier", "traffic light", "red cup",
         "Coffee Mug", "  spaced   out  words ", "t-shirt", "dog's toy", "3d glasses", "e-reader",
         "sunglasses", "earbuds", "remote control", "wine glass", "toothbrush", "a b c d e f g h i j k l m n o p q",
         "über", "café", "naïve", "smörgåsbord", "television", "😀 emoji", "cat & dog", "50 cent coin",
         "book, keys", "laptop"]


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(prog="seeanything_export.golden")
    ap.add_argument("--out", default="/out/golden")
    a = ap.parse_args(argv)
    from .export import tokenize, tokenizer

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    tok = tokenizer()
    texts = WORDS + [COCO_PROMPT.format(w) for w in WORDS[:10]]
    ids = tokenize(tok, texts)
    with open(out / "tokenizer_golden.tsv", "w", encoding="utf-8", newline="\n") as fh:
        for t, row in zip(texts, ids):
            fh.write(t.replace("\t", " ") + "\t" + " ".join(str(int(v)) for v in row) + "\n")

    rng = np.random.default_rng(7)
    p, d, q, w, h = 12, 8, 3, 640, 480
    ce = rng.normal(size=(p, d)).astype(np.float32)
    ce /= np.linalg.norm(ce, axis=1, keepdims=True)
    te = rng.normal(size=(q, d)).astype(np.float32)
    te /= np.linalg.norm(te, axis=1, keepdims=True)
    shift = rng.normal(scale=0.5, size=p).astype(np.float32)
    scale = (rng.uniform(1.0, 8.0, size=p)).astype(np.float32)
    centers = rng.uniform(0.2, 0.8, size=(p, 2))
    sizes = rng.uniform(0.05, 0.3, size=(p, 2))
    centers[1] = centers[0] + 0.01  # an overlapping pair so NMS has work
    sizes[1] = sizes[0]
    boxes = np.concatenate([centers, sizes], 1).astype(np.float32)
    probs = owl_probs(ce, shift, scale, te)
    dets = owl_decode(probs, boxes, w, h, conf=0.10, nms_iou=0.5, max_det=50)

    def line(k, arr):
        return k + " " + " ".join(repr(float(x)) for x in np.asarray(arr).reshape(-1)) + "\n"

    with open(out / "owlpost_golden.txt", "w", newline="\n") as fh:
        fh.write(f"dims {p} {d} {q} {w} {h}\n")
        fh.write(line("ce", ce))
        fh.write(line("te", te))
        fh.write(line("shift", shift))
        fh.write(line("scale", scale))
        fh.write(line("boxes", boxes))
        fh.write(line("probs", probs))
        fh.write(f"ndet {len(dets)}\n")
        for b, s, c in zip(dets.boxes, dets.scores, dets.classes):
            fh.write(line("det", [*b, s, c]))
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
