"""OWL-ViT head math and decoding. The app implements the same functions in Kotlin
(app/src/main/java/.../pipeline/OwlPost.kt); keep the two in step."""
from __future__ import annotations

import numpy as np

from .diff.match import Detections

DEPLOY_THRESHOLD = 0.10  # what the app draws
EVAL_CONF = 0.001
NMS_IOU = 0.5
MAX_DET = 100


def owl_probs(ce: np.ndarray, shift: np.ndarray, scale: np.ndarray, te: np.ndarray) -> np.ndarray:
    """ce [P, D], shift [P], scale [P], te [Q, D] -> sigmoid scores [P, Q]."""
    logits = (ce.astype(np.float64) @ te.astype(np.float64).T + shift[:, None]) * scale[:, None]
    return 1.0 / (1.0 + np.exp(-logits))


def cxcywh_to_xyxy(b: np.ndarray, w: float, h: float) -> np.ndarray:
    cx, cy, bw, bh = b[:, 0] * w, b[:, 1] * h, b[:, 2] * w, b[:, 3] * h
    return np.stack([cx - bw / 2, cy - bh / 2, cx + bw / 2, cy + bh / 2], axis=1)


def nms(boxes: np.ndarray, scores: np.ndarray, iou: float) -> np.ndarray:
    """Greedy NMS, returns kept indices in descending score order (ties by index)."""
    order = np.lexsort((np.arange(len(scores)), -scores))
    x0, y0, x1, y1 = boxes.T
    area = np.clip(x1 - x0, 0, None) * np.clip(y1 - y0, 0, None)
    keep = []
    while order.size:
        i = order[0]
        keep.append(i)
        rest = order[1:]
        ix0 = np.maximum(x0[i], x0[rest])
        iy0 = np.maximum(y0[i], y0[rest])
        ix1 = np.minimum(x1[i], x1[rest])
        iy1 = np.minimum(y1[i], y1[rest])
        inter = np.clip(ix1 - ix0, 0, None) * np.clip(iy1 - iy0, 0, None)
        union = area[i] + area[rest] - inter
        ov = np.where(union > 0, inter / np.maximum(union, 1e-12), 0.0)
        order = rest[ov <= iou]
    return np.array(keep, dtype=np.int64)


def owl_decode(probs: np.ndarray, boxes_cxcywh: np.ndarray, w: int, h: int, conf: float = EVAL_CONF,
               nms_iou: float = NMS_IOU, max_det: int = MAX_DET) -> Detections:
    """One class per patch (best prompt), class aware NMS, top max_det. second = runner up score."""
    q = probs.shape[1]
    cls = probs.argmax(1)
    best = probs[np.arange(len(probs)), cls]
    if q > 1:
        second = np.partition(probs, q - 2, axis=1)[:, q - 2]
    else:
        second = np.zeros_like(best)
    keep = best >= conf
    if not keep.any():
        return Detections.empty()
    b = cxcywh_to_xyxy(boxes_cxcywh[keep].astype(np.float64), w, h)
    s, c, s2 = best[keep], cls[keep], second[keep]
    # class aware NMS by offsetting boxes per class
    off = (c.astype(np.float64) * (max(w, h) + 1.0))[:, None]
    k = nms(b + off, s, nms_iou)[:max_det]
    return Detections(b[k], s[k], c[k], s2[k])
