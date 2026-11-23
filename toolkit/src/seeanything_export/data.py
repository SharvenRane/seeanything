"""Shared preprocessing (identical for the reference and every export) and COCO helpers."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from .wrappers import OWL_SIZE, SAM_MEAN, SAM_SIZE

COCO_PROMPT = "a photo of a {}"  # OWL-ViT's own query template


def load_rgb(path) -> np.ndarray:
    import cv2

    img = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if img is None:
        raise FileNotFoundError(path)
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


def owl_input(img: np.ndarray) -> np.ndarray:
    """Squash resize to 768 x 768 (what the OWL-ViT processor does), NHWC float in 0..1."""
    import cv2

    x = cv2.resize(img, (OWL_SIZE, OWL_SIZE), interpolation=cv2.INTER_LINEAR)
    return (x.astype(np.float32) / 255.0)[None]


def sam_input(img: np.ndarray) -> tuple[np.ndarray, float]:
    """Resize longest side to 1024, pad bottom and right with the SAM mean. Returns (NHWC 0..1, scale)."""
    import cv2

    h, w = img.shape[:2]
    s = SAM_SIZE / max(h, w)
    nh, nw = int(h * s + 0.5), int(w * s + 0.5)
    x = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_LINEAR).astype(np.float32)
    out = np.empty((SAM_SIZE, SAM_SIZE, 3), np.float32)
    out[:] = np.array(SAM_MEAN, np.float32)
    out[:nh, :nw] = x
    return (out / 255.0)[None], s


def mask_from_logits(low: np.ndarray, scale: float, h: int, w: int) -> np.ndarray:
    """[256, 256] logits of the 1024 frame -> boolean mask at the original image size."""
    import cv2

    up = cv2.resize(low.astype(np.float32), (SAM_SIZE, SAM_SIZE), interpolation=cv2.INTER_LINEAR)
    nh, nw = int(h * scale + 0.5), int(w * scale + 0.5)
    up = up[:nh, :nw]
    up = cv2.resize(up, (w, h), interpolation=cv2.INTER_LINEAR)
    return up > 0.0


class Coco:
    def __init__(self, ann_file: str, img_dir: str):
        with open(ann_file) as fh:
            d = json.load(fh)
        self.img_dir = Path(img_dir)
        self.images = {im["id"]: im for im in d["images"]}
        self.cats = sorted(d["categories"], key=lambda c: c["id"])
        self.names = [c["name"] for c in self.cats]
        self.cat_ids = [c["id"] for c in self.cats]
        self.anns: dict[int, list] = {}
        for a in d["annotations"]:
            self.anns.setdefault(a["image_id"], []).append(a)

    def subset(self, n: int, seed: int = 0) -> list[int]:
        """First n image ids (sorted) that have at least one non crowd annotation; deterministic."""
        ids = sorted(i for i in self.images if any(not a["iscrowd"] for a in self.anns.get(i, [])))
        if n <= 0 or n >= len(ids):
            return ids
        rng = np.random.default_rng(seed)
        return sorted(rng.choice(ids, size=n, replace=False).tolist())

    def path(self, i: int) -> Path:
        return self.img_dir / self.images[i]["file_name"]


# everyday nouns for text tower calibration; deliberately not the COCO class list
CALIB_WORDS = """
key keys wallet phone glasses sunglasses earbud headphones charger cable remote mug cup plate bowl
spoon fork knife pan pot kettle toaster lamp chair table sofa pillow blanket towel soap toothbrush
comb shoe sock hat jacket coat shirt bag backpack suitcase umbrella bottle can jar box book pen
pencil notebook paper scissors tape stapler laptop keyboard mouse monitor screen camera watch ring
necklace bracelet coin card ticket door window curtain mirror clock picture plant flower tree leaf
grass rock stone sand water ice fire candle light switch outlet plug fan heater radiator
drawer cabinet fridge oven stove sink faucet toilet bathtub shower bed desk stool bench step stairs
ladder bucket broom mop sponge glove mask helmet bicycle wheel tire car truck bus train boat plane
dog cat bird fish horse cow sheep chicken duck rabbit mouse insect spider bee butterfly apple
banana orange lemon tomato potato carrot onion garlic bread cheese egg milk coffee tea cake cookie
pizza sandwich rice noodle salad soup meat sausage red cup blue bottle black bag white shoe
green apple yellow banana open door closed box wooden chair metal spoon glass jar paper bag
plastic bottle cardboard box person child baby hand face foot
""".split()
