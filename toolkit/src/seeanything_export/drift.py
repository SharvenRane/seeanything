"""INT8 / FP16 drift report: PyTorch reference against every exported target on COCO val2017.

Detector (OWL-ViT B/32, prompts = the 80 COCO class names in OWL-ViT's template)
  * per image answer = every box scoring >= 0.10 after the shared decode (one class per patch,
    class aware NMS 0.5); answers diffed with the exportdiff matcher (Hungarian, IoU 0.5)
  * noise floor = the reference against itself (rerun, and 4 threads instead of 8)
  * box mAP (pycocotools) on the same decoded boxes at confidence 0.001

Mask model (MobileSAM), two views
  * isolated: every target gets the same COCO ground truth boxes (largest 8 per image); mask IoU
    agreement with the reference mask, and mask IoU against the COCO ground truth mask
  * pipeline: each target's own deployed detections feed its own mask model; instances matched to
    the reference pipeline by box (IoU 0.5); agreement = mask IoU of matched instances, and a
    strict number that counts unmatched instances as 0

A target is (image tower, text tower, mask model) precisions. The static INT8 targets keep the text
tower in FP16: it runs once per typed word, and the static INT8 text towers abort in the desktop
LiteRT interpreter (see docs/STATUS.md).

Three steps so the slow static INT8 targets (reference kernels on x86) can run sharded:
  ref     PyTorch reference, noise runs, ground truth objects -> work/drift/ref_N.pkl
  worker  one target on one shard of the images -> work/drift/<target>_<shard>.pkl
  merge   everything -> out/drift/drift.json and drift.md
"""
from __future__ import annotations

import argparse
import contextlib
import io
import json
import pickle
import platform
import time
from pathlib import Path

import numpy as np

from .data import COCO_PROMPT, Coco, load_rgb, mask_from_logits, owl_input, sam_input
from .diff.compare import (diff_runs, flip_vector, hard_flip_vector, margins_for, noise_floor, probe_indices,
                           summarise_target)
from .diff.match import Detections, diff_answers
from .diff.stats import rate_summary
from .owl_post import DEPLOY_THRESHOLD, owl_decode, owl_probs

THRESHOLDS = {"mask_iou_go": 0.90, "mask_iou_borderline": 0.80, "ap_drop_go": 2.0, "ap_drop_borderline": 5.0}
TARGETS = {  # name -> (owl image, owl text, sam encoder, sam decoder) variants
    "fp32": ("fp32", "fp32", "fp32", "fp32"),
    "fp16": ("fp16", "fp16", "fp16", "fp16"),
    "int8dyn": ("int8dyn", "int8dyn", "int8dyn", "int8dyn"),
    # the recipes the app ships for the NPU (see app ModelStore.RECIPES)
    "w8a16": ("w8a16", "fp16", "w8a16", "fp16"),
    "w8a8": ("w8a8", "fp16", "fp16", "fp16"),  # the mix that runs fully on the S24 NPU today
    # documented failure: the MobileSAM decoder under static w8a16
    "w8a16_alldec": ("w8a16", "fp16", "w8a16", "w8a16"),
}


def log(msg: str) -> None:
    print(f"[drift {time.strftime('%H:%M:%S')}] {msg}", flush=True)


def rle(m: np.ndarray):
    from pycocotools import mask as mu

    return mu.encode(np.asfortranarray(m.astype(np.uint8)))


def rle_iou(a, b) -> float:
    from pycocotools import mask as mu

    ua = mu.area(mu.merge([a, b], intersect=False))
    if ua == 0:
        return 1.0
    return float(mu.area(mu.merge([a, b], intersect=True)) / ua)


def text_embeds(runner, ids: np.ndarray) -> np.ndarray:
    e = np.concatenate([runner(ids[i:i + 1])[0] for i in range(len(ids))], 0).astype(np.float64)
    return e / (np.linalg.norm(e, axis=1, keepdims=True) + 1e-6)


def owl_answer(runner, x, te, w, h) -> Detections:
    ce, sh, sc, bx = runner(x)
    return owl_decode(owl_probs(ce[0], sh[0], sc[0], te), bx[0], w, h)


def sam_masks(enc, dec, xs, scale, boxes, h, w, emb=None):
    e = enc(xs)[0] if emb is None else emb
    out = []
    for b in boxes:
        m, _ = dec(e, (np.asarray(b, np.float64) * scale).astype(np.float32)[None])
        out.append(mask_from_logits(m[0], scale, h, w))
    return out, e


def deployed(d: Detections, k: int) -> Detections:
    a = d.above(DEPLOY_THRESHOLD)
    return Detections(a.boxes[:k], a.scores[:k], a.classes[:k])


def gt_objects(coco: Coco, i: int, k: int):
    from pycocotools import mask as mu

    im = coco.images[i]
    anns = [a for a in coco.anns.get(i, []) if not a["iscrowd"] and a["area"] > 0]
    anns.sort(key=lambda a: -a["area"])
    boxes, masks = [], []
    for a in anns[:k]:
        x, y, bw, bh = a["bbox"]
        boxes.append([x, y, x + bw, y + bh])
        seg = a["segmentation"]
        rles = mu.frPyObjects(seg, im["height"], im["width"]) if isinstance(seg, list) else [seg]
        masks.append(mu.decode(mu.merge(rles)).astype(bool))
    return boxes, masks


def mask_iou(a: np.ndarray, b: np.ndarray) -> float:
    u = np.logical_or(a, b).sum()
    return float(np.logical_and(a, b).sum() / u) if u else 1.0


# ------------------------------------------------------------------ step 1: reference

def cmd_ref(a) -> None:
    import torch

    from .export import mobilesam_checkpoint, tokenize, tokenizer
    from .runtimes import TorchRunner
    from .wrappers import OwlImageTower, OwlTextTower, SamBoxDecoder, SamEncoder, load_mobilesam, load_owl

    torch.set_grad_enabled(False)
    torch.set_num_threads(a.threads)
    work = Path(a.work) / "drift"
    work.mkdir(parents=True, exist_ok=True)
    coco = Coco(a.ann, a.images)
    ids = coco.subset(a.n, a.seed)
    det = load_owl()
    prompts = tokenize(tokenizer(), [COCO_PROMPT.format(n) for n in coco.names])
    ref_img = TorchRunner(OwlImageTower(det))
    noise_img = TorchRunner(OwlImageTower(det), threads=4)
    te = text_embeds(TorchRunner(OwlTextTower(det)), prompts)
    sam = load_mobilesam(mobilesam_checkpoint(Path(a.work)))
    enc, dec = TorchRunner(SamEncoder(sam)), TorchRunner(SamBoxDecoder(sam))
    noise_enc = TorchRunner(SamEncoder(sam), threads=4)
    R = {"ids": ids, "prompts": prompts, "te": te, "dets": {"torch": {}, "torch_rerun": {}, "torch_threads4": {}},
         "img": {}, "sec": {}}
    t0 = time.time()
    for n, i in enumerate(ids):
        img = load_rgb(coco.path(i))
        h, w = img.shape[:2]
        xo = owl_input(img)
        xs, s = sam_input(img)
        t = time.perf_counter()
        R["dets"]["torch"][i] = owl_answer(ref_img, xo, te, w, h)
        R["sec"]["owl_torch"] = R["sec"].get("owl_torch", 0.0) + time.perf_counter() - t
        R["dets"]["torch_rerun"][i] = owl_answer(ref_img, xo, te, w, h)
        R["dets"]["torch_threads4"][i] = owl_answer(noise_img, xo, te, w, h)
        boxes, gmasks = gt_objects(coco, i, a.max_objects)
        t = time.perf_counter()
        ref_m, ref_e = sam_masks(enc, dec, xs, s, boxes, h, w)
        R["sec"]["sam_torch"] = R["sec"].get("sam_torch", 0.0) + time.perf_counter() - t
        noise_m = sam_masks(noise_enc, dec, xs, s, boxes, h, w)[0] if n < a.mask_noise_n else []
        dep = deployed(R["dets"]["torch"][i], a.max_objects)
        pm, _ = sam_masks(enc, dec, xs, s, dep.boxes, h, w, emb=ref_e)
        R["img"][i] = {
            "hw": (h, w), "boxes": boxes, "gt": [rle(m) for m in gmasks], "ref": [rle(m) for m in ref_m],
            "noise_iou": [mask_iou(p, q) for p, q in zip(ref_m, noise_m)],
            "ref_gt_iou": [mask_iou(p, g) for p, g in zip(ref_m, gmasks)],
            "pipe_dets": dep, "pipe_ref": [rle(m) for m in pm],
        }
        if (n + 1) % 100 == 0:
            log(f"ref {n + 1} / {len(ids)} ({(time.time() - t0) / 60:.1f} min)")
    (work / f"ref_{len(ids)}.pkl").write_bytes(pickle.dumps(R))
    log(f"wrote ref_{len(ids)}.pkl")


# ------------------------------------------------------------------ step 2: one target, one shard

def cmd_worker(a) -> None:
    from .runtimes import TfliteRunner

    work = Path(a.work) / "drift"
    R = pickle.loads((work / f"ref_{a.n}.pkl").read_bytes())
    coco = Coco(a.ann, a.images)
    iv, tv, ev, dv = TARGETS[a.target]
    models = Path(a.models)
    k, of = (int(x) for x in a.shard.split("/"))
    ids = R["ids"][k::of]
    img_r = TfliteRunner(models / f"owl_image_{iv}.tflite", a.threads)
    te = text_embeds(TfliteRunner(models / f"owl_text_{tv}.tflite", a.threads), R["prompts"])
    enc = TfliteRunner(models / f"sam_encoder_{ev}.tflite", a.threads)
    dec = TfliteRunner(models / f"sam_decoder_{dv}.tflite", a.threads)
    out = {"dets": {}, "iso": {}, "gt": {}, "pipe": {}, "sec": {"owl": 0.0, "sam": 0.0},
           "text_cos": float(np.mean(np.sum(te * R["te"], 1)))}
    t0 = time.time()
    for n, i in enumerate(ids):
        info = R["img"][i]
        h, w = info["hw"]
        img = load_rgb(coco.path(i))
        xo = owl_input(img)
        xs, s = sam_input(img)
        t = time.perf_counter()
        d = owl_answer(img_r, xo, te, w, h)
        out["sec"]["owl"] += time.perf_counter() - t
        out["dets"][i] = d
        t = time.perf_counter()
        vm, e = sam_masks(enc, dec, xs, s, info["boxes"], h, w)
        out["sec"]["sam"] += time.perf_counter() - t
        out["iso"][i] = [rle_iou(r, rle(m)) for r, m in zip(info["ref"], vm)]
        out["gt"][i] = [rle_iou(g, rle(m)) for g, m in zip(info["gt"], vm)]
        vd = deployed(d, a.max_objects)
        pm, _ = sam_masks(enc, dec, xs, s, vd.boxes, h, w, emb=e)
        df = diff_answers(info["pipe_dets"], vd)
        out["pipe"][i] = {"pairs": [rle_iou(info["pipe_ref"][r], rle(pm[c])) for r, c, _ in df.pairs],
                          "unmatched": len(df.vanished) + len(df.appeared)}
        if (n + 1) % 25 == 0:
            log(f"{a.target} shard {a.shard}: {n + 1} / {len(ids)} ({(time.time() - t0) / 60:.1f} min)")
    out["images"] = len(ids)
    (work / f"{a.target}_{k}of{of}.pkl").write_bytes(pickle.dumps(out))
    log(f"{a.target} shard {a.shard} done")


# ------------------------------------------------------------------ step 3: merge and report

def coco_map(runs: dict, ids: list, coco: Coco, ann_file: str) -> dict:
    from pycocotools.coco import COCO
    from pycocotools.cocoeval import COCOeval

    with contextlib.redirect_stdout(io.StringIO()):
        gt = COCO(ann_file)
    out = {}
    for name, run in runs.items():
        res = []
        for i in ids:
            d = run.get(i)
            if d is None:
                continue
            for b, s, c in zip(d.boxes, d.scores, d.classes):
                res.append({"image_id": i, "category_id": coco.cat_ids[int(c)],
                            "bbox": [float(b[0]), float(b[1]), float(b[2] - b[0]), float(b[3] - b[1])],
                            "score": float(s)})
        if not res:
            out[name] = {"map50_95": 0.0, "map50": 0.0}
            continue
        with contextlib.redirect_stdout(io.StringIO()):
            ev = COCOeval(gt, gt.loadRes(res), "bbox")
            ev.params.imgIds = list(ids)
            ev.evaluate()
            ev.accumulate()
            ev.summarize()
        out[name] = {"map50_95": float(ev.stats[0]), "map50": float(ev.stats[1])}
    return out


def verdict_iou(v: float) -> str:
    return "go" if v >= THRESHOLDS["mask_iou_go"] else "borderline" if v >= THRESHOLDS["mask_iou_borderline"] else "no go"


def verdict_ap(drop_points: float) -> str:
    return ("go" if drop_points <= THRESHOLDS["ap_drop_go"] else
            "borderline" if drop_points <= THRESHOLDS["ap_drop_borderline"] else "no go")


def cmd_merge(a) -> None:
    work, out = Path(a.work) / "drift", Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    R = pickle.loads((work / f"ref_{a.n}.pkl").read_bytes())
    ids = R["ids"]
    coco = Coco(a.ann, a.images)
    import re

    def shard_files(t):  # exact "<target>_<k>of<n>.pkl"; w8a16 must not pick up w8a16_alldec
        pat = re.compile(rf"^{re.escape(t)}_(\d+)of(\d+)\.pkl$")
        return sorted(p for p in work.glob("*.pkl") if pat.match(p.name))

    targets = [t for t in a.targets.split(",") if shard_files(t)]
    T = {}
    for t in targets:
        parts = [pickle.loads(p.read_bytes()) for p in shard_files(t)]
        m = {"dets": {}, "iso": {}, "gt": {}, "pipe": {}, "sec": {"owl": 0.0, "sam": 0.0}, "images": 0, "text_cos": parts[0]["text_cos"]}
        for p in parts:
            for k in ("dets", "iso", "gt", "pipe"):
                m[k].update(p[k])
            for k in m["sec"]:
                m["sec"][k] += p["sec"][k]
            m["images"] += p["images"]
        if m["images"] != len(ids):
            log(f"{t}: only {m['images']} of {len(ids)} images present, skipped")
            continue
        T[t] = m
    thr = DEPLOY_THRESHOLD
    ref = R["dets"]["torch"]
    self_names = ["torch_rerun", "torch_threads4"]
    self_diffs = {k: diff_runs(ref, R["dets"][k], ids, thr) for k in self_names}
    noise = noise_floor({k: flip_vector(v, ids) for k, v in self_diffs.items()})
    hard_noise = {k: rate_summary(hard_flip_vector(v, ids, thr), 0.95) for k, v in self_diffs.items()}
    hard_floor = max(v["rate"] for v in hard_noise.values())
    margins = margins_for(ref, ids, thr)
    probe = probe_indices(margins, min(200, len(ids)))
    summary = {t: summarise_target(t, diff_runs(ref, T[t]["dets"], ids, thr), ids, noise, margins, probe,
                                   threshold=thr, hard_floor=hard_floor) for t in T}
    maps = coco_map({"torch": ref, **{k: R["dets"][k] for k in self_names}, **{t: T[t]["dets"] for t in T}}, ids, coco, a.ann)

    def flat(rows):
        return np.array([v for r in rows for v in r], dtype=np.float64)

    noise_iso = flat(R["img"][i]["noise_iou"] for i in ids)
    masks = {"torch": {"objects": int(noise_iso.size), "mean_iou_vs_gt": float(flat(R["img"][i]["ref_gt_iou"] for i in ids).mean())},
             "torch_threads4": {"objects": int(noise_iso.size), "mean_iou_vs_ref": float(noise_iso.mean()),
                                "p05_iou_vs_ref": float(np.percentile(noise_iso, 5)), "share_below_0.9": float((noise_iso < 0.9).mean())}}
    pipeline, verdicts = {}, {}
    ref_map = maps["torch"]["map50_95"]
    for t, m in T.items():
        f = flat(m["iso"][i] for i in ids)
        g = flat(m["gt"][i] for i in ids)
        masks[t] = {"objects": int(f.size), "mean_iou_vs_ref": float(f.mean()), "p05_iou_vs_ref": float(np.percentile(f, 5)),
                    "share_below_0.9": float((f < 0.9).mean()), "mean_iou_vs_gt": float(g.mean())}
        pairs = flat(m["pipe"][i]["pairs"] for i in ids)
        unmatched = int(sum(m["pipe"][i]["unmatched"] for i in ids))
        pipeline[t] = {"matched": int(pairs.size), "unmatched": unmatched,
                       "mean_iou_matched": float(pairs.mean()) if pairs.size else float("nan"),
                       "mean_iou_strict": float(pairs.sum() / max(1, pairs.size + unmatched))}
        drop = 100 * (ref_map - maps[t]["map50_95"])
        verdicts[t] = {"ap_drop_points": drop, "ap": verdict_ap(drop),
                       "mask_iou_isolated": masks[t]["mean_iou_vs_ref"], "mask_iso": verdict_iou(masks[t]["mean_iou_vs_ref"]),
                       "mask_iou_pipeline_strict": pipeline[t]["mean_iou_strict"], "mask_pipe": verdict_iou(pipeline[t]["mean_iou_strict"])}
    result = {
        "n_images": len(ids), "deploy_threshold": thr, "targets": {t: TARGETS[t] for t in T},
        "platform": {"python": platform.python_version(), "machine": platform.machine()},
        "text_embed_cosine": {t: T[t]["text_cos"] for t in T},
        "noise": {k: v for k, v in noise.items() if k != "union_flags"},
        "hard_noise": {"runs": hard_noise, "floor": hard_floor}, "detector": summary, "map": maps,
        "masks_isolated": masks, "masks_pipeline": pipeline, "verdicts": verdicts, "thresholds": THRESHOLDS,
        "seconds_per_image_1_thread": {t: {k: v / len(ids) for k, v in T[t]["sec"].items()} for t in T},
        "seconds_per_image_reference_8_threads": {k: v / len(ids) for k, v in R["sec"].items()},
    }
    (out / "drift.json").write_text(json.dumps(result, indent=1, default=float))
    (out / "drift.md").write_text(markdown(result, list(T)))
    print((out / "drift.md").read_text())


def pct(x: float) -> str:
    return f"{100 * x:.2f}%"


def markdown(r: dict, targets: list) -> str:
    L = [f"# Drift report ({r['n_images']} COCO val2017 images)", "",
         "Targets are (image tower, text tower, mask encoder, mask decoder) precisions: "
         + "; ".join(f"{t} = {'/'.join(v)}" for t, v in r["targets"].items()) + ".", "",
         f"Deployed answer = boxes scoring {r['deploy_threshold']} or more. Noise floor (reference against itself): "
         + ", ".join(f"{k} {pct(v['rate'])}" for k, v in r["noise"]["runs"].items())
         + f"; hard flip floor {pct(r['hard_noise']['floor'])}.", "",
         "## Detector (OWL-ViT B/32, 80 COCO prompts)", "",
         "| target | box mAP50 95 | change (points) | images changed (95% CI) | hard flips (95% CI) | above noise | text cos |",
         "|---|---|---|---|---|---|---|"]
    ref = r["map"]["torch"]["map50_95"]
    L.append(f"| PyTorch FP32 reference | {100 * ref:.2f} | 0 | | | | 1 |")
    for t in targets:
        s = r["detector"][t]
        f, hf = s["flip"], s["hard_flip"]
        m = r["map"][t]["map50_95"]
        L.append(f"| {t} | {100 * m:.2f} | {100 * (m - ref):+.2f} | {f['k']} = {pct(f['rate'])} ({pct(f['ci_exact'][0])} to "
                 f"{pct(f['ci_exact'][1])}) | {hf['k']} = {pct(hf['rate'])} ({pct(hf['ci_exact'][0])} to {pct(hf['ci_exact'][1])}) "
                 f"| {s['above_noise']} | {r['text_embed_cosine'][t]:.5f} |")
    L += ["", "## Mask model (MobileSAM)", "", "Isolated: the same ground truth boxes go to every target.", "",
          "| target | objects | mean mask IoU vs reference | 5th percentile | share under 0.9 | mean IoU vs COCO mask |",
          "|---|---|---|---|---|---|"]
    mi = r["masks_isolated"]
    L.append(f"| PyTorch FP32 reference | {mi['torch']['objects']} | 1 | | | {mi['torch']['mean_iou_vs_gt']:.4f} |")
    n4 = mi["torch_threads4"]
    L.append(f"| reference, 4 threads (noise) | {n4['objects']} | {n4['mean_iou_vs_ref']:.4f} | {n4['p05_iou_vs_ref']:.4f} | {pct(n4['share_below_0.9'])} | |")
    for t in targets:
        m = mi[t]
        L.append(f"| {t} | {m['objects']} | {m['mean_iou_vs_ref']:.4f} | {m['p05_iou_vs_ref']:.4f} | {pct(m['share_below_0.9'])} "
                 f"| {m['mean_iou_vs_gt']:.4f} |")
    L += ["", "Pipeline: each target's own detections feed its own mask model.", "",
          "| target | matched instances | unmatched | mean mask IoU, matched | strict (unmatched = 0) |", "|---|---|---|---|---|"]
    for t in targets:
        p = r["masks_pipeline"][t]
        L.append(f"| {t} | {p['matched']} | {p['unmatched']} | {p['mean_iou_matched']:.4f} | {p['mean_iou_strict']:.4f} |")
    L += ["", "## Against the deep check thresholds (go: mask IoU 0.90 or more, AP drop 2 points or less)", "",
          "| target | AP drop (points) | verdict | isolated mask IoU | verdict | pipeline mask IoU, strict | verdict |", "|---|---|---|---|---|---|---|"]
    for t in targets:
        d = r["verdicts"][t]
        L.append(f"| {t} | {d['ap_drop_points']:.2f} | {d['ap']} | {d['mask_iou_isolated']:.4f} | {d['mask_iso']} | "
                 f"{d['mask_iou_pipeline_strict']:.4f} | {d['mask_pipe']} |")
    L += ["", "Seconds per image on the server CPU (orientation only, not phone numbers):", ""]
    L += [f"* reference PyTorch, 8 threads: " + ", ".join(f"{k} {v:.3f}" for k, v in r["seconds_per_image_reference_8_threads"].items())]
    L += [f"* {t}, LiteRT 1 thread: " + ", ".join(f"{k} {v:.3f}" for k, v in r["seconds_per_image_1_thread"][t].items()) for t in targets]
    return "\n".join(L) + "\n"


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(prog="seeanything_export.drift")
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("ref", "worker", "merge"):
        p = sub.add_parser(name)
        p.add_argument("--models", default="/work/models")
        p.add_argument("--ann", default="/data/annotations/instances_val2017.json")
        p.add_argument("--images", default="/data/val2017")
        p.add_argument("--n", type=int, default=1000)
        p.add_argument("--seed", type=int, default=0)
        p.add_argument("--max-objects", type=int, default=8)
        p.add_argument("--threads", type=int, default=8 if name == "ref" else 1)
        p.add_argument("--work", default="/work")
        p.add_argument("--out", default="/out/drift")
        p.add_argument("--target", default="fp32")
        p.add_argument("--shard", default="0/1")
        p.add_argument("--targets", default=",".join(TARGETS))
        p.add_argument("--mask-noise-n", type=int, default=250, help="images that get the 4 thread mask noise run")
    a = ap.parse_args(argv)
    {"ref": cmd_ref, "worker": cmd_worker, "merge": cmd_merge}[a.cmd](a)


if __name__ == "__main__":
    main()
