"""INT8 / FP16 drift report: PyTorch reference against every exported variant on COCO val2017.

Detector (OWL-ViT B/32, prompts = the 80 COCO class names in OWL-ViT's template)
  * per image answer = every box scoring >= 0.10 after the shared decode (one class per patch,
    class aware NMS 0.5); answers diffed with the exportdiff matcher (Hungarian, IoU 0.5)
  * noise floor = the reference against itself (rerun, and 4 threads instead of 8)
  * box mAP (pycocotools) on the same decoded boxes at confidence 0.001
  * each variant uses its own text tower of the same precision, plus one row that pairs the
    w8a16 image tower with the FP32 text tower to separate the two towers

Mask model (MobileSAM), two views
  * isolated: prompt every variant with the same COCO ground truth boxes (largest 8 per image);
    mask IoU agreement with the reference mask, and mask IoU against the COCO ground truth mask
  * pipeline: each variant's own deployed detections feed its own mask model; instances matched to
    the reference pipeline by box (IoU 0.5); agreement = mask IoU of matched instances, with
    unmatched instances counted as 0 in the strict number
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
import torch

from .data import COCO_PROMPT, Coco, load_rgb, mask_from_logits, owl_input, sam_input
from .diff.compare import (diff_runs, flip_vector, hard_flip_vector, margins_for, noise_floor, probe_indices,
                           summarise_target)
from .diff.match import Detections, diff_answers
from .diff.stats import rate_summary
from .export import mobilesam_checkpoint, tokenize, tokenizer
from .owl_post import DEPLOY_THRESHOLD, owl_decode, owl_probs
from .runtimes import TfliteRunner, TorchRunner
from .wrappers import OwlImageTower, OwlTextTower, SamBoxDecoder, SamEncoder, load_mobilesam, load_owl

THRESHOLDS = {"mask_iou_go": 0.90, "mask_iou_borderline": 0.80, "ap_drop_go": 2.0, "ap_drop_borderline": 5.0}


def log(msg: str) -> None:
    print(f"[drift {time.strftime('%H:%M:%S')}] {msg}", flush=True)


def mask_iou(a: np.ndarray, b: np.ndarray) -> float:
    u = np.logical_or(a, b).sum()
    return float(np.logical_and(a, b).sum() / u) if u else 1.0


def text_embeds(runner, ids: np.ndarray) -> np.ndarray:
    return np.concatenate([runner(ids[i:i + 1])[0] for i in range(len(ids))], 0)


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


def verdict_iou(v: float) -> str:
    return "go" if v >= THRESHOLDS["mask_iou_go"] else "borderline" if v >= THRESHOLDS["mask_iou_borderline"] else "no go"


def verdict_ap(drop_points: float) -> str:
    return "go" if drop_points <= THRESHOLDS["ap_drop_go"] else "borderline" if drop_points <= THRESHOLDS["ap_drop_borderline"] else "no go"


def run(a) -> dict:
    torch.set_grad_enabled(False)
    torch.set_num_threads(a.threads)
    models, out, work = Path(a.models), Path(a.out), Path(a.work)
    out.mkdir(parents=True, exist_ok=True)
    coco = Coco(a.ann, a.images)
    ids = coco.subset(a.n, a.seed)
    log(f"{len(ids)} images, variants {a.variants}")
    variants = a.variants.split(",")

    det = load_owl()
    tok = tokenizer()
    prompt_ids = tokenize(tok, [COCO_PROMPT.format(n) for n in coco.names])
    ref_img, ref_txt = TorchRunner(OwlImageTower(det), name="torch"), TorchRunner(OwlTextTower(det))
    noise_img = TorchRunner(OwlImageTower(det), threads=4, name="torch_threads4")
    sam = load_mobilesam(mobilesam_checkpoint(work))
    ref_enc, ref_dec = TorchRunner(SamEncoder(sam)), TorchRunner(SamBoxDecoder(sam))
    noise_enc = TorchRunner(SamEncoder(sam), threads=4)

    te = {"torch": text_embeds(ref_txt, prompt_ids)}
    owl_r, enc_r, dec_r = {}, {}, {}
    for v in variants:
        owl_r[v] = TfliteRunner(models / f"owl_image_{v}.tflite", a.threads)
        te[v] = text_embeds(TfliteRunner(models / f"owl_text_{v}.tflite", a.threads), prompt_ids)
        enc_r[v] = TfliteRunner(models / f"sam_encoder_{v}.tflite", a.threads)
        dec_r[v] = TfliteRunner(models / f"sam_decoder_{v}.tflite", a.threads)
    te_cos = {v: float(np.mean(np.sum(te[v] * te["torch"], 1))) for v in variants}
    log("text embedding cosine vs reference: " + ", ".join(f"{k} {c:.5f}" for k, c in te_cos.items()))

    det_targets = {v: (owl_r[v], v) for v in variants}  # name -> (image runner, text key)
    if "w8a16" in variants:
        det_targets["w8a16_img+fp32_text"] = (owl_r["w8a16"], "torch")

    ck = work / f"drift_ckpt_{len(ids)}.pkl"
    state = {"done": 0, "dets": {}, "iso": {}, "gt": {}, "pipe": {}, "sec": {}}
    if ck.exists() and not a.fresh:
        state = pickle.loads(ck.read_bytes())
        log(f"resuming at image {state['done']}")
    dets, iso, gtiou, pipe, sec = state["dets"], state["iso"], state["gt"], state["pipe"], state["sec"]
    for k in ["torch", "torch_rerun", "torch_threads4", *det_targets]:
        dets.setdefault(k, {})
    t_start = time.time()
    for n in range(state["done"], len(ids)):
        i = ids[n]
        img = load_rgb(coco.path(i))
        h, w = img.shape[:2]
        xo = owl_input(img)
        xs, s = sam_input(img)

        def timed(key, fn):
            t0 = time.perf_counter()
            r = fn()
            sec[key] = sec.get(key, 0.0) + time.perf_counter() - t0
            return r

        dets["torch"][i] = timed("owl_torch", lambda: owl_answer(ref_img, xo, te["torch"], w, h))
        dets["torch_rerun"][i] = owl_answer(ref_img, xo, te["torch"], w, h)
        dets["torch_threads4"][i] = owl_answer(noise_img, xo, te["torch"], w, h)
        for name, (r, tk) in det_targets.items():
            if name in variants:
                dets[name][i] = timed(f"owl_{name}", lambda: owl_answer(r, xo, te[tk], w, h))
            else:
                dets[name][i] = owl_answer(r, xo, te[tk], w, h)

        # isolated mask drift on ground truth boxes
        boxes, gmasks = gt_objects(coco, i, a.max_objects)
        ref_m, ref_e = timed("sam_torch", lambda: sam_masks(ref_enc, ref_dec, xs, s, boxes, h, w))
        noise_m, _ = sam_masks(noise_enc, ref_dec, xs, s, boxes, h, w)
        iso.setdefault("torch_threads4", []).append([mask_iou(p, q) for p, q in zip(ref_m, noise_m)])
        gtiou.setdefault("torch", []).append([mask_iou(p, g) for p, g in zip(ref_m, gmasks)])
        var_e = {}
        for v in variants:
            vm, var_e[v] = timed(f"sam_{v}", lambda: sam_masks(enc_r[v], dec_r[v], xs, s, boxes, h, w))
            iso.setdefault(v, []).append([mask_iou(p, q) for p, q in zip(ref_m, vm)])
            gtiou.setdefault(v, []).append([mask_iou(p, g) for p, g in zip(vm, gmasks)])

        # pipeline drift: own detections -> own masks
        ref_dep = dets["torch"][i].above(DEPLOY_THRESHOLD)
        ref_dep = Detections(ref_dep.boxes[:a.max_objects], ref_dep.scores[:a.max_objects], ref_dep.classes[:a.max_objects])
        ref_pm, _ = sam_masks(ref_enc, ref_dec, xs, s, ref_dep.boxes, h, w, emb=ref_e)
        for v in variants:
            vd = dets[v][i].above(DEPLOY_THRESHOLD)
            vd = Detections(vd.boxes[:a.max_objects], vd.scores[:a.max_objects], vd.classes[:a.max_objects])
            vpm, _ = sam_masks(enc_r[v], dec_r[v], xs, s, vd.boxes, h, w, emb=var_e[v])
            d = diff_answers(ref_dep, vd)
            pair_iou = [mask_iou(ref_pm[r], vpm[c]) for r, c, _ in d.pairs]
            pipe.setdefault(v, []).append({"pairs": pair_iou, "unmatched": len(d.vanished) + len(d.appeared)})

        state["done"] = n + 1
        if (n + 1) % 50 == 0 or n + 1 == len(ids):
            ck.write_bytes(pickle.dumps(state))
            el = time.time() - t_start
            log(f"{n + 1} / {len(ids)} images ({el / 60:.1f} min this session)")

    return summarise(a, coco, ids, dets, iso, gtiou, pipe, sec, te_cos, variants, det_targets, out)


def summarise(a, coco, ids, dets, iso, gtiou, pipe, sec, te_cos, variants, det_targets, out) -> dict:
    thr = DEPLOY_THRESHOLD
    ref = dets["torch"]
    self_names = ["torch_rerun", "torch_threads4"]
    self_diffs = {k: diff_runs(ref, dets[k], ids, thr) for k in self_names}
    noise = noise_floor({k: flip_vector(v, ids) for k, v in self_diffs.items()})
    hard_noise = {k: rate_summary(hard_flip_vector(v, ids, thr), 0.95) for k, v in self_diffs.items()}
    hard_floor = max(v["rate"] for v in hard_noise.values())
    margins = margins_for(ref, ids, thr)
    probe = probe_indices(margins, min(200, len(ids)))
    summary = {}
    for t in det_targets:
        dd = diff_runs(ref, dets[t], ids, thr)
        summary[t] = summarise_target(t, dd, ids, noise, margins, probe, threshold=thr, hard_floor=hard_floor)
    maps = coco_map({k: dets[k] for k in ["torch", *self_names, *det_targets]}, ids, coco, a.ann)

    def flat(x):
        return np.array([v for row in x for v in row], dtype=np.float64)

    masks = {}
    for v in ["torch_threads4", *variants]:
        f = flat(iso[v])
        masks[v] = {"objects": int(f.size), "mean_iou_vs_ref": float(f.mean()) if f.size else float("nan"),
                    "p05_iou_vs_ref": float(np.percentile(f, 5)) if f.size else float("nan"),
                    "share_below_0.9": float((f < 0.9).mean()) if f.size else float("nan")}
        if v in gtiou:
            g = flat(gtiou[v])
            masks[v]["mean_iou_vs_gt"] = float(g.mean())
    g = flat(gtiou["torch"])
    masks["torch"] = {"objects": int(g.size), "mean_iou_vs_gt": float(g.mean())}
    pipeline = {}
    for v in variants:
        pairs = flat([p["pairs"] for p in pipe[v]])
        unmatched = int(sum(p["unmatched"] for p in pipe[v]))
        pipeline[v] = {"matched": int(pairs.size), "unmatched": unmatched,
                       "mean_iou_matched": float(pairs.mean()) if pairs.size else float("nan"),
                       "mean_iou_strict": float(pairs.sum() / max(1, pairs.size + unmatched))}
    ref_map = maps["torch"]["map50_95"]
    verdicts = {}
    for v in variants:
        drop = 100 * (ref_map - maps[v]["map50_95"])
        verdicts[v] = {"ap_drop_points": drop, "ap": verdict_ap(drop),
                       "mask_iou_isolated": masks[v]["mean_iou_vs_ref"], "mask_iso": verdict_iou(masks[v]["mean_iou_vs_ref"]),
                       "mask_iou_pipeline_strict": pipeline[v]["mean_iou_strict"],
                       "mask_pipe": verdict_iou(pipeline[v]["mean_iou_strict"])}
    result = {
        "config": {k: v for k, v in vars(a).items()}, "n_images": len(ids), "deploy_threshold": thr,
        "platform": {"python": platform.python_version(), "machine": platform.machine(),
                     "torch": torch.__version__},
        "text_embed_cosine": te_cos, "noise": {k: v for k, v in noise.items() if k != "union_flags"},
        "hard_noise": {"runs": hard_noise, "floor": hard_floor}, "detector": summary, "map": maps,
        "masks_isolated": masks, "masks_pipeline": pipeline, "verdicts": verdicts, "thresholds": THRESHOLDS,
        "seconds_per_image": {k: v / len(ids) for k, v in sec.items()},
    }
    (out / "drift.json").write_text(json.dumps(result, indent=1, default=float))
    (out / "drift.md").write_text(markdown(result, variants, det_targets))
    log(f"wrote {out / 'drift.json'}")
    return result


def pct(x: float) -> str:
    return f"{100 * x:.2f}%"


def markdown(r: dict, variants, det_targets) -> str:
    L = [f"# Drift report ({r['n_images']} COCO val2017 images)", ""]
    L.append(f"Deployed answer = boxes scoring {r['deploy_threshold']} or more. Noise floor (reference against itself): "
             + ", ".join(f"{k} {pct(v['rate'])}" for k, v in r["noise"]["runs"].items())
             + f"; hard flip floor {pct(r['hard_noise']['floor'])}.")
    L += ["", "## Detector (OWL-ViT B/32, 80 COCO prompts)", "",
          "| target | box mAP50 95 | change (points) | images changed (95% CI) | hard flips (95% CI) | above noise | text cos |",
          "|---|---|---|---|---|---|---|"]
    ref = r["map"]["torch"]["map50_95"]
    L.append(f"| PyTorch FP32 reference | {100 * ref:.2f} | 0 | | | | 1 |")
    for t in det_targets:
        s = r["detector"][t]
        f, hf = s["flip"], s["hard_flip"]
        m = r["map"][t]["map50_95"]
        cos = r["text_embed_cosine"].get(t, r["text_embed_cosine"].get("w8a16")) if t in variants else 1.0
        L.append(f"| {t} | {100 * m:.2f} | {100 * (m - ref):+.2f} | {f['k']} = {pct(f['rate'])} ({pct(f['ci_exact'][0])} to "
                 f"{pct(f['ci_exact'][1])}) | {hf['k']} = {pct(hf['rate'])} ({pct(hf['ci_exact'][0])} to {pct(hf['ci_exact'][1])}) "
                 f"| {s['above_noise']} | {cos:.5f} |")
    L += ["", "## Mask model (MobileSAM)", "", "Isolated: same ground truth boxes to every variant.", "",
          "| target | objects | mean mask IoU vs reference | 5th percentile | share under 0.9 | mean IoU vs COCO mask |",
          "|---|---|---|---|---|---|"]
    gt_ref = r["masks_isolated"]["torch"]["mean_iou_vs_gt"]
    L.append(f"| PyTorch FP32 reference | {r['masks_isolated']['torch']['objects']} | 1 | | | {gt_ref:.4f} |")
    for v in ["torch_threads4", *variants]:
        m = r["masks_isolated"][v]
        L.append(f"| {v} | {m['objects']} | {m['mean_iou_vs_ref']:.4f} | {m['p05_iou_vs_ref']:.4f} | {pct(m['share_below_0.9'])} "
                 f"| {m.get('mean_iou_vs_gt', float('nan')):.4f} |")
    L += ["", "Pipeline: each variant's own detections feed its own mask model.", "",
          "| target | matched instances | unmatched | mean mask IoU, matched | strict (unmatched = 0) |", "|---|---|---|---|---|"]
    for v in variants:
        p = r["masks_pipeline"][v]
        L.append(f"| {v} | {p['matched']} | {p['unmatched']} | {p['mean_iou_matched']:.4f} | {p['mean_iou_strict']:.4f} |")
    L += ["", "## Against the deep check thresholds (go: mask IoU 0.90 or more, AP drop 2 points or less)", "",
          "| variant | AP drop | verdict | isolated mask IoU | verdict | pipeline mask IoU (strict) | verdict |", "|---|---|---|---|---|---|---|"]
    for v in variants:
        d = r["verdicts"][v]
        L.append(f"| {v} | {d['ap_drop_points']:.2f} | {d['ap']} | {d['mask_iou_isolated']:.4f} | {d['mask_iso']} | "
                 f"{d['mask_iou_pipeline_strict']:.4f} | {d['mask_pipe']} |")
    L += ["", "Seconds per image on the server CPU (8 threads), for orientation only:", ""]
    L += [f"* {k}: {v:.3f}" for k, v in sorted(r["seconds_per_image"].items())]
    return "\n".join(L) + "\n"


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(prog="seeanything_export.drift")
    ap.add_argument("--models", default="/work/models")
    ap.add_argument("--ann", default="/data/annotations/instances_val2017.json")
    ap.add_argument("--images", default="/data/val2017")
    ap.add_argument("--n", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--variants", default="fp32,fp16,int8dyn,w8a16,w8a8")
    ap.add_argument("--max-objects", type=int, default=8)
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--work", default="/work")
    ap.add_argument("--out", default="/out/drift")
    ap.add_argument("--fresh", action="store_true")
    run(ap.parse_args(argv))


if __name__ == "__main__":
    main()
