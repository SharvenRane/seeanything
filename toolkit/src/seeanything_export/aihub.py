"""Profile and run the exported .tflite files on a real Snapdragon 8 Gen 3 phone in Qualcomm AI Hub.

The .tflite files are uploaded as they are (no recompilation), so the numbers describe the exact
artifacts the app loads. AI Hub runs .tflite with TensorFlow Lite plus a delegate picked by
--compute_unit: npu = Qualcomm QNN delegate (HTP), gpu = GPUv2 delegate, cpu = XNNPACK.
The app itself uses the LiteRT CompiledModel API, whose NPU path also lowers to QNN HTP; the two
are close but not identical, so phase 2 still measures inside the app.

Commands
  devices                         list matching devices
  profile                         one profile job per (graph, variant, compute unit)
  drift --n-owl 30 --n-sam 12     on device inference on COCO images, compared with the PyTorch
                                  reference through the exportdiff matcher and mask IoU
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

DEVICE = "Samsung Galaxy S24"
PLAN = {  # compute unit -> variants worth profiling on it
    "npu": ["fp16", "w8a16", "w8a8"],
    "gpu": ["fp16"],
    "cpu": ["fp32", "int8dyn"],
}
GRAPHS = ["owl_image", "owl_text", "sam_encoder", "sam_decoder"]


def log(msg: str) -> None:
    print(f"[aihub {time.strftime('%H:%M:%S')}] {msg}", flush=True)


def hub():
    import qai_hub

    return qai_hub


def device():
    h = hub()
    return h.Device(DEVICE)


def tflite_io(path: Path):
    """Input tensor names in signature order, output tensor names in our output order."""
    from .runtimes import TfliteRunner

    r = TfliteRunner(path, 1)
    ind = r.run.get_input_details()
    outd = r.run.get_output_details()
    return [ind[k]["name"] for k in r.inputs], [outd[k]["name"] for k in r.outputs], r


def summarize_profile(prof: dict) -> dict:
    ex = prof.get("execution_summary", {})
    layers = prof.get("execution_detail", []) or []
    units: dict[str, int] = {}
    for l in layers:
        u = str(l.get("compute_unit", "?"))
        units[u] = units.get(u, 0) + 1
    return {
        "inference_ms": ex.get("estimated_inference_time", float("nan")) / 1000.0,
        "peak_memory_mb": [m / 1e6 for m in ex.get("estimated_inference_peak_memory_range", []) or []]
        or ex.get("estimated_inference_peak_memory", float("nan")) / 1e6,
        "first_load_ms": ex.get("first_load_time", float("nan")) / 1000.0 if ex.get("first_load_time") else None,
        "warm_load_ms": ex.get("warm_load_time", float("nan")) / 1000.0 if ex.get("warm_load_time") else None,
        "all_times_ms": [t / 1000.0 for t in (ex.get("all_inference_times") or [])][:200],
        "layers_by_unit": units,
    }


def cmd_devices(a) -> None:
    for d in hub().get_devices():
        if "S24" in d.name or "8 Gen 3" in " ".join(d.attributes):
            print(d.name, d.os, [x for x in d.attributes if "chipset" in x or "framework" in x])


def cmd_profile(a) -> None:
    h = hub()
    models, out = Path(a.models), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    state_f = out / "profile_jobs.json"
    jobs = json.loads(state_f.read_text()) if state_f.exists() else {}
    dev = device()
    uploaded: dict[str, object] = {}
    graphs = a.graphs.split(",")
    # --files names exact file stems (graph_variant) to profile on the NPU only, for the speed variants
    plan = {"npu": sorted({s.rsplit("_", 1)[1] for s in a.files.split(",")})} if a.files else PLAN
    wanted = set(a.files.split(",")) if a.files else None
    if wanted:
        graphs = sorted({s.rsplit("_", 1)[0] for s in wanted})
    for unit, variants in plan.items():
        for v in variants:
            for g in graphs:
                if wanted and f"{g}_{v}" not in wanted:
                    continue
                key = f"{g}|{v}|{unit}"
                if key in jobs:
                    continue
                p = models / f"{g}_{v}.tflite"
                if not p.exists():
                    log(f"skip {key}: no {p.name}")
                    continue
                if p.name not in uploaded:
                    log(f"upload {p.name}")
                    uploaded[p.name] = h.upload_model(str(p))
                job = h.submit_inference_job(uploaded[p.name], dev, inputs=None, profile=True,
                                             name=f"seeanything {g} {v} {unit}", options=f"--compute_unit {unit}")
                jobs[key] = job.job_id
                log(f"submitted {key} -> {job.job_id}")
                state_f.write_text(json.dumps(jobs, indent=1))
    results = {}
    for key, jid in jobs.items():
        job = h.get_job(jid)
        st = job.wait()
        if not st.success:
            results[key] = {"job": jid, "error": st.message}
            log(f"{key} FAILED: {st.message}")
            continue
        results[key] = {"job": jid, **summarize_profile(job.download_profile())}
        log(f"{key}: {results[key]['inference_ms']:.2f} ms, layers {results[key]['layers_by_unit']}")
    (out / "profile.json").write_text(json.dumps(results, indent=1))
    write_profile_md(results, out / "profile.md")


def write_profile_md(results: dict, path: Path) -> None:
    rows = ["| graph | variant | compute unit | latency ms (AI Hub estimate) | peak memory MB | layers per unit | job |",
            "|---|---|---|---|---|---|---|"]
    for key in sorted(results):
        g, v, u = key.split("|")
        r = results[key]
        if "error" in r:
            rows.append(f"| {g} | {v} | {u} | failed: {r['error'][:80]} | | | {r['job']} |")
            continue
        pm = r["peak_memory_mb"]
        pm_s = f"{pm[0]:.0f} to {pm[1]:.0f}" if isinstance(pm, list) and len(pm) == 2 else str(pm)
        rows.append(f"| {g} | {v} | {u} | {r['inference_ms']:.2f} | {pm_s} | "
                    + ", ".join(f"{k} {n}" for k, n in sorted(r["layers_by_unit"].items())) + f" | {r['job']} |")
    path.write_text("\n".join(rows) + "\n")


# ------------------------------------------------------------------ on device drift

def _run_on_device(h, path: Path, unit: str, inputs: list[tuple], name: str, cache: Path):
    """Inference job over a list of input tuples; returns outputs per sample in our output order."""
    cache.mkdir(parents=True, exist_ok=True)
    f = cache / f"{name}.npz"
    if f.exists():
        z = np.load(f)
        k = len([n for n in z.files if n.startswith("o0_")])
        nout = len({n.split("_")[0] for n in z.files})
        return [[z[f"o{j}_{i}"] for j in range(nout)] for i in range(k)]
    in_names, out_names, runner = tflite_io(path)
    # quantize float inputs exactly as the app does for integer I/O models (w8a16, w8a8)
    prepped = [runner.prepare(*s) for s in inputs]
    data = {n: [p[k] for p in prepped] for n, k in zip(in_names, runner.inputs)}
    model = h.upload_model(str(path))
    job = h.submit_inference_job(model, device(), inputs=data, profile=False, name=f"seeanything drift {name}",
                                 options=f"--compute_unit {unit}")
    log(f"inference {name} -> {job.job_id}")
    st = job.wait()
    if not st.success:
        raise RuntimeError(f"{name}: {st.message}")
    res = job.download_output_data()
    keys = list(res.keys())
    order = []
    for on in out_names:  # match by tensor name, else fall back to the returned order
        hit = [k for k in keys if k == on or k.split(":")[0] == on.split(":")[0]]
        order.append(hit[0] if hit else None)
    if None in order:
        log(f"  output names {keys} did not match {out_names}; using returned order")
        order = keys
    outs = [runner.finish(dict(zip(runner.outputs, [np.asarray(res[k][i]) for k in order])))
            for i in range(len(inputs))]
    np.savez(f, **{f"o{j}_{i}": outs[i][j] for i in range(len(outs)) for j in range(len(order))})
    return outs


def cmd_drift(a) -> None:
    import torch

    from .data import COCO_PROMPT, Coco, load_rgb, mask_from_logits, owl_input, sam_input
    from .diff.match import diff_answers
    from .diff.stats import rate_summary
    from .drift import gt_objects, mask_iou
    from .export import mobilesam_checkpoint, tokenize, tokenizer
    from .owl_post import DEPLOY_THRESHOLD, owl_decode, owl_probs
    from .runtimes import TorchRunner
    from .wrappers import OwlImageTower, OwlTextTower, SamBoxDecoder, SamEncoder, load_mobilesam, load_owl

    torch.set_grad_enabled(False)
    h = hub()
    models, out = Path(a.models), Path(a.out)
    cache = out / "ondevice_cache"
    coco = Coco(a.ann, a.images)
    ids = coco.subset(a.n_owl, seed=1)  # a different draw from the CPU drift run
    sam_ids = ids[: a.n_sam]
    prompts = tokenize(tokenizer(), [COCO_PROMPT.format(n) for n in coco.names])
    det = load_owl()
    ref_img, ref_txt = TorchRunner(OwlImageTower(det)), TorchRunner(OwlTextTower(det))
    sam = load_mobilesam(mobilesam_checkpoint(Path(a.work)))
    ref_enc, ref_dec = TorchRunner(SamEncoder(sam)), TorchRunner(SamBoxDecoder(sam))

    imgs = {i: load_rgb(coco.path(i)) for i in ids}
    owl_in = [(owl_input(imgs[i]),) for i in ids]
    te_ref = np.concatenate([ref_txt(prompts[k:k + 1])[0] for k in range(len(prompts))])
    ref_dets = {}
    for i, (x,) in zip(ids, owl_in):
        hh, ww = imgs[i].shape[:2]
        ce, sh, sc, bx = ref_img(x)
        ref_dets[i] = owl_decode(owl_probs(ce[0], sh[0], sc[0], te_ref), bx[0], ww, hh)

    sam_in, scales, boxes_l, ref_masks = [], [], [], []
    for i in sam_ids:
        x, s = sam_input(imgs[i])
        sam_in.append((x,))
        scales.append(s)
        boxes, _ = gt_objects(coco, i, a.boxes_per_image)
        boxes_l.append(boxes)
        e = ref_enc(x)[0]
        hh, ww = imgs[i].shape[:2]
        ref_masks.append([mask_from_logits(ref_dec(e, (np.array(b) * s).astype(np.float32)[None])[0][0], s, hh, ww)
                          for b in boxes])

    result = {"device": DEVICE, "n_owl_images": len(ids), "n_sam_images": len(sam_ids), "targets": {}}
    for unit, v, tv, ev, dv in [tuple(t.split(":")) for t in a.targets.split(",")]:
        tag = f"{unit}_img-{v}_text-{tv}_enc-{ev}_dec-{dv}"
        log(f"target {tag}")
        r = {}
        try:
            txt = _run_on_device(h, models / f"owl_text_{tv}.tflite", unit, [(prompts[k:k + 1],) for k in range(len(prompts))],
                                 f"owl_text_{tv}_{unit}", cache)
            te = np.concatenate([o[0].reshape(1, -1) for o in txt]).astype(np.float64)
            te /= np.linalg.norm(te, axis=1, keepdims=True) + 1e-6
            r["text_cos_mean"] = float(np.mean(np.sum(te * te_ref, 1)))
            io = _run_on_device(h, models / f"owl_image_{v}.tflite", unit, owl_in, f"owl_image_{v}_{unit}", cache)
            flips, hard, changes = [], [], 0
            for i, o in zip(ids, io):
                hh, ww = imgs[i].shape[:2]
                ce, sh, sc, bx = (np.asarray(t).reshape(s) for t, s in
                                  zip(o, [(576, 512), (576,), (576,), (576, 4)]))
                d = owl_decode(owl_probs(ce, sh, sc, te), bx, ww, hh)
                df = diff_answers(ref_dets[i].above(DEPLOY_THRESHOLD), d.above(DEPLOY_THRESHOLD))
                flips.append(df.flipped)
                hard.append(df.hard(DEPLOY_THRESHOLD, 0.05))
                changes += df.changes
            r["detector_flip"] = rate_summary(np.array(flips), b=500)
            r["detector_hard_flip"] = rate_summary(np.array(hard), b=500)
            r["detector_box_changes"] = changes
        except Exception as e:  # keep going: one runtime failing on device is itself a result
            r["detector_error"] = f"{type(e).__name__}: {e}"
            log(f"  detector {tag} failed: {r['detector_error']}")
        try:
            eo = _run_on_device(h, models / f"sam_encoder_{ev}.tflite", unit, sam_in, f"sam_encoder_{ev}_{unit}", cache)
            dec_in, where = [], []
            for n, (o, s, boxes) in enumerate(zip(eo, scales, boxes_l)):
                e = np.asarray(o[0]).reshape(1, 256, 64, 64).astype(np.float32)
                for b in boxes:
                    dec_in.append((e, (np.array(b) * s).astype(np.float32)[None]))
                    where.append(n)
            do = _run_on_device(h, models / f"sam_decoder_{dv}.tflite", unit, dec_in, f"sam_decoder_{dv}_enc-{ev}_{unit}", cache)
            ious, k = [], 0
            for n, i in enumerate(sam_ids):
                hh, ww = imgs[i].shape[:2]
                for m_ref in ref_masks[n]:
                    low = np.asarray(do[k][0]).reshape(256, 256)
                    ious.append(mask_iou(m_ref, mask_from_logits(low, scales[n], hh, ww)))
                    k += 1
            f = np.array(ious)
            r["mask_objects"] = int(f.size)
            r["mask_iou_mean"] = float(f.mean())
            r["mask_iou_p05"] = float(np.percentile(f, 5))
        except Exception as e:
            r["mask_error"] = f"{type(e).__name__}: {e}"
            log(f"  mask {tag} failed: {r['mask_error']}")
        result["targets"][tag] = r
        log(f"  {tag}: {json.dumps({k: v for k, v in r.items() if not isinstance(v, dict)}, default=float)}")
        (out / "ondevice_drift.json").write_text(json.dumps(result, indent=1, default=float))
    log("done")


def cmd_layers(a) -> None:
    """Op types per compute unit for finished profile jobs (what falls back to CPU and why it is slow)."""
    h = hub()
    out = {}
    for jid in a.jobs.split(","):
        prof = h.get_job(jid).download_profile()
        by = {}
        for l in prof.get("execution_detail", []) or []:
            u = str(l.get("compute_unit", "?"))
            t = str(l.get("type", l.get("name", "?")))
            by.setdefault(u, {}).setdefault(t, 0)
            by[u][t] += 1
        out[jid] = by
        print(jid, json.dumps(by), flush=True)
    Path(a.out).mkdir(parents=True, exist_ok=True)
    (Path(a.out) / "layers.json").write_text(json.dumps(out, indent=1))


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(prog="seeanything_export.aihub")
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("devices", "profile", "drift", "layers"):
        p = sub.add_parser(name)
        p.add_argument("--models", default="/work/models")
        p.add_argument("--out", default="/out/aihub")
        p.add_argument("--work", default="/work")
        p.add_argument("--graphs", default=",".join(GRAPHS))
        p.add_argument("--ann", default="/data/annotations/instances_val2017.json")
        p.add_argument("--images", default="/data/val2017")
        p.add_argument("--jobs", default="")
        p.add_argument("--files", default="", help="profile: exact file stems, NPU only")
        p.add_argument("--n-owl", type=int, default=30)
        p.add_argument("--n-sam", type=int, default=12)
        p.add_argument("--boxes-per-image", type=int, default=4)
        p.add_argument("--targets", default="npu:w8a8:fp16:fp16:fp16,npu:fp16:fp16:fp16:fp16,npu:w8a8:fp16:fp16:w8a8",
                       help="unit:image:text:encoder:decoder variants, comma separated")
    a = ap.parse_args(argv)
    {"devices": cmd_devices, "profile": cmd_profile, "drift": cmd_drift, "layers": cmd_layers}[a.cmd](a)


if __name__ == "__main__":
    main()
