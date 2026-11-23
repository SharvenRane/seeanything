"""Desktop CPU latency of every exported graph (sanity numbers, not phone numbers).

LiteRT through ai_edge_litert's Interpreter (XNNPACK where the kernels exist), ONNX Runtime CPU for
the FP32 .onnx fallback files, and the PyTorch reference, at 1, 4 and 8 threads.
"""
from __future__ import annotations

import argparse
import json
import platform
import time
from pathlib import Path

import numpy as np
import torch

from .data import COCO_PROMPT, load_rgb, owl_input, sam_input
from .export import mobilesam_checkpoint, tokenize, tokenizer
from .runtimes import OrtRunner, TfliteRunner, TorchRunner
from .wrappers import OwlImageTower, OwlTextTower, SamBoxDecoder, SamEncoder, load_mobilesam, load_owl

GRAPHS = ["owl_image", "owl_text", "sam_encoder", "sam_decoder"]


def inputs_for(graph: str, img: np.ndarray, ids: np.ndarray, emb: np.ndarray) -> tuple:
    if graph == "owl_image":
        return (owl_input(img),)
    if graph == "owl_text":
        return (ids,)
    if graph == "sam_encoder":
        return (sam_input(img)[0],)
    return (emb, np.array([[100.0, 120.0, 400.0, 500.0]], np.float32))


def time_it(fn, args, warm: int, iters: int, budget_s: float) -> dict:
    for _ in range(warm):
        fn(*args)
    ts = []
    t_end = time.time() + budget_s
    for _ in range(iters):
        t0 = time.perf_counter()
        fn(*args)
        ts.append(1000 * (time.perf_counter() - t0))
        if time.time() > t_end and len(ts) >= 3:
            break
    a = np.array(ts)
    return {"n": int(a.size), "p50_ms": float(np.median(a)), "p90_ms": float(np.percentile(a, 90)),
            "min_ms": float(a.min())}


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(prog="seeanything_export.bench")
    ap.add_argument("--models", default="/work/models")
    ap.add_argument("--work", default="/work")
    ap.add_argument("--image", default="/data/val2017/000000039769.jpg")
    ap.add_argument("--threads", default="1,4,8")
    ap.add_argument("--variants", default="fp32,fp16,int8dyn,w8a16,w8a8")
    ap.add_argument("--iters", type=int, default=20)
    ap.add_argument("--budget", type=float, default=60.0, help="seconds per measurement at most")
    ap.add_argument("--out", default="/out/bench")
    a = ap.parse_args(argv)
    torch.set_grad_enabled(False)
    models, out = Path(a.models), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    img = load_rgb(a.image)
    ids = tokenize(tokenizer(), [COCO_PROMPT.format("cat")])
    det = load_owl()
    sam = load_mobilesam(mobilesam_checkpoint(Path(a.work)))
    torch_mods = {"owl_image": OwlImageTower(det), "owl_text": OwlTextTower(det), "sam_encoder": SamEncoder(sam),
                  "sam_decoder": SamBoxDecoder(sam)}
    emb = TorchRunner(torch_mods["sam_encoder"])(sam_input(img)[0])[0]
    threads = [int(t) for t in a.threads.split(",")]
    rows = []
    for g in GRAPHS:
        args = inputs_for(g, img, ids, emb)
        for th in threads:
            r = time_it(TorchRunner(torch_mods[g], threads=th), args, 2, a.iters, a.budget)
            rows.append({"graph": g, "runtime": "pytorch", "variant": "fp32", "threads": th, **r})
            print(rows[-1], flush=True)
            onnx = models / f"{g}_fp32.onnx"
            if onnx.exists():
                r = time_it(OrtRunner(onnx, th), args, 2, a.iters, a.budget)
                rows.append({"graph": g, "runtime": "onnxruntime", "variant": "fp32", "threads": th, **r})
                print(rows[-1], flush=True)
            for v in a.variants.split(","):
                if g == "owl_text" and v in ("w8a16", "w8a8"):
                    continue  # aborts inside the desktop LiteRT interpreter (see docs/STATUS.md)
                p = models / f"{g}_{v}.tflite"
                if not p.exists():
                    continue
                r = time_it(TfliteRunner(p, th), args, 2, a.iters, a.budget)
                rows.append({"graph": g, "runtime": "litert", "variant": v, "threads": th,
                             "size_mb": p.stat().st_size / 1e6, **r})
                print(rows[-1], flush=True)
    info = {"platform": {"machine": platform.machine(), "processor": platform.processor(),
                         "python": platform.python_version(), "torch": torch.__version__},
            "rows": rows}
    (out / "bench.json").write_text(json.dumps(info, indent=1))
    lines = ["| graph | runtime | variant | size MB | " + " | ".join(f"p50 ms, {t} thr" for t in threads) + " |",
             "|---|---|---|---|" + "---|" * len(threads)]
    keys = []
    for r in rows:
        k = (r["graph"], r["runtime"], r["variant"])
        if k not in keys:
            keys.append(k)
    for k in keys:
        cells = []
        size = ""
        for t in threads:
            m = [r for r in rows if (r["graph"], r["runtime"], r["variant"]) == k and r["threads"] == t]
            cells.append(f"{m[0]['p50_ms']:.1f}" if m else "")
            if m and "size_mb" in m[0]:
                size = f"{m[0]['size_mb']:.1f}"
        lines.append(f"| {k[0]} | {k[1]} | {k[2]} | {size} | " + " | ".join(cells) + " |")
    (out / "bench.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
