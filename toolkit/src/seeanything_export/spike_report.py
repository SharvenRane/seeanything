"""Grade phase 2 phone results (spike/run_spike.sh output) against the deep check go / no go table.

    python -m seeanything_export.spike_report spike/results/<run folder> [--out report.md]

Reads every bench JSON the app wrote and prints one table per run plus the verdict per threshold.
Emulator results are labelled functional only and never graded.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

# measurement -> (go if <=, borderline if <=) for "lower is better"; fps rows are "higher is better"
LOWER = {
    "detector_p50_ms": (25.0, 50.0),  # OWL-ViT license clean path
    "mask_per_object_p50_ms": (8.0, 20.0),
    "word_switch_ms": (150.0, None),  # runtime prompt: go under 150 ms, no borderline
    "peak_pss_mb": (600.0, 900.0),
}
HIGHER = {
    "fps_mean": (15.0, 10.0),
    "fps_last_minute_soak": (12.0, 8.0),
}


def grade_lower(v, go, border):
    if v is None:
        return "n/a"
    if v <= go:
        return "go"
    if border is not None and v <= border:
        return "borderline"
    return "no go"


def grade_higher(v, go, border):
    if v is None:
        return "n/a"
    return "go" if v >= go else "borderline" if v >= border else "no go"


def stage(r, k, field="p50_ms"):
    s = r.get("stages", {}).get(k)
    return None if s is None else s.get(field)


def summarise(r: dict) -> dict:
    sw = [w.get("switch_to_first_frame_ms") for w in r.get("word_switches", []) if w.get("switch_to_first_frame_ms")]
    m = {
        "detector_p50_ms": stage(r, "owl_image"),
        "mask_per_object_p50_ms": stage(r, "sam_decoder_per_object"),
        "sam_encoder_p50_ms": stage(r, "sam_encoder"),
        "text_encode_p50_ms": stage(r, "text_encode"),
        "frame_total_p50_ms": stage(r, "frame_total"),
        "word_switch_ms": max(sw) if sw else None,
        "peak_pss_mb": r.get("peak_pss_mb"),
        "fps_mean": r.get("fps_mean"),
        "fps_first_minute": r.get("fps_first_minute"),
        "fps_last_minute_soak": r.get("fps_last_minute") if r.get("duration_s", 0) >= 540 else None,
        "max_thermal_status": max((t.get("status", 0) for t in r.get("thermal", [])), default=None),
    }
    v = {k: grade_lower(m[k], *LOWER[k]) for k in LOWER}
    v.update({k: grade_higher(m[k], *HIGHER[k]) for k in HIGHER})
    if m["max_thermal_status"] is not None and m["max_thermal_status"] >= 3 and m["fps_last_minute_soak"] is not None:
        v["fps_last_minute_soak"] = "no go (thermal severe)"
    return {"metrics": m, "verdicts": v}


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(prog="seeanything_export.spike_report")
    ap.add_argument("folder")
    ap.add_argument("--out", default=None)
    a = ap.parse_args(argv)
    L = []
    for f in sorted(Path(a.folder).glob("*.json")):
        r = json.loads(f.read_text())
        if "stages" not in r:
            continue
        dev = r.get("device", {})
        emu = dev.get("is_emulator", False)
        L += [f"## {r.get('tag', f.stem)}", "",
              f"{dev.get('manufacturer')} {dev.get('model')} ({dev.get('soc')}), requested {r.get('backend_requested')} "
              f"{r.get('variant')}, active {r.get('active_backends')}, {r.get('frames')} frames in {r.get('duration_s', 0):.0f} s"
              + ("  **emulator: functional only, not graded**" if emu else ""), ""]
        if r.get("fallback_notes"):
            L += ["Fallbacks: " + "; ".join(r["fallback_notes"]), ""]
        s = summarise(r)
        L += ["| measurement | value | verdict |", "|---|---|---|"]
        for k, val in s["metrics"].items():
            shown = "" if val is None else (f"{val:.1f}" if isinstance(val, float) else str(val))
            L.append(f"| {k} | {shown} | {'' if emu else s['verdicts'].get(k, '')} |")
        L.append("")
    text = "\n".join(L) + "\n"
    print(text)
    if a.out:
        Path(a.out).write_text(text)


if __name__ == "__main__":
    main()
