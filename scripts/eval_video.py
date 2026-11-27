"""Temporal distraction detection on a synthetic single-driver clip.

Method A: per-frame classification at 1 fps + temporal smoothing + minimum-duration segments.
Method B: one native-video request returning activity segments.
Writes results/video_frames.csv, results/video_metrics.json, results/figures/video_timeline.png.
API calls = clip length in seconds + 1 (cached).
"""
import json

import pandas as pd
from dotenv import load_dotenv

from ddvlm import plots
from ddvlm.config import CACHE_DIR, FIGURES_DIR, RESULTS_DIR, ROOT, SAFE
from ddvlm.data import load_index
from ddvlm.metrics import binary_report
from ddvlm.video import (build_clip, event_metrics, jpeg_bytes, sample_frames, segments_to_flags, smooth,
                         to_segments)
from ddvlm.vlm import GeminiVLM, p_distracted

SMOOTH_WINDOW = 3
MIN_EVENT_S = 2

load_dotenv(ROOT / ".env")
vlm = GeminiVLM()
CACHE_DIR.mkdir(exist_ok=True)
clip = CACHE_DIR / "clip.mp4"
truth = build_clip(load_index(), clip)
n = len(truth)

# Method A
frame_rows = []
for t, frame in sample_frames(clip):
    res = vlm.classify_image(jpeg_bytes(frame))
    out = res.output or {"activity": SAFE, "confidence": 0.5}   # failed call -> uninformative
    frame_rows.append({"second": int(t), "pred_activity": out["activity"],
                       "p_distracted": p_distracted(out["activity"], out["confidence"]),
                       "input_tokens": res.input_tokens, "latency_s": res.latency_s, "failed": res.output is None})
frames = truth.merge(pd.DataFrame(frame_rows), on="second")
frames["raw"] = frames.p_distracted >= 0.5
frames["smoothed"] = smooth(frames.raw, SMOOTH_WINDOW)

# Method B
res_b = vlm.segment_video(clip.read_bytes())
native_segments = [(s["start_sec"], s["end_sec"]) for s in (res_b.output or {"segments": []})["segments"]
                   if s["activity"] != SAFE]
frames["native_video"] = segments_to_flags(native_segments, n)

true_segments = to_segments(frames.distracted)
methods = {
    "A: per-frame (raw)": (frames.raw, to_segments(frames.raw)),
    f"A: per-frame + smoothing (w={SMOOTH_WINDOW}, min {MIN_EVENT_S}s)":
        (frames.smoothed, to_segments(frames.smoothed, MIN_EVENT_S)),
    "B: native video": (frames.native_video, to_segments(frames.native_video)),
}
metrics = {"model": vlm.model, "clip_seconds": n, "true_events": true_segments, "methods": {}}
for name, (flags, segs) in methods.items():
    b = binary_report(frames.distracted, flags)
    metrics["methods"][name] = {"per_second_recall": b["recall"]["value"],
                                "per_second_precision": b["precision"]["value"],
                                "per_second_accuracy": round(float((flags == frames.distracted).mean()), 3),
                                **event_metrics(true_segments, segs), "segments": segs}
metrics["cost"] = {
    "A_calls": len(frames), "A_input_tokens": int(frames.input_tokens.sum()),
    "A_latency_s_total": round(frames.latency_s.sum(), 1),
    "B_calls": 1, "B_input_tokens": res_b.input_tokens, "B_latency_s": round(res_b.latency_s or 0, 1),
    "A_failed_frames": int(frames.failed.sum()), "B_failed": res_b.output is None,
}

RESULTS_DIR.mkdir(exist_ok=True)
frames.drop(columns=["failed"]).to_csv(RESULTS_DIR / "video_frames.csv", index=False)
(RESULTS_DIR / "video_metrics.json").write_text(json.dumps(metrics, indent=2))
plots.timelines(frames.second, {"ground truth": frames.distracted, "A raw": frames.raw,
                                "A smoothed": frames.smoothed, "B native": frames.native_video},
                FIGURES_DIR / "video_timeline.png", "Distraction timeline (shaded = distracted)")

print(pd.DataFrame(metrics["methods"]).T.drop(columns="segments").to_string())
print(json.dumps(metrics["cost"], indent=1))
