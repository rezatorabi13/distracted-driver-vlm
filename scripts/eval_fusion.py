"""Camera + telematics fusion (offline; reuses saved VLM outputs, no API calls).

1. Event-level: rules vs. learned fusion on simulated telematics windows whose vision scores are
   resampled from the real VLM outputs in results/image_predictions.csv.
2. Timeline: clock alignment + brake verification + fusion with the VLM timeline from eval_video.py.
3. Triage economics: event-triggered vs. continuous VLM analysis, from measured token counts.
"""
import json

import numpy as np
import pandas as pd

from ddvlm import plots
from ddvlm.config import FIGURES_DIR, RESULTS_DIR, SEED
from ddvlm.fusion import (FEATURES, fuse_timeline, fusion_model, out_of_fold_scores, rule_predictions,
                          simulate_events, threshold_at_precision)
from ddvlm.metrics import detector_scores
from ddvlm.telematics import HARSH_G, detect_brakes, simulate_stream
from ddvlm.video import to_segments
from ddvlm.vlm import DEFAULT_PROMPT

N_EVENTS = 2000
TARGET_PRECISION = 0.80      # alert budget: at most 1 in 5 alerts may be a false alarm
CLOCK_OFFSET_S = 4.0         # device clock ahead of camera clock (known from GPS sync)
AFTER_S = 2.0                # late-reaction window after a distraction ends
MIN_EVENT_S = 2

rng = np.random.default_rng(SEED)
summary = {}

# ---------------------------------------------------------------- 1. event-level fusion
images = pd.read_csv(RESULTS_DIR / "image_predictions.csv").dropna(subset=["p_distracted"])
images = images[images.prompt == DEFAULT_PROMPT]
vision_scores = images.rename(columns={"true_distracted": "distracted"})[["distracted", "p_distracted"]]
events = simulate_events(N_EVENTS, vision_scores, rng)
y = events.risky.to_numpy()
events["fusion_score"] = out_of_fold_scores(events, SEED)

thr = threshold_at_precision(y, events.fusion_score, TARGET_PRECISION)
rules = rule_predictions(events)
table = [detector_scores(name, y, pred) for name, pred in rules.items()]
table.append(detector_scores("learned fusion (p >= 0.5)", y, events.fusion_score >= 0.5))
if thr is not None:
    table.append(detector_scores(f"learned fusion @ precision >= {TARGET_PRECISION}", y, events.fusion_score >= thr))
table = pd.DataFrame(table)
table["false_alerts_per_1k_events"] = ((table.alerts - table.precision * table.alerts) / N_EVENTS * 1000).round(0)

coef = pd.Series(fusion_model().fit(events[FEATURES], y)[-1].coef_[0], index=FEATURES).round(2)
summary["event_level"] = {"n_events": N_EVENTS, "risky_rate": round(float(y.mean()), 3),
                          "vision_pool_size": len(vision_scores), "threshold": thr,
                          "detectors": table.to_dict("records"), "standardised_coefficients": coef.to_dict()}
plots.pr_curves(y, {"learned fusion": events.fusion_score, "vision score only": events.p_distracted},
                {r["detector"]: (r["recall"], r["precision"]) for r in table.to_dict("records")[:4]},
                FIGURES_DIR / "fusion_pr_curve.png", "Detecting distracted near-misses (out-of-fold)")

# ---------------------------------------------------------------- 2. timeline fusion
frames = pd.read_csv(RESULTS_DIR / "video_frames.csv")
duration = len(frames)
true_segs = to_segments(frames.distracted)
safe_segs = to_segments(~frames.distracted)
scenario = [("pothole", np.mean(true_segs[0])),                     # jolt while distracted
            ("harsh_brake", np.mean(true_segs[1]) + 0.5),           # the near-miss
            ("speed_bump", np.mean(safe_segs[1])),
            ("harsh_brake", safe_segs[-1][1] - 1.5)]                # attentive driver, third-party cause
tele = simulate_stream(duration, scenario, rng)
tele["device_time"] = tele.t + CLOCK_OFFSET_S                       # what the device records
tele["video_time"] = tele.device_time - CLOCK_OFFSET_S              # alignment to the camera clock
brakes = detect_brakes(tele, time_col="video_time")
vision_segs = to_segments(frames.smoothed, MIN_EVENT_S)
fused = fuse_timeline(vision_segs, brakes, AFTER_S)

# sensitivity: uncorrected clock error vs. attribution of the near-miss
reference = fused.event.value_counts()
sweep = []
for err in np.arange(-4.0, 6.5, 0.5):
    counts = fuse_timeline(vision_segs, detect_brakes(tele.assign(err_time=tele.t + err), time_col="err_time"),
                           AFTER_S).event.value_counts()
    diff = counts.sub(reference, fill_value=0)
    sweep.append({"clock_error_s": float(err), "correct": bool((diff == 0).all()),
                  "near_misses_missed": int(max(0, -diff.get("distracted_near_miss", 0))),
                  "attentive_brakes_blamed": int(max(0, -diff.get("harsh_brake_attentive", 0)))})
sweep = pd.DataFrame(sweep)
# contiguous band of correct attribution around zero error (isolated matches further out are coincidental)
zero = sweep.index[sweep.clock_error_s == 0][0]
lo, hi = zero, zero
while lo > 0 and sweep.correct[lo - 1]:
    lo -= 1
while hi < len(sweep) - 1 and sweep.correct[hi + 1]:
    hi += 1
tolerated = sweep.clock_error_s[lo:hi + 1]
summary["timeline"] = {"scenario": [(k, round(float(t), 1)) for k, t in scenario],
                       "applied_clock_correction_s": CLOCK_OFFSET_S,
                       "brakes": brakes.to_dict("records"), "events": fused.to_dict("records"),
                       "correct_attribution_for_clock_error_s": [float(tolerated.min()), float(tolerated.max())],
                       "clock_error_sweep": sweep.to_dict("records")}
fused.to_csv(RESULTS_DIR / "fused_events.csv", index=False)
plots.fused_timeline(frames.second, frames.distracted, frames.smoothed, tele, vision_segs, brakes, HARSH_G,
                     FIGURES_DIR / "fused_timeline.png")

# ---------------------------------------------------------------- 3. triage economics
video = json.loads((RESULTS_DIR / "video_metrics.json").read_text())
per_frame_tok = video["cost"]["A_input_tokens"] / video["cost"]["A_calls"]        # 1 image per second
native_tok = video["cost"]["B_input_tokens"] / video["clip_seconds"]              # native video, per second
DRIVING_S_PER_DAY, TRIGGERS_PER_DAY, CLIP_S = 8 * 3600, 20, 10                    # assumptions, per vehicle
options = {"continuous, per-frame images @1 fps": DRIVING_S_PER_DAY * per_frame_tok,
           "continuous, native video": DRIVING_S_PER_DAY * native_tok,
           "telematics-triggered clips, native video": TRIGGERS_PER_DAY * CLIP_S * native_tok}
summary["economics"] = {"measured_input_tokens_per_second": {"per_frame_image": round(per_frame_tok),
                                                             "native_video": round(native_tok, 1)},
                        "assumptions": {"driving_hours_per_day": 8, "telematics_triggers_per_day": TRIGGERS_PER_DAY,
                                        "clip_seconds": CLIP_S},
                        "input_tokens_per_vehicle_day": {k: round(v) for k, v in options.items()}}

(RESULTS_DIR / "fusion_metrics.json").write_text(json.dumps(summary, indent=2, default=str))
print(table.to_string(index=False))
print("\ncoefficients:", coef.to_dict())
print("\n" + fused.to_string(index=False))
print("\nclock-error sweep:\n" + sweep.to_string(index=False))
print("\n", json.dumps(summary["economics"], indent=1))
