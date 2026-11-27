"""Late fusion of VLM distraction scores and telematics: event-level classifier and timeline rules."""
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import precision_recall_curve
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .telematics import HARSH_G, simulate_window, window_features

FEATURES = ["p_distracted", "min_accel_g", "speed_drop_kmh", "jerk_max_g_s", "decel_duration_s"]

# P(road event | driver state): distracted drivers react late, so harsh brakes are more frequent
EVENT_PRIORS = {True:  {"harsh_brake": 0.30, "pothole": 0.12, "speed_bump": 0.12},
                False: {"harsh_brake": 0.12, "pothole": 0.12, "speed_bump": 0.12}}


def simulate_events(n: int, vision_scores: pd.DataFrame, rng, p_distracted_driver: float = 0.4) -> pd.DataFrame:
    """Event windows with simulated telematics and *measured* VLM scores.

    The vision score of each event is resampled from real VLM outputs on held-out images whose
    ground truth matches the event's driver state, so fusion inherits the VLM's actual error profile.
    """
    pools = {d: g.p_distracted.to_numpy() for d, g in vision_scores.groupby("distracted")}
    rows = []
    for _ in range(n):
        distracted = bool(rng.random() < p_distracted_driver)
        priors = EVENT_PRIORS[distracted]
        kind = rng.choice([*priors, "normal"], p=[*priors.values(), 1 - sum(priors.values())])
        w = simulate_window(kind, rng)
        rows.append({"distracted": distracted, "road_event": kind,
                     "risky": distracted and kind == "harsh_brake",
                     "p_distracted": float(rng.choice(pools[distracted])),
                     **window_features(w["accel"], w["speed"])})
    return pd.DataFrame(rows)


def fusion_model():
    return make_pipeline(StandardScaler(), LogisticRegression(class_weight="balanced"))


def out_of_fold_scores(events: pd.DataFrame, seed: int) -> np.ndarray:
    cv = StratifiedKFold(5, shuffle=True, random_state=seed)
    return cross_val_predict(fusion_model(), events[FEATURES], events.risky, cv=cv, method="predict_proba")[:, 1]


def rule_predictions(events: pd.DataFrame) -> dict[str, np.ndarray]:
    vision = events.p_distracted.to_numpy() >= 0.5
    telem = events.min_accel_g.to_numpy() <= HARSH_G
    return {"vision only (p >= 0.5)": vision, "telematics only (< -0.4 g)": telem,
            "AND rule": vision & telem, "OR rule": vision | telem}


def threshold_at_precision(y, scores, target: float) -> float | None:
    """Lowest score threshold whose precision meets `target` (= max recall at that precision)."""
    precision, _, thresholds = precision_recall_curve(y, scores)
    ok = np.flatnonzero(precision[:-1] >= target)
    return float(thresholds[ok[0]]) if len(ok) else None


ACTIONS = {
    "distracted_near_miss": ("high", "coaching: review clip with driver"),
    "harsh_brake_attentive": ("medium", "retain clip: likely third-party cause / exoneration"),
    "distraction_no_incident": ("low", "aggregate into driver risk score"),
    "road_jolt": ("none", "suppress alert; geotag as road hazard"),
}


def fuse_timeline(distraction_segments, brakes: pd.DataFrame, after_s: float = 2.0) -> pd.DataFrame:
    """Join camera distraction segments with verified brakes on a common clock.

    A harsh brake during a distraction, or within `after_s` after it ends (late reaction),
    upgrades the distraction to a near-miss.
    """
    events, used = [], set()
    harsh = brakes[brakes.type == "harsh_brake"]
    for start, end in distraction_segments:
        hit = harsh[(harsh.time_s >= start) & (harsh.time_s <= end + after_s)]
        used.update(hit.index)
        events.append((start, end, "distracted_near_miss" if len(hit) else "distraction_no_incident"))
    for i, b in brakes.iterrows():
        if i not in used:
            events.append((b.time_s, b.time_s, "harsh_brake_attentive" if b.type == "harsh_brake" else "road_jolt"))
    df = pd.DataFrame(events, columns=["start_s", "end_s", "event"]).sort_values("start_s", ignore_index=True)
    df["priority"] = df.event.map(lambda e: ACTIONS[e][0])
    df["action"] = df.event.map(lambda e: ACTIONS[e][1])
    return df
