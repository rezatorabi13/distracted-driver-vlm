"""Simulated vehicle telematics (10 Hz longitudinal accel + speed), features and brake detection.

No public dataset pairs cabin video with synchronised telematics, so signals are simulated with
simple kinematics. Event kinds are chosen to reproduce the failure modes of threshold rules:
mild emergency brakes that stay above the threshold, and road impulses that cross it.
"""
import numpy as np
import pandas as pd

FS = 10                # Hz
HARSH_G = -0.40        # common harsh-braking threshold
MIN_DROP_KMH = 8.0     # a real brake must also remove speed
G_TO_KMH_PER_S = 9.81 * 3.6

KINDS = ("normal", "harsh_brake", "pothole", "speed_bump")


def _add_event(accel: np.ndarray, t: np.ndarray, kind: str, centre: float, rng) -> None:
    if kind == "harsh_brake":
        depth, width = rng.uniform(0.30, 0.80), rng.uniform(0.4, 0.8)
        accel -= depth * np.exp(-0.5 * ((t - centre) / width) ** 2)
    elif kind == "speed_bump":
        depth, width = rng.uniform(0.35, 0.55), rng.uniform(0.10, 0.20)
        accel -= depth * np.exp(-0.5 * ((t - centre) / width) ** 2)
        accel += 0.6 * depth * np.exp(-0.5 * ((t - centre - 3 * width) / width) ** 2)
    elif kind == "pothole":
        i = int(np.argmin(np.abs(t - centre)))
        accel[i] -= rng.uniform(0.45, 0.70)
        accel[i + 1] += rng.uniform(0.35, 0.55)


def _speed(accel: np.ndarray, v0: float) -> np.ndarray:
    return np.clip(v0 + np.cumsum(accel) * G_TO_KMH_PER_S / FS, 0, None)


def simulate_window(kind: str, rng, seconds: float = 6.0) -> dict:
    t = np.arange(int(seconds * FS)) / FS
    accel = rng.normal(0, 0.03, len(t))
    if kind != "normal":
        _add_event(accel, t, kind, rng.uniform(2, 4), rng)
    return {"t": t, "accel": accel, "speed": _speed(accel, rng.uniform(40, 90))}


def simulate_stream(duration_s: float, events: list[tuple[str, float]], rng, v0: float = 70.0) -> pd.DataFrame:
    t = np.arange(int(duration_s * FS)) / FS
    accel = rng.normal(0, 0.03, len(t))
    for kind, centre in events:
        _add_event(accel, t, kind, centre, rng)
    return pd.DataFrame({"t": t, "accel_g": accel, "speed_kmh": _speed(accel, v0)})


def window_features(accel: np.ndarray, speed: np.ndarray) -> dict:
    return {
        "min_accel_g": float(accel.min()),
        "speed_drop_kmh": float((np.maximum.accumulate(speed) - speed).max()),
        "jerk_max_g_s": float(np.abs(np.diff(accel)).max() * FS),
        "decel_duration_s": float((accel < -0.2).sum() / FS),
    }


def detect_brakes(df: pd.DataFrame, time_col: str = "t", harsh_g: float = HARSH_G,
                  min_drop_kmh: float = MIN_DROP_KMH, context_s: float = 2.0) -> pd.DataFrame:
    """Threshold crossings, verified by speed loss: crossings without it are road jolts."""
    below = np.concatenate([[0], (df.accel_g.to_numpy() <= harsh_g).astype(int), [0]])
    edges = np.flatnonzero(np.diff(below))
    runs = []
    for s, e in zip(edges[::2], edges[1::2]):
        if runs and s - runs[-1][1] <= 3:      # bridge short gaps: one noisy brake = one event
            runs[-1] = (runs[-1][0], e)
        else:
            runs.append((s, e))
    times = df[time_col].to_numpy()
    rows = []
    for s, e in runs:
        win = df[(df[time_col] >= times[s] - context_s) & (df[time_col] <= times[e - 1] + context_s)]
        drop = float(win.speed_kmh.iloc[0] - win.speed_kmh.min())
        rows.append({"time_s": round(float(times[s]), 1),
                     "min_accel_g": round(float(df.accel_g.iloc[s:e].min()), 2),
                     "speed_drop_kmh": round(drop, 1),
                     "type": "harsh_brake" if drop >= min_drop_kmh else "jolt"})
    return pd.DataFrame(rows, columns=["time_s", "min_accel_g", "speed_drop_kmh", "type"])
