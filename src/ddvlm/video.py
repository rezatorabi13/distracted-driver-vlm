"""Clip synthesis, frame sampling and temporal post-processing (smoothing, segments, event metrics)."""
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from .config import CLASSES, SAFE, SEED

# (class code, seconds): safe -> texting -> safe -> phone call -> safe
DEFAULT_STORY = [("c0", 2), ("c1", 4), ("c0", 3), ("c2", 4), ("c0", 5)]


def build_clip(index: pd.DataFrame, out_path: Path, story=DEFAULT_STORY, fps: int = 10,
               size=(640, 480), seed: int = SEED) -> pd.DataFrame:
    """Render a single-driver clip, one distinct photo per second; returns per-second ground truth."""
    pool = index[index.anchor]
    rng = np.random.default_rng(seed)
    used, rows = set(), []
    writer = cv2.VideoWriter(str(out_path), cv2.VideoWriter_fourcc(*"mp4v"), fps, size)
    second = 0
    for cls, duration in story:
        candidates = pool[(pool.classname == cls) & ~pool.img.isin(used)]
        picks = candidates.iloc[rng.permutation(len(candidates))[:duration]]
        if len(picks) < duration:
            raise ValueError(f"not enough distinct {cls} images for the anchor driver")
        for row in picks.itertuples():
            used.add(row.img)
            frame = cv2.resize(cv2.imread(row.path), size)
            for _ in range(fps):
                writer.write(frame)
            rows.append({"second": second, "activity": CLASSES[cls],
                         "distracted": CLASSES[cls] != SAFE, "source_img": row.img})
            second += 1
    writer.release()
    return pd.DataFrame(rows)


def sample_frames(video_path: Path, every_sec: float = 1.0) -> list[tuple[float, np.ndarray]]:
    """Decode the clip and keep the frame at the centre of every `every_sec` window."""
    cap = cv2.VideoCapture(str(video_path))
    step = int(round(cap.get(cv2.CAP_PROP_FPS) * every_sec))
    fps = cap.get(cv2.CAP_PROP_FPS)
    frames, i = [], 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if i % step == step // 2:
            frames.append((i / fps, frame))
        i += 1
    cap.release()
    return frames


def jpeg_bytes(frame: np.ndarray, quality: int = 90) -> bytes:
    return cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, quality])[1].tobytes()


def smooth(flags, window: int = 3) -> np.ndarray:
    """Centred majority vote; removes single-frame flicker."""
    return pd.Series(flags).astype(float).rolling(window, center=True, min_periods=1).mean().gt(0.5).to_numpy()


def to_segments(flags, min_len: int = 1) -> list[tuple[int, int]]:
    """Runs of True as half-open [start, end) second intervals, dropping runs shorter than `min_len`."""
    padded = np.concatenate([[False], np.asarray(flags, bool), [False]])
    edges = np.flatnonzero(np.diff(padded.astype(int)))
    return [(int(s), int(e)) for s, e in zip(edges[::2], edges[1::2]) if e - s >= min_len]


def segments_to_flags(segments, n_seconds: int) -> np.ndarray:
    """Per-second flags from (start_sec, end_sec) segments, using each second's midpoint."""
    mid = np.arange(n_seconds) + 0.5
    flags = np.zeros(n_seconds, bool)
    for start, end in segments:
        flags |= (mid >= start) & (mid < end)
    return flags


def _iou(a, b) -> float:
    inter = max(0, min(a[1], b[1]) - max(a[0], b[0]))
    union = max(a[1], b[1]) - min(a[0], b[0])
    return inter / union if union else 0.0


def event_metrics(true_segments, pred_segments, min_iou: float = 0.3) -> dict:
    """Event-level recall/precision (IoU matching) and onset delay of matched events."""
    matched_pred, delays = set(), []
    for t in true_segments:
        best = max(range(len(pred_segments)), key=lambda j: _iou(t, pred_segments[j]), default=None)
        if best is not None and _iou(t, pred_segments[best]) >= min_iou:
            matched_pred.add(best)
            delays.append(pred_segments[best][0] - t[0])
    return {"true_events": len(true_segments), "predicted_events": len(pred_segments),
            "event_recall": round(len(delays) / len(true_segments), 3) if true_segments else float("nan"),
            "event_precision": round(len(matched_pred) / len(pred_segments), 3) if pred_segments else float("nan"),
            "mean_onset_delay_s": round(float(np.mean(delays)), 2) if delays else float("nan")}
