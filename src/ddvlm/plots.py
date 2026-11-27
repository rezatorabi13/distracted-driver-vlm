"""Figures written to results/figures."""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import ConfusionMatrixDisplay, confusion_matrix, precision_recall_curve


def _save(fig, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def confusion(y_true, y_pred, labels, path, title):
    fig, ax = plt.subplots(figsize=(8, 7))
    cm = confusion_matrix(y_true, y_pred, labels=labels)
    ConfusionMatrixDisplay(cm, display_labels=labels).plot(ax=ax, cmap="Blues", colorbar=False,
                                                           xticks_rotation=45)
    ax.set_title(title)
    _save(fig, path)


def timelines(seconds, rows: dict, path, title):
    """rows: label -> boolean per-second array."""
    fig, axes = plt.subplots(len(rows), 1, figsize=(12, 0.9 * len(rows) + 0.6), sharex=True)
    for ax, (label, flags) in zip(np.atleast_1d(axes), rows.items()):
        ax.fill_between(seconds, np.asarray(flags, int), step="post", alpha=0.6)
        ax.set_yticks([]); ax.set_ylim(0, 1.05)
        ax.set_ylabel(label, rotation=0, ha="right", va="center")
    np.atleast_1d(axes)[-1].set_xlabel("time (s)")
    fig.suptitle(title)
    _save(fig, path)


def pr_curves(y, curves: dict, points: dict, path, title):
    fig, ax = plt.subplots(figsize=(6, 4.5))
    for name, scores in curves.items():
        p, r, _ = precision_recall_curve(y, scores)
        ax.plot(r, p, lw=2, label=name)
    for name, (r, p) in points.items():
        ax.scatter(r, p, s=50, zorder=3, label=name)
    ax.set_xlabel("recall (near-misses caught)"); ax.set_ylabel("precision (alerts that are real)")
    ax.set_title(title); ax.grid(alpha=0.3); ax.legend(fontsize=8, loc="lower left")
    _save(fig, path)


def fused_timeline(seconds, truth, vision, tele, segments, brakes, harsh_g, path):
    fig, axes = plt.subplots(3, 1, figsize=(12, 6.5), sharex=True)
    axes[0].step(seconds, np.asarray(truth, int), where="post", lw=2, alpha=0.5, label="ground truth")
    axes[0].step(seconds, np.asarray(vision, int), where="post", lw=2, ls="--", label="VLM (smoothed)")
    axes[0].set_yticks([0, 1]); axes[0].set_yticklabels(["attentive", "distracted"])
    axes[0].legend(loc="upper right", fontsize=8); axes[0].set_title("Cabin camera")
    axes[1].plot(tele.video_time, tele.accel_g); axes[1].axhline(harsh_g, color="r", ls="--", lw=1)
    axes[1].set_ylabel("accel (g)"); axes[1].set_title("Telematics (clock-aligned)")
    for b in brakes.itertuples():
        axes[1].annotate(b.type, (b.time_s, b.min_accel_g), xytext=(5, -12), textcoords="offset points", fontsize=8)
    axes[2].plot(tele.video_time, tele.speed_kmh, color="green"); axes[2].set_ylabel("km/h")
    axes[2].set_xlabel("time (s)")
    for s, e in segments:
        for ax in axes:
            ax.axvspan(s, e, color="red", alpha=0.08)
    _save(fig, path)
