"""Zero-shot VLM evaluation on held-out drivers, comparing prompt versions on the same images.

Writes results/image_predictions.csv, results/image_metrics.json, results/figures/confusion_<prompt>.png.
API calls = (9 * per_class + n_safe) per prompt version (cached on disk; re-runs are free).
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from dotenv import load_dotenv
from tqdm import tqdm

from ddvlm import plots
from ddvlm.config import CLASSES, FIGURES_DIR, RESULTS_DIR, RISK_GROUP, ROOT, SAFE
from ddvlm.data import evaluation_set, load_index
from ddvlm.metrics import binary_report, multiclass_report, selective_accuracy
from ddvlm.vlm import IMAGE_PROMPTS, GeminiVLM, QuotaExhausted, p_distracted

LEFT_RIGHT = {frozenset(p) for p in [("texting_right", "texting_left"), ("phone_right", "phone_left")]}

ap = argparse.ArgumentParser()
ap.add_argument("--per-class", type=int, default=3, help="images per distraction class")
ap.add_argument("--n-safe", type=int, default=10, help="safe-driving images (the binary negatives)")
ap.add_argument("--prompts", nargs="+", default=list(IMAGE_PROMPTS), choices=list(IMAGE_PROMPTS))
args = ap.parse_args()

load_dotenv(ROOT / ".env")
vlm = GeminiVLM()
eval_df = evaluation_set(load_index(), args.per_class, args.n_safe)
labels = list(CLASSES.values())


def run(prompt: str) -> pd.DataFrame:
    rows = []
    for r in tqdm(eval_df.itertuples(), total=len(eval_df), desc=prompt):
        res = vlm.classify_image(Path(r.path).read_bytes(), prompt=prompt)
        out = res.output or {}
        rows.append({"prompt": prompt, "img": r.img, "subject": r.subject, "true_activity": r.activity,
                     "pred_activity": out.get("activity"), "confidence": out.get("confidence"),
                     "evidence": out.get("evidence"), "latency_s": res.latency_s,
                     "input_tokens": res.input_tokens, "output_tokens": res.output_tokens, "error": res.error})
    df = pd.DataFrame(rows)
    df["true_distracted"] = df.true_activity != SAFE
    df["pred_distracted"] = df.pred_activity.notna() & (df.pred_activity != SAFE)
    df["p_distracted"] = [p_distracted(a, c) if isinstance(a, str) else np.nan
                          for a, c in zip(df.pred_activity, df.confidence)]
    df["correct"] = df.pred_activity == df.true_activity
    return df


def evaluate(df: pd.DataFrame) -> dict:
    ok = df.dropna(subset=["pred_activity"])
    wrong = ok[~ok.correct]
    return {
        "n_images": len(df), "n_failed": int(len(df) - len(ok)),
        "binary_distracted": binary_report(ok.true_distracted, ok.pred_distracted),
        "ten_class": multiclass_report(ok.true_activity, ok.pred_activity, labels),
        "risk_group": multiclass_report(ok.true_activity.map(RISK_GROUP), ok.pred_activity.map(RISK_GROUP),
                                        sorted(set(RISK_GROUP.values()))),
        "left_right_swaps": int(sum(frozenset(p) in LEFT_RIGHT for p in zip(wrong.true_activity, wrong.pred_activity))),
        "selective_accuracy": selective_accuracy(ok.correct, ok.confidence).to_dict("records"),
        "mean_confidence": {"correct": round(ok.confidence[ok.correct].mean(), 3),
                            "wrong": round(ok.confidence[~ok.correct].mean(), 3)},
        "latency_s": {"p50": round(ok.latency_s.median(), 2), "p95": round(np.percentile(ok.latency_s, 95), 2)},
        "tokens_per_image": {"input": round(ok.input_tokens.mean()), "output": round(ok.output_tokens.mean())},
    }


results, metrics = [], {"model": vlm.model, "test_drivers": sorted(eval_df.subject.unique()), "prompts": {}}
try:
    for prompt in args.prompts:
        df = run(prompt)
        results.append(df)
        metrics["prompts"][prompt] = evaluate(df)
        ok = df.dropna(subset=["pred_activity"])
        plots.confusion(ok.true_activity, ok.pred_activity, labels, FIGURES_DIR / f"confusion_{prompt}.png",
                        f"{vlm.model}, prompt {prompt}, held-out drivers (n={len(ok)})")
except QuotaExhausted as e:
    print("Daily quota exhausted - partial results kept:", str(e)[:120])

RESULTS_DIR.mkdir(exist_ok=True)
pd.concat(results).to_csv(RESULTS_DIR / "image_predictions.csv", index=False)
(RESULTS_DIR / "image_metrics.json").write_text(json.dumps(metrics, indent=2, default=float))

summary = pd.DataFrame({p: {"binary recall": m["binary_distracted"]["recall"]["value"],
                            "binary precision": m["binary_distracted"]["precision"]["value"],
                            "specificity": m["binary_distracted"]["specificity"]["value"],
                            "10-class acc": m["ten_class"]["accuracy"]["value"],
                            "10-class acc 95% CI": m["ten_class"]["accuracy"]["ci95"],
                            "macro-F1": m["ten_class"]["macro_f1"],
                            "risk-group acc": m["risk_group"]["accuracy"]["value"],
                            "risk-group acc 95% CI": m["risk_group"]["accuracy"]["ci95"],
                            "left/right swaps": m["left_right_swaps"],
                            "conf. correct/wrong": tuple(m["mean_confidence"].values())}
                        for p, m in metrics["prompts"].items()})
print(summary.to_string())
for df in results:
    print(f"\nerrors ({df.prompt.iloc[0]}):")
    print(df[~df.correct][["true_activity", "pred_activity", "confidence"]].to_string(index=False))
