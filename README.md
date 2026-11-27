# Distracted-Driver Risk Detection: VLM + Telematics Fusion

<p align="center">
  <img src="Banner.png" alt="Distracted-Driver Risk Detection: VLM + Telematics Fusion" width="100%">
</p>

Detects **distracted near-misses** by fusing a vision-language model (Gemini) running on cabin-camera
footage with vehicle telematics. The camera explains *why* something happened; the accelerometer says
*whether* something happened. Together they turn a stream of noisy alerts into a short, prioritised
queue of events a fleet safety team can act on.

## Why fleets need fused alerts

| Signal alone | Failure mode in a fleet |
|---|---|
| Telematics (harsh-brake threshold) | Potholes and speed bumps trigger it; it can't tell a driver's mistake from a third party's |
| Camera AI (phone / distraction detection) | High volume: most distractions end without incident, and nobody can review hours of video |

Fusion assigns **cause** to **severity**, and each fused event maps to an action:

| Fused event | Priority | Action |
|---|---|---|
| Distraction + verified harsh brake | high | Coaching: review the clip with the driver |
| Harsh brake, driver attentive | medium | Keep the clip: likely third-party cause, evidence that clears the driver |
| Distraction, no incident | low | Add to the driver's risk score |
| Road jolt (accel spike, no speed loss) | none | Suppress the alert; geotag as a road hazard |

Three business levers follow from this:
- **Reviewer time.** Fusion raises alert precision, which cuts false alerts.
- **Claims and liability.** The clip shows whether the driver was attentive, which can exonerate them.
- **Cost.** Telematics triggers decide which few seconds of video reach the VLM, so the model never
  processes whole shifts.

## System

```mermaid
flowchart LR
    CAM[Cabin camera] --> S[Frame sampling 1 fps<br/>or native video clip]
    S --> VLM[Gemini VLM<br/>schema-constrained JSON]
    VLM --> T[Temporal smoothing<br/>+ min-duration segments]
    IMU[Telematics 10 Hz<br/>accel + speed] --> A[Clock alignment<br/>+ resampling]
    A --> B[Brake verification<br/>threshold AND speed loss]
    T --> F{Fusion}
    B --> F
    F --> Q[Prioritised event queue]
```

## Results

All VLM numbers come from `gemini-3.5-flash-lite`, zero-shot, on 4 held-out drivers (p050, p051, p061, p064)
that do not appear in any other split. The numbers in brackets are 95% Wilson intervals. The evaluation
sets are deliberately small (37 images, one 18 s clip) to keep API usage low, so the intervals are wide.

### 1. Image classification, and prompt iteration driven by error analysis

| Metric | Prompt v1 | Prompt v2 (adds camera geometry) |
|---|---|---|
| Distracted recall (n=27) | 0.89 [0.72, 0.96] | 0.85 [0.68, 0.94] |
| Distracted precision | 0.92 [0.76, 0.98] | 0.96 [0.80, 0.99] |
| Specificity, safe driving (n=10) | 0.80 [0.49, 0.94] | 0.90 [0.60, 0.98] |
| 10-class accuracy | 0.68 [0.52, 0.80] | 0.70 [0.54, 0.83] |
| **Operational 3-class accuracy** (safe / phone use / other) | **0.86** [0.72, 0.94] | **0.84** [0.69, 0.92] |
| Phone-use recall (any hand, n=12) | 1.00 | 1.00 |
| Left/right hand swaps | 5 | 5 |
| Mean self-reported confidence, correct / wrong | 0.97 / 0.96 | 0.97 / 0.97 |
| Latency p50 / p95 | 1.4 s / 2.0 s | 0.9 s / 1.3 s |

Findings:
- **Hand laterality is the largest error type.** In error analysis of v1, left/right swaps were 5 of the
  12 errors in the 10-class task. Prompt v2 describes the camera geometry explicitly. It did *not* fix the swaps:
  the model shifted to answering "right" by default. A prompt is not the right tool for this weakness.
- **The label space should follow the decision, not the dataset.** Which hand holds the phone carries no
  risk information. With an operational taxonomy, every phone-use image is detected and accuracy rises
  to 0.84–0.86. The 10 dataset classes stay available for analysis.
- **Self-reported confidence is uninformative.** It is about 0.97 whether the answer is right or wrong, so it
  cannot route uncertain cases to human review. A real routing signal would need token log-probabilities,
  self-consistency across samples, or a second model.
- v1 and v2 do not differ significantly at this sample size. v2 is the default because of its precision and
  specificity, which matter most for alert fatigue.

<img src="results/figures/confusion_v2.png" width="520">

### 2. Video: per-frame classification vs. native video

The 18 s single-driver clip runs safe → texting → safe → phone call → safe, rendered from distinct photos
of one training driver.

| Method | Per-second accuracy | Event recall / precision | Calls | Input tokens |
|---|---|---|---|---|
| A: per-frame @ 1 fps | 1.00 | 1.00 / 1.00 | 18 | 24,408 |
| A + smoothing (majority w=3, min 2 s) | 1.00 | 1.00 / 1.00 | 18 | 24,408 |
| B: native video, one request | 0.94 | 1.00 / 1.00 | 1 | **1,408** |

Native video is **about 17× cheaper per second** (78 vs. 1,356 input tokens) and gets the same events,
with slightly loose boundaries. Per-frame classification gives exact timestamps and per-frame caching.
This clip contains classes the model handles well, so smoothing had no flicker to remove here; on noisier
footage it suppresses single-frame false positives at the cost of up to one second of onset delay.

<img src="results/figures/video_timeline.png" width="700">

### 3. Fusion

**Event-level fusion.** 2,000 simulated 6 s telematics windows cover normal driving, harsh brakes
including mild ones above the threshold, potholes and speed bumps. Each window's **vision score is
resampled from the real VLM outputs** above, conditioned on the driver's true state, so fusion inherits
the VLM's measured error profile. The target is a distracted driver *and* a harsh brake (11.7% of events).
Scores are out-of-fold (5-fold CV).

| Detector | Precision | Recall | False alerts / 1k events |
|---|---|---|---|
| Vision only | 0.24 | 0.81 | 296 |
| Telematics only (< −0.4 g) | 0.26 | 0.82 | 280 |
| AND rule | 0.47 | 0.69 | 91 |
| OR rule | 0.19 | 0.95 | 486 |
| Logistic fusion, threshold 0.5 | 0.62 | 0.95 | 68 |
| **Logistic fusion at precision ≥ 0.80** | **0.80** | **0.78** | **22** |

At the operating point chosen for alert budget, learned fusion produces **4× fewer false alerts than the
AND rule while catching more near-misses**. It uses jerk and deceleration duration, which separate brakes
from road impulses, instead of a fixed threshold.

<img src="results/figures/fusion_pr_curve.png" width="460">

**Timeline fusion.** The VLM timeline from section 2 is joined with a 10 Hz telematics stream recorded on
a device clock 4 s ahead of the camera clock. After alignment, brakes are verified by speed loss, and any
brake during a distraction or ≤ 2 s after it counts as a near-miss.

| Time (s) | Fused event | Priority |
|---|---|---|
| 2–6 | distraction, no incident (a pothole in this window was rejected as a jolt) | low |
| 4.0, 7.5 | road jolt (pothole, speed bump) | none |
| 9–13 | **distracted near-miss** | high |
| 15.9 | harsh brake, driver attentive | medium |

A clock-error sweep shows attribution stays correct for errors from **−0.5 s to +4.0 s**, and the failure
is asymmetric. If the device clock lags, an attentive driver's brake moves into the preceding distraction
window and the driver is **wrongly blamed**. If the device clock leads, the near-miss falls outside the
reaction window and is **missed**. Clock sync is therefore a fairness issue as well as an accuracy issue.

<img src="results/figures/fused_timeline.png" width="700">

### 4. Cost: why the telematics trigger matters

These figures use measured input tokens per second of footage and assume 8 h of driving per day,
20 telematics triggers per day and a 10 s clip per trigger.

| Strategy | Input tokens / vehicle / day |
|---|---|
| Continuous, per-frame images @ 1 fps | 39.1 M |
| Continuous, native video | 2.25 M |
| **Telematics-triggered 10 s clips, native video** | **15.6 k** |

Triggered analysis needs about 2,500× fewer tokens than continuous per-frame inference. It also keeps
video upload and analysis limited to moments that matter, which affects bandwidth and drivers' acceptance
of cabin cameras.

## Engineering notes

- **Leakage-safe splits.** Photos of one driver are near-duplicates, so train, val and test are split by
  driver ([data.py](src/ddvlm/data.py)).
- **Structured output.** Pydantic schemas with an `Enum` label space are enforced by the API and
  re-validated client-side. `is_distracted` is derived from the label rather than asked for, so the model
  can't give inconsistent answers.
- **Reproducible, cheap API use.** Responses are cached on disk under a hash of model, prompt, schema and
  media bytes, so changing a prompt invalidates exactly the affected entries. The client also does rate
  limiting, retries with backoff on retryable errors, and fails fast when the daily quota runs out
  ([vlm.py](src/ddvlm/vlm.py)). The whole study used 93 API calls.
- **Honest small-n evaluation.** Every rate is reported with a Wilson interval and its denominator, plus
  a majority-class baseline, a confusion matrix and the error list with the model's stated evidence.

## Limitations

- **Telematics is simulated.** No public dataset pairs cabin video with synchronised IMU data. The fusion
  results show the method and the relative ordering of detectors; the absolute numbers are not field
  performance.
- **The video is synthetic.** It is stitched from still photos, so there is no motion blur, lighting
  change or occlusion. Real cabin footage would need its own evaluation.
- **The evaluation sets are small** (37 images, 4 test drivers) by design. The intervals above quantify
  this uncertainty.
- **State Farm is a staged dataset.** Real deployments also need night-time and infrared imagery, other
  camera mounts, and privacy controls.

**Next steps:** few-shot reference images for laterality; log-probability or self-consistency confidence
for human-review routing; validation on real paired video and telematics; calibrating the fusion model's
probabilities before threshold selection.

## Reproduce

```bash
pip install -e ".[dev]"
cp .env.example .env                       # add GEMINI_API_KEY

# 1. Data: download the State Farm dataset from Kaggle (competition rules apply, so images are not committed)
python scripts/prepare_data.py --src /path/to/state-farm-distracted-driver-detection

# 2. Evaluation (cached; re-runs are free)
python scripts/eval_images.py              # 74 calls: 37 images x 2 prompts
python scripts/eval_video.py               # 19 calls
python scripts/eval_fusion.py              # offline, uses saved VLM outputs

pytest                                     # offline unit tests
```

`results/` holds every prediction, metric and figure quoted above, so the analysis can be reviewed
without an API key or the dataset.

## Layout

```
src/ddvlm/
  config.py       label space, operational taxonomy, paths
  data.py         driver-disjoint subset + evaluation sampling
  vlm.py          Gemini client: schemas, prompts, cache, retries, rate limiting
  metrics.py      binary / multiclass reports with Wilson intervals, selective accuracy
  video.py        clip synthesis, frame sampling, smoothing, segments, event-level metrics
  telematics.py   signal simulation, features, brake verification
  fusion.py       event simulation, learned fusion, threshold policy, timeline fusion
  plots.py
scripts/          prepare_data, eval_images, eval_video, eval_fusion
tests/            temporal logic, brake verification, fusion rules
results/          predictions, metrics (JSON), figures
```
