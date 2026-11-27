import numpy as np
import pandas as pd

from ddvlm.fusion import fuse_timeline, threshold_at_precision
from ddvlm.telematics import detect_brakes, simulate_stream


def test_brake_verification_separates_brakes_from_jolts():
    rng = np.random.default_rng(0)
    df = simulate_stream(20, [("pothole", 5.0), ("harsh_brake", 14.0)], rng)
    brakes = detect_brakes(df)
    by_type = dict(zip(brakes.type, brakes.time_s))
    assert set(by_type) == {"jolt", "harsh_brake"}
    assert abs(by_type["jolt"] - 5.0) < 0.5 and abs(by_type["harsh_brake"] - 14.0) < 1.5


def test_fuse_timeline_priorities():
    brakes = pd.DataFrame([{"time_s": 7.0, "min_accel_g": -0.6, "speed_drop_kmh": 20, "type": "harsh_brake"},
                           {"time_s": 3.0, "min_accel_g": -0.5, "speed_drop_kmh": 0, "type": "jolt"},
                           {"time_s": 30.0, "min_accel_g": -0.6, "speed_drop_kmh": 20, "type": "harsh_brake"}])
    fused = fuse_timeline([(2, 6), (15, 18)], brakes, after_s=2)
    assert fused.event.tolist() == ["distracted_near_miss", "road_jolt", "distraction_no_incident",
                                    "harsh_brake_attentive"]


def test_threshold_at_precision():
    y = np.array([0, 0, 1, 0, 1, 1])
    s = np.array([0.1, 0.2, 0.3, 0.4, 0.8, 0.9])
    assert threshold_at_precision(y, s, 1.0) == 0.8
