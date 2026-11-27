import numpy as np

from ddvlm.video import event_metrics, segments_to_flags, smooth, to_segments


def test_smooth_removes_single_frame_flicker():
    flags = [0, 0, 1, 0, 0, 1, 1, 0, 1, 1, 1]
    assert smooth(flags).tolist() == [0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1]


def test_segments_roundtrip_and_min_length():
    flags = np.array([0, 1, 1, 1, 0, 1, 0, 0, 1, 1], bool)
    assert to_segments(flags) == [(1, 4), (5, 6), (8, 10)]
    assert to_segments(flags, min_len=2) == [(1, 4), (8, 10)]
    assert segments_to_flags(to_segments(flags), len(flags)).tolist() == flags.tolist()


def test_event_metrics_matches_by_iou_and_reports_onset_delay():
    m = event_metrics([(2, 6), (9, 13)], [(3, 6), (15, 17)])
    assert m["event_recall"] == 0.5 and m["event_precision"] == 0.5
    assert m["mean_onset_delay_s"] == 1.0
