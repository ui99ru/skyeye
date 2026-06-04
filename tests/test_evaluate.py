"""Detection evaluation matching (branch C, P2)."""

from skyeye.datasets.evaluate import aggregate, iou, match_frame


def test_iou_identical_disjoint_half():
    assert iou((0, 0, 10, 10), (0, 0, 10, 10)) == 1.0
    assert iou((0, 0, 10, 10), (100, 100, 10, 10)) == 0.0
    # 50% horizontal overlap: inter=50, union=150 -> 1/3
    assert abs(iou((0, 0, 10, 10), (5, 0, 10, 10)) - (50 / 150)) < 1e-9


def test_match_frame_tp_fp_fn():
    gts = [(0, 0, 10, 10), (100, 100, 10, 10)]
    preds = [(0, 0, 10, 10), (50, 50, 10, 10)]   # one hit, one stray
    tp, fp, fn, ious = match_frame(gts, preds, iou_thr=0.5)
    assert (tp, fp, fn) == (1, 1, 1)
    assert ious == [1.0]


def test_match_frame_below_threshold_is_miss():
    tp, fp, fn, _ = match_frame([(0, 0, 10, 10)], [(8, 0, 10, 10)], iou_thr=0.5)
    assert (tp, fp, fn) == (0, 1, 1)             # IoU ~0.18 < 0.5


def test_match_frame_greedy_one_to_one():
    # two preds over one gt -> one TP, one FP
    tp, fp, fn, _ = match_frame([(0, 0, 10, 10)], [(0, 0, 10, 10), (1, 1, 10, 10)])
    assert (tp, fp, fn) == (1, 1, 0)


def test_aggregate_micro_average():
    a = {"frames": 5, "tp": 3, "fp": 1, "fn": 2, "mean_iou": 0.8}
    b = {"frames": 5, "tp": 1, "fp": 3, "fn": 0, "mean_iou": 0.6}
    agg = aggregate([a, b])
    assert agg["tp"] == 4 and agg["fp"] == 4 and agg["fn"] == 2
    assert agg["clips"] == 2 and agg["frames"] == 10
    assert abs(agg["precision"] - 0.5) < 1e-9   # 4/(4+4)
