"""Dataset label adapters -> internal LabelBox (branch C, P1)."""

from skyeye.datasets.adapters import from_anti_uav, from_drone_vs_bird, from_nps
from skyeye.datasets.schema import LabelBox, read_labels, write_labels


def test_anti_uav_uses_exist_flag_and_xywh():
    seq = {"exist": [1, 0, 1], "gt_rect": [[10, 10, 20, 30], [0, 0, 0, 0], [5, 5, 8, 8]]}
    boxes = from_anti_uav(seq)
    assert len(boxes) == 2                       # frame 1 dropped (exist=0)
    assert (boxes[0].frame, boxes[0].x, boxes[0].w, boxes[0].h) == (0, 10.0, 20.0, 30.0)
    assert boxes[1].frame == 2


def test_nps_xyxy_to_xywh_and_zero_based():
    text = ("time_layer: 1 detections: (10, 20, 30, 50), \n"
            "time_layer: 2 detections: (12, 22, 32, 52), ")
    boxes = from_nps(text)
    assert boxes[0].frame == 0                    # 1-based -> 0-based
    assert (boxes[0].x, boxes[0].y, boxes[0].w, boxes[0].h) == (10.0, 20.0, 20.0, 30.0)
    assert boxes[1].frame == 1


def test_nps_multiple_detections_per_frame():
    boxes = from_nps("time_layer: 5 detections: (0, 0, 10, 10), (20, 20, 30, 35), ")
    assert len(boxes) == 2
    assert {b.track_id for b in boxes} == {0, 1}
    assert all(b.frame == 4 for b in boxes)


def test_drone_vs_bird_with_and_without_class():
    with_cls = from_drone_vs_bird("5 1 100 200 30 40 drone")
    assert len(with_cls) == 1
    assert with_cls[0].frame == 5 and with_cls[0].cls == "drone"
    assert (with_cls[0].x, with_cls[0].w) == (100.0, 30.0)

    no_cls = from_drone_vs_bird("7 1 10 10 5 5")
    assert len(no_cls) == 1 and no_cls[0].cls == "drone"

    two = from_drone_vs_bird("3 2 10 10 5 5 drone 20 20 6 6 bird")
    assert len(two) == 2 and {b.cls for b in two} == {"drone", "bird"}
    assert {b.track_id for b in two} == {0, 1}


def test_drone_vs_bird_skips_malformed_lines():
    assert from_drone_vs_bird("# comment\n\nheader line") == []


def test_label_roundtrip(tmp_path):
    boxes = [LabelBox(0, 1.0, 2.0, 3.0, 4.0, "drone", 0),
             LabelBox(1, 5.5, 6.5, 7.0, 8.0, "bird", 2)]
    p = write_labels(tmp_path / "clip.labels.csv", boxes)
    back = read_labels(p)
    assert back == boxes
