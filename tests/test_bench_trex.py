"""TRex output adapter (bench/adapters/trex)."""

from bench.adapters.trex import load_trex_tracks

_HEADER = "frame,X (cm),Y (cm),missing"


def _write(path, rows):
    path.write_text(_HEADER + "\n" + "\n".join(rows) + "\n", encoding="utf-8")


def test_loads_ids_from_filenames_and_positions(tmp_path):
    data = tmp_path / "data"
    data.mkdir()
    _write(data / "clip_id0.csv", ["0.00,100.0,50.0,0.00", "1.00,104.0,51.0,0.00"])
    _write(data / "clip_id7.csv", ["0.00,900.0,500.0,0.00"])
    tracks = load_trex_tracks(data, "clip")
    assert (0, 0, 100.0, 50.0) in tracks
    assert (1, 0, 104.0, 51.0) in tracks
    assert (0, 7, 900.0, 500.0) in tracks
    assert len(tracks) == 3


def test_drops_missing_rows(tmp_path):
    data = tmp_path / "data"
    data.mkdir()
    _write(data / "clip_id1.csv",
           ["0.00,10.0,10.0,0.00", "1.00,12.0,11.0,1.00", "2.00,14.0,12.0,0.00"])
    tracks = load_trex_tracks(data, "clip")
    frames = sorted(f for f, _, _, _ in tracks)
    assert frames == [0, 2]                      # frame 1 (missing) dropped


def test_video_stem_filter(tmp_path):
    data = tmp_path / "data"
    data.mkdir()
    _write(data / "clipA_id0.csv", ["0.00,1.0,1.0,0.00"])
    _write(data / "clipB_id0.csv", ["0.00,2.0,2.0,0.00"])
    assert len(load_trex_tracks(data, "clipA")) == 1
    assert len(load_trex_tracks(data)) == 2       # no filter -> both
