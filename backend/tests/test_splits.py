import csv
import re
import sys
from collections import defaultdict
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import data


@pytest.fixture(scope="module")
def rows():
    with open(data.SPLITS_CSV, newline="") as f:
        return list(csv.DictReader(f))


def test_no_video_in_two_splits(rows):
    videos = [r["video"] for r in rows]
    assert len(videos) == len(set(videos))


def test_no_person_in_two_splits(rows):
    # IDs are re-read from the folder name, not trusted from the ids column.
    seen = defaultdict(set)
    for r in rows:
        ids = re.findall(r"id\d+", r["video"])
        assert ids == r["ids"].split()
        assert len(ids) == (2 if r["label"] == "1" else 1)
        for i in ids:
            seen[i].add(r["split"])
    assert not {i: s for i, s in seen.items() if len(s) > 1}


def test_people_are_in_the_requested_ranges(rows):
    for r in rows:
        for n in (int(i[2:]) for i in r["ids"].split()):
            expected = "test" if 39 <= n <= 48 else "val" if 49 <= n <= 58 else "train"
            assert r["split"] == expected


def test_every_split_has_both_classes(rows):
    assert {(r["split"], r["label"]) for r in rows} == {
        (s, c) for s in ("train", "val", "test") for c in "01"}


@pytest.mark.parametrize("video,split", [
    ("id39_id48_0001", "test"), ("id49_id58_0001", "val"), ("id1_id2_0001", "train"),
    ("id38_id39_0001", None), ("id48_id49_0001", None), ("id58_id59_0001", None),
    ("id39_0001", "test"), ("id59_0001", "train")])
def test_crossing_fakes_are_dropped(video, split):
    assert data.split_of_video(video) == split


@pytest.mark.skipif(not data.PROCESSED.exists(), reason="dataset not present")
def test_csv_matches_dataset(rows):
    kept, dropped = data.make_splits()
    assert [r["video"] for r in rows] == [r["video"] for r in kept]
    assert len(kept) + len(dropped) == sum(
        1 for c in data.LABELS for p in (data.PROCESSED / c).iterdir() if p.is_dir())


@pytest.mark.skipif(not data.PROCESSED.exists(), reason="dataset not present")
def test_no_identical_image_in_two_splits(rows):
    import hashlib
    seen = defaultdict(set)
    for r in rows:
        for p in data.frame_paths(r["video"], int(r["label"])):
            seen[hashlib.md5(p.read_bytes()).hexdigest()].add(r["split"])
    assert not [h for h, s in seen.items() if len(s) > 1]
