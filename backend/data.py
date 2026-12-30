"""Person-level split, preprocessing shared by training/evaluation/inference, and the Dataset.

    python data.py        # writes splits.csv and splits_dropped.csv
"""
import csv
import io
import random
import re
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageEnhance, ImageFilter
from torch.utils.data import Dataset

ROOT = Path(__file__).resolve().parent
PROCESSED = ROOT / "processed"
SPLITS_CSV = ROOT / "splits.csv"
DROPPED_CSV = ROOT / "splits_dropped.csv"
LABELS = {"Celeb-real": 0, "Celeb-fake": 1}
TEST_IDS = frozenset(range(39, 49))  # id39-id48
VAL_IDS = frozenset(range(49, 59))  # id49-id58

IMAGE_SIZE = 224
MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


# ---------- split ----------
def person_ids(video):
    """'id1_id16_0002' -> (1, 16); 'id1_0002' -> (1,)."""
    if not re.fullmatch(r"id\d+(_id\d+)?_\d+", video):
        raise ValueError(f"Unexpected video name: {video}")
    return tuple(int(i) for i in re.findall(r"id(\d+)", video))


def split_of_person(pid):
    return "test" if pid in TEST_IDS else "val" if pid in VAL_IDS else "train"


def split_of_video(video):
    """Split name, or None when the video's people belong to different splits."""
    splits = {split_of_person(p) for p in person_ids(video)}
    return splits.pop() if len(splits) == 1 else None


def make_splits(processed=PROCESSED):
    kept, dropped = [], []
    for cls, label in LABELS.items():
        for d in sorted(p for p in (processed / cls).iterdir() if p.is_dir()):
            split = split_of_video(d.name)
            row = {"video": d.name, "label": label,
                   "ids": " ".join(f"id{i}" for i in person_ids(d.name)), "split": split}
            (kept if split else dropped).append(row)
    return kept, dropped


def write_csv(path, rows, fields=("video", "label", "ids", "split")):
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)


def load_split(split, limit_per_class=None):
    """[(video, label)] for one split; limit_per_class takes a seeded subset for smoke tests."""
    with open(SPLITS_CSV, newline="") as f:
        rows = [(r["video"], int(r["label"])) for r in csv.DictReader(f) if r["split"] == split]
    if limit_per_class:
        rng = random.Random(0)
        rows = [v for lab in (0, 1)
                for v in rng.sample([r for r in rows if r[1] == lab], limit_per_class)]
    return rows


def frame_paths(video, label):
    cls = "Celeb-fake" if label else "Celeb-real"
    return sorted((PROCESSED / cls / video).glob("*.jpg"),
                  key=lambda p: int(p.stem.split("_")[-1]))


# ---------- preprocessing (one definition, used everywhere) ----------
def to_tensor(img):
    """RGB PIL face crop -> normalised CHW float tensor."""
    img = img.convert("RGB")
    if img.size != (IMAGE_SIZE, IMAGE_SIZE):
        img = img.resize((IMAGE_SIZE, IMAGE_SIZE), Image.BILINEAR)
    x = (np.asarray(img, dtype=np.float32) / 255.0 - MEAN) / STD
    return torch.from_numpy(x.transpose(2, 0, 1).copy())


def augment(img):
    """Mild, training only."""
    if random.random() < 0.5:
        img = img.transpose(Image.FLIP_LEFT_RIGHT)
    if random.random() < 0.3:
        img = ImageEnhance.Brightness(img).enhance(random.uniform(0.85, 1.15))
    if random.random() < 0.2:
        img = img.filter(ImageFilter.GaussianBlur(random.uniform(0.1, 1.0)))
    if random.random() < 0.3:
        buf = io.BytesIO()
        img.save(buf, "JPEG", quality=random.randint(60, 95))
        img = Image.open(buf).convert("RGB")
    return img


class FrameDataset(Dataset):
    """Yields (tensor, label, video_index). Keeps the small JPEG files in memory."""

    def __init__(self, videos, train=False):
        self.videos = videos
        self.train = train
        self.items = [(p, lab, i) for i, (v, lab) in enumerate(videos) for p in frame_paths(v, lab)]
        self.jpegs = [p.read_bytes() for p, _, _ in self.items]

    def __len__(self):
        return len(self.items)

    def __getitem__(self, idx):
        _, label, vid = self.items[idx]
        img = Image.open(io.BytesIO(self.jpegs[idx])).convert("RGB")
        if self.train:
            img = augment(img)
        return to_tensor(img), float(label), vid


def seed_worker(_):
    seed = torch.initial_seed() % 2**32
    random.seed(seed)
    np.random.seed(seed)


if __name__ == "__main__":
    kept, dropped = make_splits()
    write_csv(SPLITS_CSV, kept)
    write_csv(DROPPED_CSV, dropped)
    counts = Counter((r["split"], "fake" if r["label"] else "real") for r in kept)
    for s in ("train", "val", "test"):
        print(f"{s:5s} real={counts[s, 'real']:4d} fake={counts[s, 'fake']:4d}")
    print(f"dropped (people in different splits): {len(dropped)}")
