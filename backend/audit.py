"""Audit the face crops and source videos. Read-only: never changes the dataset.

Writes results/audit_frames.csv, results/audit_videos.csv and results/audit.json.
"""
import argparse
import hashlib
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from PIL import Image

ROOT = Path(__file__).resolve().parent
CLASSES = {"Celeb-real": 0, "Celeb-fake": 1}


def inspect_image(args):
    path, video, label = args
    row = {"path": path, "video": video, "label": label, "error": ""}
    try:
        raw = Path(path).read_bytes()
        row["bytes"] = len(raw)
        row["md5"] = hashlib.md5(raw).hexdigest()
        with Image.open(path) as im:
            im.load()  # full decode, so truncated files fail here
            row["width"], row["height"], row["mode"] = im.width, im.height, im.mode
            tables = im.quantization
            row["quant_sum"] = int(sum(sum(t) for t in tables.values()))
            gray = np.asarray(im.convert("L"))
        row["laplacian_var"] = float(cv2.Laplacian(gray, cv2.CV_64F).var())
        row["brightness"] = float(gray.mean())
        row["contrast"] = float(gray.std())
    except Exception as e:  # recorded, not hidden
        row["error"] = f"{type(e).__name__}: {e}"
    return row


def inspect_video(args):
    path, video, label = args
    cap = cv2.VideoCapture(path)
    row = {
        "video": video, "label": label, "opened": cap.isOpened(),
        "width": int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
        "height": int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
        "fps": round(cap.get(cv2.CAP_PROP_FPS), 2),
        "n_frames": int(cap.get(cv2.CAP_PROP_FRAME_COUNT)),
    }
    cap.release()
    size = Path(path).stat().st_size
    if row["n_frames"] > 0 and row["fps"] > 0:
        row["kbps"] = size * 8 / 1000 / (row["n_frames"] / row["fps"])
    return row


def single_feature_auc(df, col):
    """How well one trivial statistic separates the classes (0.5 = no shortcut)."""
    from sklearn.metrics import roc_auc_score
    d = df[[col, "label"]].dropna()
    return round(float(roc_auc_score(d["label"], d[col])), 4)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()
    out = ROOT / "results"
    out.mkdir(exist_ok=True)

    img_jobs, vid_jobs, folders = [], [], []
    for cls, label in CLASSES.items():
        for d in sorted((ROOT / "processed" / cls).iterdir()):
            if not d.is_dir():
                continue
            files = sorted(d.glob("*.jpg"))
            other = [f.name for f in d.iterdir() if f.suffix.lower() != ".jpg"]
            src = ROOT / "raw_videos" / cls / f"{d.name}.mp4"
            folders.append({"video": d.name, "label": label, "frames": len(files),
                            "other_files": len(other), "has_source": src.exists()})
            img_jobs += [(str(f), d.name, label) for f in files]
            if src.exists():
                vid_jobs.append((str(src), d.name, label))

    with ProcessPoolExecutor(args.workers) as ex:
        frames = pd.DataFrame(ex.map(inspect_image, img_jobs, chunksize=200))
        videos = pd.DataFrame(ex.map(inspect_video, vid_jobs, chunksize=20))
    folders = pd.DataFrame(folders)
    ok = frames[frames["error"] == ""]
    per_video = ok.groupby(["video", "label"], as_index=False)[
        ["bytes", "laplacian_var", "brightness", "contrast"]].mean()
    videos = videos.merge(folders, on=["video", "label"], how="outer")
    videos["pixels"] = videos["width"] * videos["height"]

    dup = ok[ok.duplicated("md5", keep=False)]
    cross = dup.groupby("md5")["video"].nunique()
    report = {
        "videos": folders.groupby("label").size().to_dict(),
        "frames": folders.groupby("label")["frames"].sum().to_dict(),
        "empty_folders": folders.loc[folders["frames"] == 0, "video"].tolist(),
        "frames_per_video": {int(k): v.value_counts().sort_index().to_dict()
                             for k, v in folders.groupby("label")["frames"]},
        "corrupt_images": frames.loc[frames["error"] != "", ["path", "error"]].to_dict("records"),
        "non_jpg_files": int(folders["other_files"].sum()),
        "image_sizes": {int(k): (v["width"].astype(str) + "x" + v["height"].astype(str)).value_counts().to_dict()
                        for k, v in ok.groupby("label")},
        "jpeg_quant_sums": {int(k): v["quant_sum"].value_counts().to_dict() for k, v in ok.groupby("label")},
        "exact_duplicate_frames": len(dup),
        "duplicate_groups_across_videos": int((cross > 1).sum()),
        "frame_means": ok.groupby("label")[["bytes", "laplacian_var", "brightness", "contrast"]].mean().round(2).to_dict("index"),
        "source_resolutions": {int(k): (v["width"].astype("Int64").astype(str) + "x" + v["height"].astype("Int64").astype(str)).value_counts().head(8).to_dict()
                               for k, v in videos.groupby("label")},
        "source_medians": videos.groupby("label")[["n_frames", "fps", "kbps", "pixels"]].median().round(1).to_dict("index"),
        "shortcut_auc_per_video": {
            **{f"crop_{c}": single_feature_auc(per_video, c) for c in ["bytes", "laplacian_var", "brightness", "contrast"]},
            **{f"source_{c}": single_feature_auc(videos, c) for c in ["n_frames", "fps", "kbps", "pixels"]},
            "crop_frames_per_video": single_feature_auc(videos, "frames"),
        },
    }
    frames.to_csv(out / "audit_frames.csv", index=False)
    videos.to_csv(out / "audit_videos.csv", index=False)
    (out / "audit.json").write_text(json.dumps(report, indent=2, default=int))
    print(json.dumps(report, indent=2, default=int))


if __name__ == "__main__":
    main()
