"""Evaluate all three final checkpoints once on the test split.

    python evaluate.py                       # thresholds from val, then the single test run
    python evaluate.py --smoke N             # plumbing check on validation videos only
"""
import argparse
import csv
import json

import numpy as np
import torch
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, confusion_matrix,
                             f1_score, precision_score, recall_score, roc_auc_score)
from torch.utils.data import DataLoader

from data import ROOT, FrameDataset, load_split
from model import MODES, load_checkpoint
from train import predict, video_means

N_BOOT = 2000


def choose_threshold(y, p):
    """Threshold with the best balanced accuracy, midway between neighbouring scores."""
    s = np.unique(p)
    cands = np.concatenate([[0.5], (s[1:] + s[:-1]) / 2])  # 0.5 wins ties
    return float(cands[np.argmax([balanced_accuracy_score(y, p >= t) for t in cands])])


def metrics(y, p, thr):
    pred = (p >= thr).astype(int)
    return {
        "auc": roc_auc_score(y, p),
        "accuracy": accuracy_score(y, pred),
        "balanced_accuracy": balanced_accuracy_score(y, pred),
        "precision": precision_score(y, pred, zero_division=0),
        "recall": recall_score(y, pred, zero_division=0),
        "f1": f1_score(y, pred, zero_division=0),
    }


def bootstrap(y, fn, seed=0, n=N_BOOT):
    """95% percentile intervals from resampling videos. fn(index_array) -> dict of numbers."""
    rng, rows = np.random.default_rng(seed), []
    while len(rows) < n:
        idx = rng.integers(0, len(y), len(y))
        if y[idx].min() != y[idx].max():  # AUC needs both classes
            rows.append(fn(idx))
    return {k: [float(v) for v in np.percentile([r[k] for r in rows], [2.5, 97.5])] for k in rows[0]}


def run(model, videos, batch_size, workers, device):
    ds = FrameDataset(videos)
    probs, vids = predict(model, DataLoader(ds, batch_size, num_workers=workers, pin_memory=True), device)
    return ds, probs, vids, video_means(probs, vids, len(videos))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--smoke", type=int, default=0)
    args = ap.parse_args()
    base = ROOT / "smoke" if args.smoke else ROOT
    res = base / "results"
    out = res / "results.json"
    if out.exists() and not args.smoke:
        raise SystemExit(f"{out} exists. The test set is evaluated once; not running again.")
    for m in MODES:
        if not (res / f"train_{m}.json").exists():
            raise SystemExit(f"Training for '{m}' is not finished; refusing to evaluate.")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    eval_split = "val" if args.smoke else "test"
    val_videos = load_split("val", args.smoke or None)
    test_videos = load_split(eval_split, args.smoke or None)
    y_val = np.array([lab for _, lab in val_videos])
    y = np.array([lab for _, lab in test_videos])

    results = {"evaluated_split": eval_split, "n_videos": len(y), "n_real": int((y == 0).sum()),
               "n_fake": int((y == 1).sum()), "bootstrap_resamples": N_BOOT,
               "threshold_rule": "max balanced accuracy on validation videos", "modes": {}}
    video_probs = {}
    for m in MODES:
        model, ckpt = load_checkpoint(base / "checkpoints" / f"{m}.pt", device)
        _, _, _, p_val = run(model, val_videos, args.batch_size, args.workers, device)
        thr = choose_threshold(y_val, p_val)
        ds, fp, vids, p = run(model, test_videos, args.batch_size, args.workers, device)
        video_probs[m] = p
        tn, fpos, fn, tp = confusion_matrix(y, p >= thr, labels=[0, 1]).ravel()
        results["n_frames"] = len(ds)
        results["modes"][m] = {
            "threshold": thr, "best_epoch": ckpt["epoch"],
            "val_video_auc": float(roc_auc_score(y_val, p_val)),
            "video": {k: float(v) for k, v in metrics(y, p, thr).items()},
            "video_ci95": bootstrap(y, lambda i: metrics(y[i], p[i], thr)),
            "confusion": {"tn": int(tn), "fp": int(fpos), "fn": int(fn), "tp": int(tp)},
            "frame_auc": float(roc_auc_score([lab for _, lab, _ in ds.items], fp)),
        }
        for name, vs, ps in ((f"val_videos_{m}", val_videos, p_val), (f"{eval_split}_eval_videos_{m}", test_videos, p)):
            with open(res / f"{name}.csv", "w", newline="") as f:
                w = csv.writer(f)
                w.writerow(["video", "label", "prob_fake"])
                w.writerows([v, lab, f"{q:.6f}"] for (v, lab), q in zip(vs, ps))
        with open(res / f"{eval_split}_eval_frames_{m}.csv", "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["video", "frame", "label", "prob_fake"])
            w.writerows([test_videos[i][0], path.name, lab, f"{q:.6f}"]
                        for (path, lab, i), q in zip(ds.items, fp))
    a = video_probs
    diffs = {f"both_minus_{m}": float(roc_auc_score(y, a["both"]) - roc_auc_score(y, a[m])) for m in ("rgb", "srm")}
    ci = bootstrap(y, lambda i: {f"both_minus_{m}": roc_auc_score(y[i], a["both"][i]) - roc_auc_score(y[i], a[m][i])
                                 for m in ("rgb", "srm")})
    results["auc_difference"] = {k: {"value": v, "ci95": ci[k]} for k, v in diffs.items()}
    out.write_text(json.dumps(results, indent=2))
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
