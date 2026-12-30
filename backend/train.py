"""Train one mode. Never reads the test split.

    python train.py --mode both
"""
import argparse
import csv
import json
import random
import time

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import roc_auc_score
from torch.utils.data import DataLoader

from data import ROOT, FrameDataset, load_split, seed_worker
from inference import score_batch
from model import MODES, DeepfakeNet


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def predict(model, loader, device):
    """Frame probabilities and video indices, in dataset order."""
    model.eval()
    probs, vids = [], []
    for x, _, v in loader:
        probs.append(score_batch(model, x.to(device, non_blocking=True)))
        vids.append(v.numpy())
    return np.concatenate(probs), np.concatenate(vids)


def video_means(probs, vids, n):
    return np.bincount(vids, weights=probs, minlength=n) / np.bincount(vids, minlength=n)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=MODES, required=True)
    ap.add_argument("--epochs", type=int, default=12)
    ap.add_argument("--patience", type=int, default=4)
    ap.add_argument("--batch-size", type=int, default=24)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--weight-decay", type=float, default=1e-4)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--smoke", type=int, default=0, metavar="N",
                    help="use only N videos per class and write to smoke/")
    args = ap.parse_args()
    if not torch.cuda.is_available():
        raise SystemExit("CUDA is not available; refusing to train on CPU.")
    device = "cuda"
    set_seed(args.seed)

    base = ROOT / "smoke" if args.smoke else ROOT
    ckpt_dir, res_dir = base / "checkpoints", base / "results"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    res_dir.mkdir(parents=True, exist_ok=True)

    train_videos = load_split("train", args.smoke or None)
    val_videos = load_split("val", args.smoke or None)
    train_ds, val_ds = FrameDataset(train_videos, train=True), FrameDataset(val_videos)
    kw = dict(num_workers=args.workers, pin_memory=True, persistent_workers=args.workers > 0)
    train_loader = DataLoader(train_ds, args.batch_size, shuffle=True, drop_last=True,
                              worker_init_fn=seed_worker,
                              generator=torch.Generator().manual_seed(args.seed), **kw)
    val_loader = DataLoader(val_ds, args.batch_size * 2, **kw)

    model = DeepfakeNet(args.mode).to(device)
    n_fake = sum(lab for _, lab, _ in train_ds.items)
    pos_weight = (len(train_ds) - n_fake) / n_fake  # training data only
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=torch.tensor(pos_weight, device=device))
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scaler = torch.amp.GradScaler("cuda")
    val_labels = np.array([lab for _, lab in val_videos])
    frame_labels = np.array([lab for _, lab, _ in val_ds.items])
    print(f"mode={args.mode} train={len(train_videos)} videos/{len(train_ds)} frames "
          f"val={len(val_videos)}/{len(val_ds)} pos_weight={pos_weight:.4f}", flush=True)

    best, bad, history = -1.0, 0, []
    for epoch in range(1, args.epochs + 1):
        torch.cuda.reset_peak_memory_stats()
        model.train()
        t0, total, seen = time.time(), 0.0, 0
        for x, y, _ in train_loader:
            x, y = x.to(device, non_blocking=True), y.float().to(device, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.float16):
                loss = loss_fn(model(x), y)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            total += loss.item() * len(y)
            seen += len(y)
        train_s = time.time() - t0
        probs, vids = predict(model, val_loader, device)
        vid_probs = video_means(probs, vids, len(val_videos))
        row = {
            "epoch": epoch, "train_loss": total / seen,
            "val_video_auc": roc_auc_score(val_labels, vid_probs),
            "val_frame_auc": roc_auc_score(frame_labels, probs),
            "train_seconds": round(train_s, 1), "epoch_seconds": round(time.time() - t0, 1),
            "peak_vram_mb": round(torch.cuda.max_memory_reserved() / 2**20),
        }
        history.append(row)
        with open(res_dir / f"history_{args.mode}.csv", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=row)
            w.writeheader()
            w.writerows(history)
        print(json.dumps(row), flush=True)
        if row["val_video_auc"] > best:
            best, bad = row["val_video_auc"], 0
            torch.save({"mode": args.mode, "state_dict": model.state_dict(), "epoch": epoch,
                        "val_video_auc": float(best), "args": vars(args)},
                       ckpt_dir / f"{args.mode}.pt")
        else:
            bad += 1
            if bad >= args.patience:
                print("early stop", flush=True)
                break
    (res_dir / f"train_{args.mode}.json").write_text(json.dumps(
        {"finished": True, "best_val_video_auc": float(best), "pos_weight": pos_weight,
         "epochs_run": len(history), "args": vars(args)}, indent=2))


if __name__ == "__main__":
    main()
