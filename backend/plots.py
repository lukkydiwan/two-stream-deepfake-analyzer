"""Draw every figure from files in results/. No number is typed in here.

    python plots.py
"""
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import roc_curve

from data import ROOT
from model import MODES

RES, OUT = ROOT / "results", ROOT / "plots"
COLORS = {"rgb": "#257de0", "srm": "#f47230", "both": "#00b894"}
INK, MUTED, GRID = "#191919", "#666666", "#e6e6e6"
plt.rcParams.update({
    "font.size": 10, "text.color": INK, "axes.labelcolor": MUTED, "axes.edgecolor": GRID,
    "xtick.color": MUTED, "ytick.color": MUTED, "axes.spines.top": False, "axes.spines.right": False,
    "axes.titlesize": 11, "axes.titleweight": "bold", "axes.titlelocation": "left",
    "legend.frameon": False, "savefig.dpi": 160, "savefig.bbox": "tight"})


def save(fig, name):
    fig.savefig(OUT / name)
    plt.close(fig)


def grid(ax, axis="both"):
    ax.grid(axis=axis, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def videos(mode):
    return pd.read_csv(RES / f"test_eval_videos_{mode}.csv")


def training_curves(results):
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.4))
    for m in MODES:
        h = pd.read_csv(RES / f"history_{m}.csv")
        best = h[h.epoch == results["modes"][m]["best_epoch"]]
        axes[0].plot(h.epoch, h.train_loss, color=COLORS[m], lw=2, label=m)
        axes[1].plot(h.epoch, h.val_video_auc, color=COLORS[m], lw=2, label=m)
        axes[1].plot(best.epoch, best.val_video_auc, "o", color=COLORS[m], ms=9, mec="white", mew=2)
    axes[0].set(title="Training loss (epoch mean)", xlabel="Epoch", ylim=(0, None))
    axes[1].set(title="Validation video AUC (dot = saved epoch)", xlabel="Epoch")
    for ax in axes:
        grid(ax, "y")
    axes[0].legend()
    save(fig, "training_curves.png")


def auc_intervals(results):
    fig, ax = plt.subplots(figsize=(7, 2.2))
    for i, m in enumerate(MODES):
        auc, (lo, hi) = results["modes"][m]["video"]["auc"], results["modes"][m]["video_ci95"]["auc"]
        ax.plot([lo, hi], [i, i], color=COLORS[m], lw=2)
        ax.plot(auc, i, "o", color=COLORS[m], ms=9, mec="white", mew=2)
        ax.annotate(f"{auc:.3f}  ({lo:.3f}-{hi:.3f})", (1.002, i), va="center", annotation_clip=False)
    ax.set_yticks(range(len(MODES)), MODES)
    ax.invert_yaxis()
    ax.set_xlim(right=1.0)
    ax.margins(y=0.3)
    ax.set(title=f"Test video AUC with 95% interval ({results['n_videos']} videos)", xlabel="AUC (axis does not start at 0)")
    grid(ax, "x")
    save(fig, "test_auc.png")


def roc():
    fig, ax = plt.subplots(figsize=(4.6, 4.2))
    for m in MODES:
        v = videos(m)
        fpr, tpr, _ = roc_curve(v.label, v.prob_fake, drop_intermediate=False)
        ax.step(fpr, tpr, where="post", color=COLORS[m], lw=2, label=m)
    ax.plot([0, 1], [0, 1], color="#b0b0b0", lw=1, ls="--", label="chance")
    ax.set(title="Test ROC, by video", xlabel="Real videos wrongly called fake", ylabel="Fake videos caught",
           xlim=(-0.01, 1), ylim=(0, 1.01))
    grid(ax)
    ax.legend(loc="lower right")
    save(fig, "roc.png")


def confusion(results):
    fig, axes = plt.subplots(1, 3, figsize=(9, 3))
    for ax, m in zip(axes, MODES):
        c = results["modes"][m]["confusion"]
        cm = np.array([[c["tn"], c["fp"]], [c["fn"], c["tp"]]])
        ax.imshow(cm / cm.sum(1, keepdims=True), cmap=matplotlib.colors.LinearSegmentedColormap.from_list(
            "blue", ["#ffffff", "#257de0"]), vmin=0, vmax=1)
        for (r, k), n in np.ndenumerate(cm):
            ax.text(k, r, n, ha="center", va="center", fontsize=15, color="white" if r == k else INK)
        ax.set_xticks([0, 1], ["real", "fake"])
        ax.set_yticks([0, 1], ["real", "fake"])
        ax.set(title=m, xlabel="Predicted")
        ax.tick_params(length=0)
        for s in ax.spines.values():
            s.set_visible(False)
    axes[0].set_ylabel("Actual")
    save(fig, "confusion.png")


def score_spread(results):
    fig, axes = plt.subplots(1, 3, figsize=(9, 3.2), sharey=True)
    rng = np.random.default_rng(0)
    for ax, m in zip(axes, MODES):
        v, thr = videos(m), results["modes"][m]["threshold"]
        ax.scatter(v.label + rng.uniform(-0.25, 0.25, len(v)), v.prob_fake, s=26, color=COLORS[m],
                   alpha=0.6, edgecolor="white", linewidth=0.6)
        ax.axhline(thr, color=INK, lw=1, ls="--")
        ax.text(0.5, thr + 0.02, f"threshold {thr:.2f}", ha="center", fontsize=9, color=MUTED)
        ax.set_xticks([0, 1], ["real videos", "fake videos"])
        ax.set(title=m, xlim=(-0.5, 1.5), ylim=(-0.02, 1.02))
        grid(ax, "y")
    axes[0].set_ylabel("Fake probability")
    save(fig, "score_spread.png")


def face_swap_check():
    s = json.loads((RES / "check_swap.json").read_text())
    kinds = {"real": "real clip", "fake_scene_real_face": "fake scene,\nreal face",
             "real_scene_fake_face": "real scene,\nfake face", "fake": "fake clip"}
    fig, axes = plt.subplots(1, 3, figsize=(10, 2.8), sharey=True)
    for ax, m in zip(axes, MODES):
        vals = [s["modes"][m]["mean_fake_probability"][k] for k in kinds]
        ax.barh(range(4), vals, height=0.6, color=COLORS[m])
        for i, val in enumerate(vals):
            ax.text(val + 0.02, i, f"{val:.2f}", va="center")
        ax.set_yticks(range(4), kinds.values())
        ax.set(title=m, xlim=(0, 1.1), xlabel="Mean fake probability")
        ax.tick_params(length=0)
        grid(ax, "x")
    axes[0].invert_yaxis()
    save(fig, "face_swap_check.png")


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    results = json.loads((RES / "results.json").read_text())
    training_curves(results)
    auc_intervals(results)
    roc()
    confusion(results)
    score_spread(results)
    face_swap_check()
    print("\n".join(sorted(p.name for p in OUT.glob("*.png"))))
