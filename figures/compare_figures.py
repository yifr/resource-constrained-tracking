"""
Model vs. human figures.

  <name>_exp1_confusion.png   human and model P(reported | true structure), side by side
  <name>_exp2_psychometric.png  P(reports hierarchical) vs morph level, human +- s.e.m.
                                and model (Exp 2 is a prediction: no parameters refit)

Usage: python3 figures/compare_figures.py output/model/<variant>/predictions.json [name]
Needs output/human_targets.json (from figures/human_targets.py).
"""
import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from human_targets import BLUE, INK, INK2, NAMES, SEQ, STRUCTS  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "output" / "figs"
ORANGE = "#f47230"   # second categorical slot: model


def confusion_panel(ax, cm, label, show_y):
    ax.imshow(cm, cmap=SEQ, vmin=0, vmax=1)
    for i in range(4):
        for j in range(4):
            ax.text(j, i, f"{cm[i, j]:.2f}", ha="center", va="center",
                    color="white" if cm[i, j] > 0.55 else INK, fontsize=10)
    ax.set_xticks(range(4), STRUCTS)
    ax.set_yticks(range(4), [f"{NAMES[s]}  {s}" for s in STRUCTS] if show_y else [""] * 4)
    ax.set_xlabel(f"structure reported by {label}")
    if show_y:
        ax.set_ylabel("true structure of the scene")
    ax.tick_params(length=0)
    for s in ax.spines.values():
        s.set_visible(False)


def main(pred_path, name):
    human = json.load(open(ROOT / "output" / "human_targets.json"))
    model = json.load(open(pred_path))
    hc, mc = np.array(human["exp1_confusion"]), np.array(model["exp1_confusion"])

    fig, axes = plt.subplots(1, 2, figsize=(8.2, 3.9))
    confusion_panel(axes[0], hc, "participants", True)
    confusion_panel(axes[1], mc, "model", False)
    fig.tight_layout()
    fig.savefig(OUT / f"{name}_exp1_confusion.png", dpi=200)
    plt.close(fig)

    x = np.array(human["morph"])
    fig, ax = plt.subplots(figsize=(4.6, 3.4))
    ax.errorbar(x, human["exp2_pH_mean"], yerr=human["exp2_pH_sem"], color=BLUE, lw=2, marker="o",
                ms=7, markeredgecolor="white", markeredgewidth=1.5, zorder=3)
    ax.plot(x, model["exp2_pH"], color=ORANGE, lw=2, marker="s", ms=7, ls="--",
            markeredgecolor="white", markeredgewidth=1.5, zorder=4)
    yh, ym = human["exp2_pH_mean"][-1], model["exp2_pH"][-1]
    gap = 0.11   # keep the two direct labels from overlapping
    if abs(yh - ym) < gap:
        mid, sign = (yh + ym) / 2, 1 if yh >= ym else -1
        yh, ym = mid + sign * gap / 2, mid - sign * gap / 2
    ax.text(x[-1] + 0.025, yh, "participants", color=INK, va="center", fontsize=9)
    ax.text(x[-1] + 0.025, ym, "model\n(predicted)", color=INK, va="center", fontsize=9)
    ax.set_xlim(-0.03, 0.95)
    ax.set_ylim(0, 1)
    ax.set_xticks(x, ["0\n(pure C)", "0.20", "0.35", "0.55", "0.75\n(H of Exp. 1)"])
    ax.set_xlabel("fraction of the pair's shared motion\nthat the third dot also gets")
    ax.set_ylabel("P(reports hierarchical)")
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", color="#e5e5e5", lw=0.8)
    ax.set_axisbelow(True)
    fig.tight_layout()
    fig.savefig(OUT / f"{name}_exp2_psychometric.png", dpi=200)
    plt.close(fig)
    print("wrote", OUT / f"{name}_exp1_confusion.png", "and", OUT / f"{name}_exp2_psychometric.png")


if __name__ == "__main__":
    p = Path(sys.argv[1])
    main(p, sys.argv[2] if len(sys.argv) > 2 else p.parent.name)
