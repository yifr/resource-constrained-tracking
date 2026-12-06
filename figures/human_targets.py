"""
Human target figures from Yang, Bill, Drugowitsch & Gershman (2021), redrawn from
the raw trials (data/yang2021/*.json, exported from their repo).

  Exp 1: confusion matrix, P(choice | true structure), pooled over 12 participants.
  Exp 2: P(choose H) vs morph level glo = lambda_G^2 / (lambda_G^2 + lambda_C^2),
         mean over participants +- s.e.m.

Usage: python3 figures/human_targets.py   -> output/figs/human_exp1_confusion.png, human_exp2_psychometric.png
Also writes output/human_targets.json with the numbers, for overlaying model results.
"""
import json
import os
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "output" / "figs"
OUT.mkdir(parents=True, exist_ok=True)

STRUCTS = ["I", "G", "C", "H"]
NAMES = {"I": "independent", "G": "global", "C": "clustered", "H": "hierarchical"}
MORPH = ["0.00", "0.20", "0.35", "0.55", "0.75"]
BLUE = "#257de0"
INK, INK2 = "#191919", "#666666"
SEQ = LinearSegmentedColormap.from_list(
    "seq", ["#ffffff", "#cce3fd", "#84b9f3", "#338ced", "#1b64be", "#0e3d7e"])

plt.rcParams.update({"font.size": 11, "axes.edgecolor": INK2, "axes.labelcolor": INK,
                     "xtick.color": INK2, "ytick.color": INK2, "text.color": INK})


def load(exp):
    with open(ROOT / "data" / "yang2021" / f"{exp}.json") as f:
        return json.load(f)


def exp1_confusion(rows):
    cm = np.zeros((4, 4))
    for r in rows:
        cm[STRUCTS.index(r["ground_truth"]), STRUCTS.index(r["choice"])] += 1
    return cm / cm.sum(axis=1, keepdims=True)


def exp2_curve(rows):
    pids = sorted({r["pid"] for r in rows})
    p = np.array([[np.mean([r["choice"] == "H" for r in rows if r["pid"] == pid and r["ground_truth"] == m])
                   for m in MORPH] for pid in pids])
    return p.mean(0), p.std(0, ddof=1) / np.sqrt(len(pids)), p


def plot_confusion(cm, path):
    fig, ax = plt.subplots(figsize=(4.4, 4.0))
    ax.imshow(cm, cmap=SEQ, vmin=0, vmax=1)
    for i in range(4):
        for j in range(4):
            ax.text(j, i, f"{cm[i, j]:.2f}", ha="center", va="center",
                    color="white" if cm[i, j] > 0.55 else INK, fontsize=10)
    ticks = [f"{s}\n{NAMES[s]}" for s in STRUCTS]
    ax.set_xticks(range(4), [s for s in STRUCTS])
    ax.set_yticks(range(4), [f"{NAMES[s]}  {s}" for s in STRUCTS])
    ax.set_xlabel("structure reported by participant")
    ax.set_ylabel("true structure of the scene")
    ax.tick_params(length=0)
    for s in ax.spines.values():
        s.set_visible(False)
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def plot_psychometric(mean, sem, per_pid, path):
    x = np.array([float(m) for m in MORPH])
    fig, ax = plt.subplots(figsize=(4.4, 3.4))
    for row in per_pid:
        ax.plot(x, row, color="#b6d5f8", lw=1, zorder=1)
    ax.errorbar(x, mean, yerr=sem, color=BLUE, lw=2, marker="o", ms=7, capsize=0, zorder=3,
                markeredgecolor="white", markeredgewidth=1.5)
    ax.text(x[-1] + 0.02, mean[-1], "mean of 12\nparticipants", color=INK, va="center", fontsize=9)
    ax.text(x[0] + 0.01, per_pid[:, 0].max() + 0.05, "individual participants", color=INK2, fontsize=9)
    ax.set_xlim(-0.03, 0.92)
    ax.set_ylim(0, 1)
    ax.set_xticks(x, ["0\n(pure C)", "0.20", "0.35", "0.55", "0.75\n(H of Exp. 1)"])
    ax.set_xlabel(r"global share of the shared motion, $\lambda_G^2/(\lambda_G^2+\lambda_C^2)$")
    ax.set_ylabel("P(reports hierarchical)")
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", color="#e5e5e5", lw=0.8)
    ax.set_axisbelow(True)
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


if __name__ == "__main__":
    cm = exp1_confusion(load("exp1"))
    mean, sem, per_pid = exp2_curve(load("exp2"))
    plot_confusion(cm, OUT / "human_exp1_confusion.png")
    plot_psychometric(mean, sem, per_pid, OUT / "human_exp2_psychometric.png")
    with open(ROOT / "output" / "human_targets.json", "w") as f:
        json.dump({"structures": STRUCTS, "exp1_confusion": cm.tolist(),
                   "morph": [float(m) for m in MORPH], "exp2_pH_mean": mean.tolist(),
                   "exp2_pH_sem": sem.tolist()}, f, indent=1)
    np.set_printoptions(precision=2, suppress=True)
    print("Exp 1 P(choice | truth), rows = truth I,G,C,H:\n", cm)
    print("Exp 2 P(H) by morph:", mean, "+-", sem)
