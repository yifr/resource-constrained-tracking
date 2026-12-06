"""
Further model-vs-human checks, none of which refits the model.

  confidence:   P(participant reports high confidence) vs the model's probability for the
                structure the participant reported (trials binned into deciles).
  consistency:  each scene was shown twice to each participant. Human: fraction of repeats
                with the same report. Model: sum_k p_k^2 (same scene -> same probabilities).
  lambda sweep: Exp 2 P(reports H) vs morph level at several prices per group, with the
                temperature held at its fitted value. Shows the price moving the boundary.

Usage: python3 scripts/extra_figures.py [variant=innovation_gls]
"""
import json
import sys
from collections import defaultdict
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from human_targets import BLUE, INK, INK2, STRUCTS  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
FIGS = ROOT / "output" / "figs"
NSHARED = {"I": 0, "G": 1, "C": 1, "H": 2}
SEQ_STEPS = ["#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"]   # ordinal blue ramp


def style(ax):
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", color="#e5e5e5", lw=0.8)
    ax.set_axisbelow(True)


def softmax_rows(F, lam, temp, classes):
    U = -(F + lam * np.array([NSHARED[c] for c in classes])) / temp
    U -= U.max(axis=1, keepdims=True)
    P = np.exp(U)
    return P / P.sum(axis=1, keepdims=True)


def main(variant):
    d = ROOT / "output" / "model" / variant
    pred = json.load(open(d / "predictions.json"))
    fit = json.load(open(d / "fit.json"))
    exp1 = json.load(open(ROOT / "data" / "yang2021" / "exp1.json"))
    P1 = np.array(pred["exp1_trial_probs"])
    choice = np.array([STRUCTS.index(r["choice"]) for r in exp1])
    high = np.array([r["confidence"] == "high" for r in exp1])

    # ---- confidence
    p_rep = P1[np.arange(len(exp1)), choice]
    edges = np.quantile(p_rep, np.linspace(0, 1, 11))
    b = np.clip(np.digitize(p_rep, edges[1:-1]), 0, 9)
    x = np.array([p_rep[b == k].mean() for k in range(10)])
    y = np.array([high[b == k].mean() for k in range(10)])
    se = np.array([np.sqrt(y[k] * (1 - y[k]) / (b == k).sum()) for k in range(10)])
    r = np.corrcoef(p_rep, high)[0, 1]
    fig, ax = plt.subplots(figsize=(4.4, 3.4))
    ax.errorbar(x, y, yerr=se, color=BLUE, lw=2, marker="o", ms=7, markeredgecolor="white",
                markeredgewidth=1.5)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_xlabel("model P(structure the participant reported)")
    ax.set_ylabel("P(participant reports high confidence)")
    ax.text(0.03, 0.93, "each point: one tenth of the 2400 trials", color=INK2, fontsize=8.5,
            transform=ax.transAxes)
    style(ax)
    fig.tight_layout()
    fig.savefig(FIGS / f"{variant}_confidence.png", dpi=200)
    plt.close(fig)
    print(f"confidence: trial-level corr(model P(reported), high) = {r:.3f}; "
          f"deciles go from {y[0]:.2f} to {y[-1]:.2f}")

    # ---- consistency on repeated scenes
    reps = defaultdict(list)
    for i, row in enumerate(exp1):
        reps[(row["pid"], row["seed"])].append(i)
    pairs = [v for v in reps.values() if len(v) == 2]
    human = np.mean([exp1[a]["choice"] == exp1[b_]["choice"] for a, b_ in pairs])
    model = np.mean([np.sum(P1[a] * P1[b_]) for a, b_ in pairs])
    print(f"consistency on {len(pairs)} repeated scenes: human {human:.3f}, model {model:.3f}")

    # ---- lambda sweep on Exp 2
    c2 = json.load(open(d / "exp2_costs.json"))
    F2 = np.array([[row["cost"]["C"], row["cost"]["H"]] for row in c2])
    truth = np.array([row["truth"] for row in c2])
    morphs = sorted(set(truth))
    xm = np.array([float(m) for m in morphs])
    human2 = json.load(open(ROOT / "output" / "human_targets.json"))
    lam_fit = fit["lambda"]
    lams = [0.0, lam_fit / 2, lam_fit, 1.5 * lam_fit, 2 * lam_fit, 3 * lam_fit]
    fig, ax = plt.subplots(figsize=(4.8, 3.5))
    for lam, col in zip(lams, SEQ_STEPS):
        pH = softmax_rows(F2, lam, fit["temp"], ["C", "H"])[:, 1]
        ax.plot(xm, [pH[truth == m].mean() for m in morphs], color=col, lw=2,
                ls="-" if lam == lam_fit else "--")
        ax.text(xm[-1] + 0.02, pH[truth == morphs[-1]].mean(),
                f"λ = {lam:.2f}" + (" (fit)" if lam == lam_fit else ""), color=INK, va="center", fontsize=8.5)
    ax.plot(xm, human2["exp2_pH_mean"], color=INK, lw=0, marker="o", ms=6, zorder=5)
    ax.plot([0.02], [0.93], color=INK, lw=0, marker="o", ms=6)
    ax.text(0.05, 0.93, "participants", color=INK, fontsize=8.5, va="center")
    ax.plot([0.02, 0.07], [0.85, 0.85], color=INK2, lw=1.5, ls="--")
    ax.text(0.09, 0.85, "model at price λ per group", color=INK, fontsize=8.5, va="center")
    ax.set_xlim(-0.03, 1.0)
    ax.set_ylim(0, 1.0)
    ax.set_xticks(xm, ["0\n(pure C)", "0.20", "0.35", "0.55", "0.75"])
    ax.set_xlabel(r"global share of the shared motion, $\lambda_G^2/(\lambda_G^2+\lambda_C^2)$")
    ax.set_ylabel("P(reports hierarchical)")
    style(ax)
    fig.tight_layout()
    fig.savefig(FIGS / f"{variant}_lambda_sweep.png", dpi=200)
    plt.close(fig)
    print("wrote confidence and lambda-sweep figures to", FIGS)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "innovation_gls")
