"""
Compare one observer's Boids groupings (tools/boids_label.py) with the model.

    python3 tools/boids_label_analysis.py data/boids_labels/<name>.jsonl

For each labeled scene, at the same moment:
  - the model's groups at each price lambda (output/boids/<run>.json, stored percepts);
  - a proximity baseline: birds chained by neighbors closer than a radius rho
    (single linkage), for a range of rho;
  - "one group": everything together.
Agreement = adjusted Rand index (ARI): 1 = the same partition, 0 = chance level. A
labeled timeline (keyframes) is compared with the model at every evidence window inside
the clip and averaged; older single-moment labels are compared at that moment. When a
scene has several interpretations, agreement is that of the best-matching one, for the
model and the baselines alike; counts use the first interpretation.

Also fits the price to the observer's number of groups with the choice rule used for the
three-dot task: P(K) proportional to exp(-(D(K) + lambda K) / T), K = 1..8, where D(K) is
the best mismatch with at most K groups (stored per window).

Writes output/figs/boids_human_agreement.png and output/analysis/boids_labels_<name>.json.
"""
import json
import os
import warnings
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from scipy.sparse.csgraph import connected_components  # noqa: E402
from scipy.spatial.distance import cdist  # noqa: E402
from sklearn.metrics import adjusted_rand_score  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "figures"))
from human_targets import INK2  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
RUNS = ROOT / "output" / os.environ.get("BOIDS_DIR", "boids")
FIG = ROOT / "output" / "figs"
warnings.filterwarnings("ignore", module="sklearn")
RHOS = [1.0, 1.5, 2.0, 3.0, 4.0, 6.0]


def labels_from_groups(groups, N):
    lab = np.zeros(N, int)
    for g, members in enumerate(groups):
        lab[np.array(members) - 1] = g
    return lab


def main(path):
    path = Path(path)
    recs = [json.loads(line) for line in open(path)]
    cache, rows = {}, []
    for r in recs:
        if r["run"] not in cache:
            d = json.load(open(RUNS / f"{r['run']}.json"))
            N = len(d["label"])
            cache = {r["run"]: (d, np.array(d["P"]).reshape(-1, 2, N).transpose(0, 2, 1))}
        d, P = cache[r["run"]]
        N = P.shape[1]
        # Each interpretation -> list of (window, human partition) to compare.
        #   v1 (groups at the scene's window) / v2 (groups + t_label): one moment.
        #   v3 (keyframes): every model window inside the clip; the grouping in force at a
        #   window is the latest keyframe at or before it (one group before the first).
        if "interpretations" not in r:
            interps = [{"pairs": [(r["t"], r["groups"])]}]
        else:
            interps = []
            for it in r["interpretations"]:
                if "keyframes" not in it:
                    interps.append({"pairs": [(it["t_label"], it["groups"])]})
                    continue
                ks = it["keyframes"]
                pairs = []
                for w in d["windows"]:
                    if r["clip"][0] - 1e-6 <= w["t"] <= r["clip"][1] + 1e-6:
                        before = [k for k in ks if k["t"] <= w["t"] + 1e-6]
                        pairs.append((w["t"], before[-1]["groups"] if before else [list(range(1, N + 1))]))
                interps.append({"pairs": pairs})
        per = []
        for it in interps:
            qs = []
            for t_h, groups in it["pairs"]:
                w = min(d["windows"], key=lambda w: abs(w["t"] - t_h))
                f = int(round(w["t"] / d["dt"]))
                human = labels_from_groups(groups, N)
                model = [np.array(pc["finest"]) for pc in w["percepts"]]
                prox = [connected_components(cdist(P[f], P[f]) < rho)[1] for rho in RHOS]
                qs.append({"t": w["t"], "K_human": len(groups),
                           "K_model": [len(pc["groups"]) for pc in w["percepts"]],
                           "ari_model": [adjusted_rand_score(human, m) for m in model],
                           "ari_prox": [adjusted_rand_score(human, p) for p in prox],
                           "K_prox": [int(p.max()) + 1 for p in prox],
                           "ari_one": adjusted_rand_score(human, np.zeros(N, int)), "D": w["D"]})
            # an interpretation's score = its average over the moments compared; its count and
            # D for the price fit come from the moment closest to the scene's window
            mid = min(qs, key=lambda q: abs(q["t"] - r["t"]))
            per.append({**mid, "ari_model": list(np.mean([q["ari_model"] for q in qs], 0)),
                        "ari_prox": list(np.mean([q["ari_prox"] for q in qs], 0)),
                        "ari_one": float(np.mean([q["ari_one"] for q in qs])), "moments": qs})
        # scene summary: the first interpretation for counts; the best-matching one for agreement
        row = dict(per[0])
        row.update({"run": r["run"], "n_interp": len(per),
                    "ari_model": list(np.max([q["ari_model"] for q in per], 0)),
                    "ari_prox": list(np.max([q["ari_prox"] for q in per], 0)),
                    "ari_one": max(q["ari_one"] for q in per), "interps": per})
        rows.append(row)
    lams = d["lambdas"]
    n = len(rows)
    am = np.array([r["ari_model"] for r in rows]).mean(0)
    ap = np.array([r["ari_prox"] for r in rows]).mean(0)
    a1 = np.mean([r["ari_one"] for r in rows])
    kh = np.array([r["K_human"] for r in rows])
    km = np.array([r["K_model"] for r in rows])
    print(f"{sum(r['n_interp'] for r in rows)} interpretations of {n} scenes "
          f"({np.mean([r['n_interp'] > 1 for r in rows]):.2f} of scenes with more than one)")
    print(f"{n} scenes; you saw 1 group in {np.mean(kh == 1):.2f}, mean {kh.mean():.2f} groups")
    print("model ARI by lambda: " + "  ".join(f"{l:g}:{a:.2f}" for l, a in zip(lams, am)))
    print("same count by lambda: " + "  ".join(f"{l:g}:{np.mean(km[:, k] == kh):.2f}" for k, l in enumerate(lams)))
    print("proximity ARI by radius: " + "  ".join(f"{r:g}:{a:.2f}" for r, a in zip(RHOS, ap)))
    print(f"one-group ARI: {a1:.2f}")

    # fit price (and temperature) to the observer's counts
    D = np.array([r["D"] for r in rows])                      # n x 8
    Ks = np.arange(1, D.shape[1] + 1)
    kc = np.minimum(kh, Ks[-1]) - 1
    best = (-np.inf, None, None)
    for lam in np.exp(np.linspace(np.log(0.5), np.log(256), 120)):
        for T in np.exp(np.linspace(np.log(0.05), np.log(200), 120)):
            U = -(D + lam * Ks) / T
            U -= U.max(1, keepdims=True)
            lp = U - np.log(np.exp(U).sum(1, keepdims=True))
            v = lp[np.arange(n), kc].sum()
            if v > best[0]:
                best = (v, lam, T)
    chance = n * np.log(1 / len(Ks))
    print(f"count fit: lambda = {best[1]:.1f}, T = {best[2]:.2f}, loglik {best[0]:.1f} (uniform {chance:.1f})")

    out = ROOT / "output" / "analysis" / f"boids_labels_{path.stem}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    json.dump({"rows": rows, "lambdas": lams, "rhos": RHOS, "fit_lambda": best[1], "fit_T": best[2],
               "fit_loglik": best[0], "chance": chance}, open(out, "w"))

    fig, axes = plt.subplots(1, 2, figsize=(9.6, 3.7), sharey=True,
                             gridspec_kw={"width_ratios": [1.2, 1]})
    se = lambda a: np.array(a).std(0) / np.sqrt(len(a))  # noqa: E731
    x = np.arange(len(lams))
    axes[0].errorbar(x, am, yerr=se([r["ari_model"] for r in rows]), color="#257de0", lw=2, marker="o",
                     ms=6, markeredgecolor="white", capsize=0)
    axes[0].axhline(a1, color=INK2, lw=1, ls="--")
    axes[0].text(x[-1], a1 + 0.02, "everything is one group", ha="right", color=INK2, fontsize=8.5)
    axes[0].set_xticks(x, [f"{l:g}" for l in lams])
    axes[0].set_xlabel("model: price per group, λ")
    axes[0].set_ylabel("agreement with the observer\n(adjusted Rand index, mean ± s.e.)")
    xr = np.arange(len(RHOS))
    axes[1].errorbar(xr, ap, yerr=se([r["ari_prox"] for r in rows]), color="#f47230", lw=2, marker="s",
                     ms=6, markeredgecolor="white", capsize=0)
    axes[1].axhline(a1, color=INK2, lw=1, ls="--")
    axes[1].set_xticks(xr, [f"{r:g}" for r in RHOS])
    axes[1].set_xlabel("baseline: birds closer than this are\nchained into one group (world units)")
    for ax in axes:
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", color="#e5e5e5", lw=0.8)
        ax.set_ylim(-0.05, 1.02)
    fig.tight_layout()
    FIG.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG / "boids_human_agreement.png", dpi=180)
    plt.close(fig)
    print("wrote", FIG / "boids_human_agreement.png", "and", out)


if __name__ == "__main__":
    main(sys.argv[1])
