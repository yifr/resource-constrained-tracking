"""
Figures for the optimization analysis (from scripts/boids_analysis.jl,
scripts/structure_fl_analysis.jl and the sigma-sensitivity runs of boids_observer.jl).

    python3 scripts/analysis_figures.py

Writes to docs/tutorial/media/:
  yang_surface.png     Exp 1 log-likelihood over the price per group and the supergroup discount r
  yang_pricemap.png    which structure is optimal at each (price, r), for the average scene
                       of each true structure
  yang_robustness.png  how far the price can move before each trial's percept flips, vs the
                       person's agreement with the model, confidence and response time
  boids_phase.png      optimal number of groups over time and price, two runs
  boids_duals.png      flock snapshots, birds colored by their dual price alpha_i
  boids_dual_trace.png dual price of a startled bird vs the other birds, over time
  boids_threshold.png  per splinter: size vs the highest price at which it is still seen,
                       for three position weightings
and prints the numbers quoted in the tutorial.
"""
import json
import os
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.colors import BoundaryNorm, ListedColormap  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from human_targets import INK, INK2  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
A = ROOT / "output" / "analysis"
OUT = ROOT / "docs" / "tutorial" / "media"
CLS_COL = {"I": "#c9c9c9", "G": "#257de0", "C": "#f47230", "H": "#00b894"}
CLS_NAME = {"I": "independent", "G": "global", "C": "clustered", "H": "hierarchical"}


def style(ax):
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", color="#e5e5e5", lw=0.8)
    ax.set_axisbelow(True)


def positions(d):
    N = len(d["label"])
    return np.array(d["P"]).reshape(-1, 2, N).transpose(0, 2, 1)


# ---------------------------------------------------------------- Yang
def yang_surface():
    s = json.load(open(A / "yang_surface.json"))
    LL, L, R, fit = np.array(s["loglik"]), np.array(s["lambda"]), np.array(s["r"]), s["fit"]   # lambda x r
    best = LL.max()
    fig, ax = plt.subplots(figsize=(5.6, 3.9))
    dl, dr = L[1] - L[0], R[1] - R[0]
    im = ax.imshow(np.clip(LL - best, -200, 0).T, origin="lower", aspect="auto", cmap="viridis", vmin=-200, vmax=0,
                   extent=[L[0] - dl / 2, L[-1] + dl / 2, R[0] - dr / 2, R[-1] + dr / 2])
    cs = ax.contour(L, R, (LL - best).T, levels=[-20], colors="white", linewidths=1.2)
    ax.clabel(cs, fmt={-20: "−20"}, fontsize=8)
    ax.plot(fit["lambda"], fit["r"], "o", ms=10, mfc="none", mec="white", mew=2)
    ax.set_xlabel("price per group, λ")
    ax.set_ylabel("discount on supergroup mismatch, r")
    cb = fig.colorbar(im, ax=ax, pad=0.02)
    cb.set_label("Exp 1 log-likelihood − best")
    fig.tight_layout()
    fig.savefig(OUT / "yang_surface.png", dpi=180)
    plt.close(fig)
    near = (LL - best) > -20
    print(f"yang surface: best {best:.1f}; within 20: lambda {L[near.any(1)].min():.2f}-{L[near.any(1)].max():.2f}, "
          f"r {R[near.any(0)].min():.2f}-{R[near.any(0)].max():.2f}; at r=1: {LL[:, np.argmin(abs(R - 1))].max() - best:.0f}; "
          f"lambda=0: {LL[0].max() - best:.0f}")


def yang_pricemap():
    p = json.load(open(A / "yang_pricemap.json"))
    L, R, fit, classes = np.array(p["lambda"]), np.array(p["r"]), p["fit"], p["classes"]
    cmap = ListedColormap([CLS_COL[c] for c in classes])
    fig, axes = plt.subplots(1, 4, figsize=(11.5, 3.2), sharey=True)
    for ax, s in zip(axes, classes):
        M = np.array([[classes.index(c) for c in row] for row in p["maps"][s]])   # lambda x r
        ax.imshow(M.T, origin="lower", extent=[L[0], L[-1], R[0], R[-1]], cmap=cmap,
                  vmin=-0.5, vmax=3.5, aspect="auto", interpolation="nearest")
        ax.plot(fit["lambda"], fit["r"], "o", ms=9, mfc="white", mec=INK, mew=1.5)
        ax.text(0.04, 0.96, f"average {CLS_NAME[s]} scene", transform=ax.transAxes, va="top",
                fontsize=10, color=INK, bbox=dict(fc="white", ec="none", alpha=0.8, pad=2))
        ax.set_xlabel("price per group, λ")
        k = np.argmin(abs(R - fit["r"]))
        hs = L[M[:, k] == classes.index("H")]
        print(f"pricemap {s}: at fitted r, " + " ".join(f"{c} {np.mean(M[:, k] == classes.index(c)):.2f}" for c in classes)
              + (f"; H for lambda {hs.min():.2f}-{hs.max():.2f}" if len(hs) else ""))
    axes[0].set_ylabel("discount on supergroup\nmismatch, r")
    handles = [plt.Rectangle((0, 0), 1, 1, color=CLS_COL[c]) for c in classes]
    handles.append(plt.Line2D([], [], marker="o", ls="", mfc="white", mec=INK, ms=8))
    fig.legend(handles, [f"{c} {CLS_NAME[c]} is optimal" for c in classes] + ["fitted parameters"],
               loc="lower center", ncol=5, frameon=False, fontsize=9)
    fig.tight_layout(rect=[0, 0.1, 1, 1])
    fig.savefig(OUT / "yang_pricemap.png", dpi=180)
    plt.close(fig)


def yang_robustness():
    d = json.load(open(A / "yang_robustness.json"))
    T, lam = d["trials"], d["lambda"]
    m = np.array([min(lam - t["lo"], t["hi"] - lam) for t in T])
    hi = np.array([t["conf"] == "high" for t in T], float)
    rt = np.array([t["rt"] for t in T])
    agree = np.array([t["model"] == t["choice"] for t in T], float)
    q = np.quantile(m, np.linspace(0, 1, 6))
    b = np.clip(np.searchsorted(q, m, side="right") - 1, 0, 4)
    med = np.array([np.median(m[b == k]) for k in range(5)])
    x = np.arange(1, 6)
    rng = np.random.default_rng(0)

    def boot(v, f):
        return np.percentile([f(rng.choice(v, len(v))) for _ in range(500)], [16, 84])
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.4))
    for ax, v, f, lab, col in [(axes[0], agree, np.mean, "P(person reports the\nmodel's percept)", "#257de0"),
                               (axes[1], hi, np.mean, "P(high confidence)", "#00b894"),
                               (axes[2], rt, np.median, "response time (s), median", "#f47230")]:
        y = np.array([f(v[b == k]) for k in range(5)])
        ci = np.array([boot(v[b == k], f) for k in range(5)])
        ax.errorbar(x, y, yerr=[y - ci[:, 0], ci[:, 1] - y], color=col, lw=2, marker="o", ms=6,
                    markeredgecolor="white", capsize=0)
        ax.set_xticks(x, ["border-\nline", "", "", "", "clear-\ncut"])
        ax.set_xlabel("how clear-cut the scene is for the model\n(trials in 5 equal groups)")
        ax.set_ylabel(lab)
        style(ax)
    fig.tight_layout()
    fig.savefig(OUT / "yang_robustness.png", dpi=180)
    plt.close(fig)
    print("robustness quintile medians (price distance to a flip):", med.round(3))


# ---------------------------------------------------------------- Boids
def formulations():
    rows = json.load(open(A / "boids_formulations.json"))
    print(f"formulations: {len(rows)} problems")
    for lam in sorted({r["lambda"] for r in rows}):
        rs = [r for r in rows if r["lambda"] == lam]
        g = lambda k: np.mean([(r["opt"] - r[k]) / r["opt"] for r in rs])  # noqa: E731
        print(f"  lambda {lam:g}: n={len(rs)} strong LP integral {np.mean([r['strong_integral'] for r in rs]):.3f}"
              f"  gap strong {g('lp_strong'):.4f} weak {g('lp_weak'):.3f}"
              f"  time ms strong {1000 * np.mean([r['t_milp_strong'] for r in rs]):.0f}"
              f" weak {1000 * np.mean([r['t_milp_weak'] for r in rs]):.0f}"
              f"  nodes strong {np.mean([r['nodes_strong'] for r in rs]):.1f} weak {np.mean([r['nodes_weak'] for r in rs]):.1f}"
              f"  agree {np.mean([r['milp_agree'] for r in rs]):.3f}")


def boids_phase():
    runs = json.load(open(A / "boids_phase.json"))
    kmax = 10
    cmap = plt.get_cmap("viridis_r", kmax)
    fig, axes = plt.subplots(1, len(runs), figsize=(10.5, 3.8), sharey=True)
    for ax, r in zip(axes, runs):
        t, lam, K = np.array(r["t"]), np.array(r["lambdas"]), np.array(r["K"])
        dt = t[1] - t[0]
        le = np.log2(lam)
        ledges = 2 ** np.r_[le[0] - (le[1] - le[0]) / 2, (le[1:] + le[:-1]) / 2, le[-1] + (le[1] - le[0]) / 2]
        im = ax.pcolormesh(np.r_[t - dt / 2, t[-1] + dt / 2], ledges, np.minimum(K, kmax).T,
                           cmap=cmap, norm=BoundaryNorm(np.arange(0.5, kmax + 1.5), kmax), shading="flat")
        ax.set_yscale("log", base=2)
        ax.axvline(r["t_event"], color="white", lw=1.5, ls="--")
        ax.text(r["t_event"] + 0.15, lam[-2], "event", color="white", fontsize=9, va="top")
        ax.axhline(8, color="white", lw=0.8)
        ax.set_xlabel("time (s)")
        kind = "predator passes" if r["run"].startswith("predator") else "one bird startles"
        n_true = len(r["sizes"])
        ax.text(0.98, 0.04, f"{kind}; ends as {n_true} groups\n(sizes {', '.join(map(str, r['sizes']))})",
                transform=ax.transAxes, ha="right", fontsize=8.5, color="white")
    axes[0].set_ylabel("price per group, λ")
    cb = fig.colorbar(im, ax=axes, pad=0.015, ticks=range(1, kmax + 1))
    cb.set_label("optimal number of groups")
    cb.ax.set_yticklabels([str(k) for k in range(1, kmax)] + [f"≥{kmax}"])
    fig.savefig(OUT / "boids_phase.png", dpi=180, bbox_inches="tight")
    plt.close(fig)


def boids_duals():
    dv = json.load(open(A / "boids_duals.json"))
    run = json.load(open(ROOT / "output" / "boids" / f"{dv['run']}.json"))
    P, label, lam = positions(run), np.array(run["label"]), dv["lambda"]
    wins = dv["windows"]
    print(f"duals: LP integral in {sum(w['integral'] for w in wins)}/{len(wins)} windows; "
          f"max |LP - MILP| {max(abs(w['lp'] - w['milp']) for w in wins):.2e}")
    # snapshots
    pick = [2.0, 5.0, 8.0]
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.9))
    vmax = lam * 1.0
    for ax, tt in zip(axes, pick):
        w = min(wins, key=lambda w: abs(w["t"] - tt))
        f = int(round(w["t"] / run["dt"]))
        a = np.array(w["alpha"])
        sc = ax.scatter(P[f, :, 0], P[f, :, 1], c=a, cmap="magma_r", vmin=0, vmax=vmax, s=42,
                        edgecolors=INK2, linewidths=0.5)
        ax.set_aspect("equal")
        ax.set_xticks([])
        ax.set_yticks([])
        for s in ax.spines.values():
            s.set_color("#e5e5e5")
        c = P[f].mean(0)
        h = max(np.abs(P[f] - c).max() + 2, 9)
        ax.set_xlim(c[0] - h, c[0] + h)
        ax.set_ylim(c[1] - h, c[1] + h)
        ng = len(set(w["finest"]))
        ax.set_xlabel(f"t = {w['t']:.1f} s:  {ng} perceived group{'s' if ng > 1 else ''}", fontsize=10)
    cb = fig.colorbar(sc, ax=axes, pad=0.015, shrink=0.85)
    cb.set_label(f"dual price αᵢ (cost of explaining bird i)\nλ = {lam:g}")
    fig.savefig(OUT / "boids_duals.png", dpi=180, bbox_inches="tight")
    plt.close(fig)

    # trace: the startled bird's dual price vs everyone else's (startle run)
    dv = json.load(open(A / "boids_duals_startle.json"))
    run = json.load(open(ROOT / "output" / "boids" / f"{dv['run']}.json"))
    label, wins, lam = np.array(run["label"]), dv["windows"], dv["lambda"]
    lone = int(np.where(label != np.bincount(label).argmax())[0][0])
    t = np.array([w["t"] for w in wins])
    Aw = np.array([w["alpha"] for w in wins])
    own = np.array([np.sum(np.array(w["finest"]) == w["finest"][lone]) == 1 for w in wins])
    rest = np.delete(Aw, lone, axis=1)
    fig, ax = plt.subplots(figsize=(6.2, 3.7))
    dt = t[1] - t[0]
    for i in np.where(own)[0]:
        ax.axvspan(t[i] - dt / 2, t[i] + dt / 2, color="#f47230", alpha=0.10, lw=0)
    ax.fill_between(t, np.percentile(rest, 5, 1), np.percentile(rest, 95, 1), color="#257de0", alpha=0.18, lw=0)
    ax.plot(t, np.median(rest, 1), color="#257de0", lw=2)
    ax.plot(t, Aw[:, lone], "-o", color="#f47230", lw=2, ms=4, markeredgecolor="white")
    ax.axhline(lam, color=INK2, lw=1, ls="--")
    ax.axvline(run["t_event"], color=INK2, lw=1)
    ax.set_ylim(0, lam * 1.25)
    ax.text(t[-1] + 0.25, lam, "λ, the price\nof a group", color=INK2, fontsize=8.5, va="center")
    ax.text(t[-1] + 0.25, Aw[-1, lone], "startled bird", color=INK, fontsize=8.5, va="center")
    ax.text(t[-1] + 0.25, np.median(rest[-1]), "other 49 birds\n(median, 5–95%)", color=INK, fontsize=8.5, va="center")
    ax.text(run["t_event"] + 0.1, lam * 1.2, "startle", color=INK2, fontsize=8.5, va="top")
    first = t[own][0] if own.any() else None
    if first is not None:
        ax.text(first + 1.2, lam * 0.75, "shaded: the bird has\nits own perceived group", color="#b5521d",
                fontsize=8.5, va="top")
    ax.set_xlim(t[0] - 0.3, t[-1] + 2.6)
    ax.set_xlabel("time (s)")
    ax.set_ylabel("dual price αᵢ\n(cost of explaining bird i)")
    style(ax)
    fig.tight_layout()
    fig.savefig(OUT / "boids_dual_trace.png", dpi=180)
    plt.close(fig)
    print("startle duals: lone bird alpha " + " ".join(f"{a:.1f}" for a in Aw[:, lone]) +
          f"; own group in {own.sum()} windows; others max {rest.max():.2f}")


def hull_check():
    """How often is a group count K <= KMAX unreachable by any price (not on the lower convex
    hull of D(K))?"""
    import glob
    n, bad = 0, 0
    for f in glob.glob(str(ROOT / "output" / "boids" / "*.json")):
        for w in json.load(open(f))["windows"]:
            D = np.array(w["D"])
            K = np.arange(1, len(D) + 1)
            n += 1
            for k in range(1, len(D) - 1):        # interior points
                lo = max((D[k] - D[j]) / (j - k) for j in range(k + 1, len(D)))
                hi = min((D[i] - D[k]) / (k - i) for i in range(k))
                if lo > hi + 1e-9:
                    bad += 1
                    break
    print(f"hull: {bad}/{n} windows have a group count (2..{len(K) - 1}) that no price selects")


def critical_prices(dname):
    """Per splinter: size and the highest price on the grid at which the model still sees it
    break away (0 = never, inf = even at the highest price)."""
    import boids_figures
    from boids_figures import load_runs, splinter_table
    boids_figures.BOIDS = ROOT / "output" / dname
    rows, lams = splinter_table(load_runs())
    out = []
    for size, _, per, _ in rows:
        seen = [l for l, v in zip(lams, per) if v is not None]
        out.append((size, max(seen) if seen else 0.0))
    return np.array(out), lams


def boids_threshold():
    """One dot per splinter: size vs the highest price at which it is still seen. Three
    position weightings side by side."""
    dirs = [("boids_sigp1", 1), ("boids", 2), ("boids_sigp4", 4)]
    rng = np.random.default_rng(0)
    fig, axes = plt.subplots(1, 3, figsize=(10.8, 3.9), sharey=True)
    for ax, (dname, sp) in zip(axes, dirs):
        crit, lams = critical_prices(dname)
        levels = [0.0] + list(lams)
        ypos = {l: i for i, l in enumerate(levels)}
        y = np.array([ypos[c] for c in crit[:, 1]], float)
        x = crit[:, 0] * np.exp(rng.uniform(-0.12, 0.12, len(crit)))
        y = y + rng.uniform(-0.18, 0.18, len(y))
        col = ["#257de0" if s == 1 else "#f47230" if s < 10 else "#00b894" for s in crit[:, 0]]
        ax.scatter(x, y, c=col, s=26, alpha=0.8, edgecolors="white", linewidths=0.5)
        for lo, hi, xm in [(1, 1, 1), (2, 9, 4.2), (10, 49, 18)]:
            sel = (crit[:, 0] >= lo) & (crit[:, 0] <= hi)
            med = np.median([ypos[c] for c in crit[sel, 1]])
            ax.plot([xm / 1.5, xm * 1.5], [med, med], color=INK, lw=2.2)
        ax.set_xscale("log")
        ax.set_xticks([1, 2, 5, 10, 20], ["1", "2", "5", "10", "20"])
        ax.set_xlabel("splinter size (birds)")
        ax.text(0.97, 0.04, f"position scale σp = {sp}", transform=ax.transAxes, ha="right", fontsize=9,
                color=INK2)
        style(ax)
        ax.set_yticks(range(len(levels)), ["never"] + [f"{l:g}" for l in lams])
        print(f"threshold sigma_p={sp}: medians " + ", ".join(
            f"{n}: {np.median(crit[(crit[:,0]>=lo)&(crit[:,0]<=hi),1]):g}"
            for n, lo, hi in [("lone", 1, 1), ("2-9", 2, 9), ("10+", 10, 49)]))
    axes[0].set_ylabel("highest price λ at which the model\nstill sees the splinter as its own group")
    axes[-1].plot([], [], color=INK, lw=2.2, label="median per size range")
    axes[-1].legend(loc="upper left", frameon=False, fontsize=8.5)
    fig.tight_layout()
    fig.savefig(OUT / "boids_threshold.png", dpi=180)
    plt.close(fig)


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    which = sys.argv[1:] or ["yang", "boids", "sigma"]
    if "yang" in which:
        yang_surface()
        yang_pricemap()
        yang_robustness()
    if "boids" in which:
        formulations()
        boids_phase()
        boids_duals()
        hull_check()
    if "sigma" in which:
        boids_threshold()
    os.sys.stdout.flush()
