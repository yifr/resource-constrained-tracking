"""
Boids results (output/boids/*.json from scripts/boids_observer.jl).

Figure
  boids_detection_by_lambda.png  for every splinter that leaves the main flock, against the
      price per group: top, when the model starts (and keeps) seeing it as separate minus
      when it physically separates (median, bars = interquartile range, detected splinters
      only); bottom, the fraction never seen as separate. One line per splinter size.

Animations: scripts/boids_inspect.py.

Usage: python3 scripts/boids_figures.py
"""
import glob
import json
import os
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from human_targets import INK, INK2  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
BOIDS = ROOT / "output" / os.environ.get("BOIDS_DIR", "boids")
FIGS = ROOT / "output" / "figs"
GROUP_COLS = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]

LAM_RAMP = ["#9dc8f7", "#519ced", "#2370cd", "#1757ac", "#0e3d7e"]
SIZE_BINS = [(1, 1, "1"), (2, 3, "2–3"), (4, 9, "4–9"), (10, 49, "10+")]


def style(ax):
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", color="#e5e5e5", lw=0.8)
    ax.set_axisbelow(True)


PURITY = 0.8


def seen_separate(fin, groups, label, comp, big):
    """Does the percept (smallest group of each bird) treat true component `comp` as separate
    from the main flock `big`? Either
      (a) own group: most of the splinter's birds are in a perceived group made at least
          PURITY of that splinter (needs >= 2 birds), or
      (b) excluded: most of the main flock's birds are in a perceived smallest group that
          contains at most 1 - PURITY of the splinter (works for a lone bird too).
    """
    inside = np.where(label == comp)[0]
    main = np.where(label == big)[0]
    own = 0
    for i in inside:
        g = fin[i]
        if g:
            m = np.array(groups[g - 1]) - 1
            own += np.mean(label[m] == comp) >= PURITY
    if len(inside) >= 2 and own / len(inside) >= 0.5:
        return True
    excl = 0
    for i in main:
        g = fin[i]
        if g:
            m = set(np.array(groups[g - 1]) - 1)
            excl += np.mean([j in m for j in inside]) <= 1 - PURITY
    return excl / len(main) >= 0.5


def perceived_times(run):
    """Recompute, per splinter and lambda, when the model starts (and keeps) seeing it as
    separate, from the stored percepts."""
    label = np.array(run["label"])
    comps = sorted(set(label), key=lambda c: -np.sum(label == c))
    big = comps[0]
    ts = np.array([w["t"] for w in run["windows"]])
    out = {}
    for comp in comps[1:]:
        times = []
        for k in range(len(run["lambdas"])):
            sep = np.array([seen_separate(np.array(w["percepts"][k]["finest"]), w["percepts"][k]["groups"],
                                          label, comp, big) for w in run["windows"]])
            idx = [i for i in range(len(ts)) if ts[i] > run["t_event"] and sep[i:].all()]
            times.append(ts[idx[0]] if idx else None)
        out[int(np.sum(label == comp)), comp] = times
    return out


def load_runs():
    runs = []
    for f in sorted(glob.glob(str(BOIDS / "*_s*.json"))):
        d = json.load(open(f))
        d.pop("P", None)
        d["name"] = Path(f).stem
        d["perceived_by_comp"] = perceived_times(d)
        d.pop("windows", None)
        runs.append(d)
    return runs


def splinter_table(runs):
    """(size, physical separation time, perceived time per lambda, run name) per splinter.
    Physical times come from the observer run; splinters are matched by size."""
    rows = []
    for r in runs:
        for s in r["splinters"]:
            match = [v for (size, _), v in r["perceived_by_comp"].items() if size == s["size"]]
            rows.append((s["size"], s["physical"], match[0], r["name"]))
    return rows, runs[0]["lambdas"]


def spread_labels(ax, items, gap_frac=0.1):
    """items: (x, y, text). Nudge label y positions apart so they do not overlap."""
    lo, hi = ax.get_ylim()
    gap = gap_frac * (hi - lo)
    items = sorted(items, key=lambda it: it[1])
    ys = [it[1] for it in items]
    for i in range(1, len(ys)):
        ys[i] = max(ys[i], ys[i - 1] + gap)
    for (x, _, txt), y in zip(items, ys):
        ax.text(x, y, txt, color=INK, va="center", fontsize=8.5)


SIZE_LINES = [(1, 1, "lone bird", "#257de0"), (2, 9, "2–9 birds", "#f47230"), (10, 49, "10+ birds", "#00b894")]


def fig_by_lambda(runs):
    """x = price per group; one line per splinter size. Top: median detection lag among
    detected splinters (bars: interquartile range). Bottom: fraction never detected."""
    rows, lams = splinter_table(runs)
    x = np.arange(len(lams))
    fig, axes = plt.subplots(2, 1, figsize=(4.8, 6.0), sharex=True)
    axes[0].axhline(0, color=INK2, lw=1)
    summary, lab0, lab1 = {}, [], []
    for lo, hi, name, col in SIZE_LINES:
        sel = [r for r in rows if lo <= r[0] <= hi]
        if not sel:
            continue
        med, q1, q3, miss = [], [], [], []
        for k in range(len(lams)):
            lag = np.array([r[2][k] - r[1] for r in sel if r[2][k] is not None])
            miss.append(np.mean([r[2][k] is None for r in sel]))
            med.append(np.median(lag) if len(lag) else np.nan)
            q1.append(np.percentile(lag, 25) if len(lag) else np.nan)
            q3.append(np.percentile(lag, 75) if len(lag) else np.nan)
        med, q1, q3 = map(np.array, (med, q1, q3))
        axes[0].errorbar(x, med, yerr=[med - q1, q3 - med], color=col, lw=2, marker="o", ms=6,
                         markeredgecolor="white", markeredgewidth=1.2, capsize=0, elinewidth=1)
        axes[1].plot(x, miss, color=col, lw=2, marker="o", ms=6, markeredgecolor="white", markeredgewidth=1.2)
        lab = f"{name} (n = {len(sel)})"
        last = max(i for i in range(len(med)) if not np.isnan(med[i]))
        lab0.append((x[last] + 0.15, med[last], lab))
        lab1.append((x[-1] + 0.15, miss[-1], lab))
        summary[name] = (len(sel), np.round(med, 2), np.round(miss, 2))
    axes[0].set_ylabel("model detection − physical\nseparation (s), median")
    axes[1].set_ylabel("fraction of splinters\nnever seen as separate")
    axes[1].set_ylim(-0.03, 1.03)
    for ax in axes:
        ax.set_xlim(-0.3, len(lams) + 0.9)
    spread_labels(axes[0], lab0)
    spread_labels(axes[1], lab1)
    axes[1].set_xticks(x, [f"{l:g}" for l in lams])
    axes[1].set_xlabel("price per perceived group, λ")
    for ax in axes:
        ax.set_xlim(-0.3, len(lams) + 0.9)
        style(ax)
    fig.tight_layout()
    fig.savefig(FIGS / "boids_detection_by_lambda.png", dpi=200)
    plt.close(fig)
    print(f"{len(rows)} splinters from {len(runs)} runs (lambdas {lams})")
    for name, (n, med, miss) in summary.items():
        print(f"  {name:10s} n={n:3d}  median lag {med}  missed {miss}")


if __name__ == "__main__":
    runs = load_runs()
    if runs:
        fig_by_lambda(runs)
