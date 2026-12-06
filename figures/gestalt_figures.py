"""
Draw the Gestalt displays and the groups the facility-location model finds in them.
The model (costs and the Gurobi solve) is in experiments/gestalt.jl, which writes
output/gestalt/displays.json.

    julia --project=. experiments/gestalt.jl
    python3 figures/gestalt_figures.py

Writes docs/tutorial/media/gestalt_groups.png.
"""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.patches import Ellipse  # noqa: E402
from scipy.sparse.csgraph import minimum_spanning_tree  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from human_targets import INK, INK2  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "docs" / "tutorial" / "media"
RED, BLUE = "#e0402f", "#257de0"
BLOB = "#d9e4f2"


# ---------- drawing ----------
def blobs(ax, P, lab, r=0.36):
    """A soft rounded shape around each group (MST edges thickened)."""
    lo, hi = P.min(0) - 1, P.max(0) + 1
    gx, gy = np.meshgrid(np.linspace(lo[0], hi[0], 500), np.linspace(lo[1], hi[1], 500))
    Q = np.c_[gx.ravel(), gy.ravel()]
    for g in np.unique(lab):
        S = P[lab == g]
        d = np.linalg.norm(Q[:, None] - S[None], axis=2).min(1)
        if len(S) > 1:
            T = minimum_spanning_tree(np.linalg.norm(S[:, None] - S[None], axis=2) + 1e-9).tocoo()
            for a, b in zip(T.row, T.col):
                u, v = S[a], S[b]
                t = np.clip(((Q - u) @ (v - u)) / ((v - u) @ (v - u)), 0, 1)
                d = np.minimum(d, np.linalg.norm(Q - (u + t[:, None] * (v - u)), axis=1))
        ax.contourf(gx, gy, (d < r).reshape(gx.shape).astype(float), levels=[0.5, 1.5],
                    colors=[BLOB], zorder=0)
        ax.contour(gx, gy, (d < r).reshape(gx.shape).astype(float), levels=[0.5],
                   colors=["#9fb6d6"], linewidths=1.0, zorder=0)


def dots(ax, P, colors=None, markers=None, s=70):
    colors = colors if colors is not None else [INK] * len(P)
    markers = markers if markers is not None else ["o"] * len(P)
    for p, c, m in zip(P, colors, markers):
        ax.scatter(*p, s=s, c=c, marker=m, edgecolors="white", linewidths=0.8, zorder=3)


def panel(ax, P, lab=None, colors=None, markers=None, lines=(), regions=(), strips=None):
    if lab is not None:
        blobs(ax, P, lab)
    for c, ab in regions:
        ax.add_patch(Ellipse(c, 2 * ab[0], 2 * ab[1], fill=False, ec=INK2, lw=1.2, zorder=1))
    for i, j in lines:
        ax.plot(*P[[i, j]].T, color=INK, lw=2, zorder=2)
    dots(ax, P, colors, markers)
    ax.set_aspect("equal")
    ax.axis("off")
    lo, hi = P.min(0) - 0.8, P.max(0) + 0.8
    ax.set_xlim(lo[0] - (2.6 if strips else 0), hi[0])
    ax.set_ylim(lo[1], hi[1])
    if strips:
        for y, name in strips:
            ax.text(lo[0] - 0.1, y, name, ha="right", va="center", fontsize=9, color=INK2)


def main():
    d = {x["name"]: x for x in json.load(open(ROOT / "output" / "gestalt" / "displays.json"))["displays"]}
    pts = lambda n: np.array(d[n]["P"], float)          # noqa: E731
    lab = lambda n: np.array(d[n]["group"])             # noqa: E731
    PA, PB = pts("proximity"), pts("color")
    colB = [RED if f else BLUE for f in d["color"]["feat"]]
    mkC = ["s" if f else "o" for f in d["shape"]["feat"]]
    # the three strips share one panel
    strips_ = ["spacing", "lines", "regions"]
    PD = np.vstack([pts(n) for n in strips_])
    labD = np.concatenate([lab(n) + 100 * k for k, n in enumerate(strips_)])
    linesD = [(i - 1 + 8, j - 1 + 8) for i, j in d["lines"]["lines"]]   # 1-based, second strip
    regions = [(np.array(r["c"]), np.array(r["ab"])) for r in d["regions"]["regions"]]
    strips = [(pts(n)[0, 1], t) for n, t in
              zip(strips_, ["spacing only", "lines join\nwide gaps", "regions enclose\nwide gaps"])]
    labA, labB, labC = lab("proximity"), lab("color"), lab("shape")

    fig, axes = plt.subplots(2, 4, figsize=(13, 5.6),
                             gridspec_kw={"width_ratios": [1, 1, 1, 2.0], "hspace": 0.08, "wspace": 0.12})
    for row, show in enumerate([False, True]):
        panel(axes[row, 0], PA, labA if show else None)
        panel(axes[row, 1], PB, labB if show else None, colors=colB)
        panel(axes[row, 2], PB, labC if show else None, markers=mkC)
        panel(axes[row, 3], PD, labD if show else None, lines=linesD, regions=regions, strips=strips)
    for ax, name in zip(axes[1], ["proximity", "similarity: color", "similarity: shape",
                                  "proximity vs. connectedness vs. common region"]):
        ax.text(0.5, -0.04, name, transform=ax.transAxes, ha="center", va="top", fontsize=10.5, color=INK)
    for row, name in enumerate(["display", "groups the\nmodel finds"]):
        axes[row, 0].text(-0.06, 0.5, name, transform=axes[row, 0].transAxes, ha="right", va="center",
                          fontsize=10.5, color=INK)
    fig.savefig(OUT / "gestalt_groups.png", dpi=180, bbox_inches="tight")
    print("wrote", OUT / "gestalt_groups.png")


if __name__ == "__main__":
    main()
