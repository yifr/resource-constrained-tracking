"""
Static figures for the tutorial (docs/tutorial/). GIFs are made with ffmpeg; see
docs/tutorial/make_media.sh.

    python3 figures/tutorial_figures.py

Writes docs/tutorial/media/{toy_facility,toy_tradeoff,gap_distance}.png and
yang_structures.mp4 (turned into a GIF by make_media.sh).
"""
import itertools
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from human_targets import INK, INK2  # noqa: E402
from boids_figures import style  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "docs" / "tutorial" / "media"
COLS = ["#257de0", "#f47230", "#00b894", "#f2a600", "#6a4ce2", "#ee7fac"]


def toy_points():
    rng = np.random.default_rng(3)
    a = rng.normal([0, 0], 0.45, (6, 2))
    b = rng.normal([2.6, 0.4], 0.45, (5, 2))
    c = rng.normal([1.0, 3.2], 0.35, (3, 2))
    return np.vstack([a, b, c])


def facility_brute(C, lam, kmax=5):
    """Exact facility location by listing every set of representatives (small N only)."""
    N = len(C)
    best = (np.inf, None)
    D = {}
    for k in range(1, kmax + 1):
        dk = (np.inf, None)
        for S in itertools.combinations(range(N), k):
            v = C[:, S].min(1).sum()
            if v < dk[0]:
                dk = (v, S)
        D[k] = dk
        if dk[0] + lam * k < best[0]:
            best = (dk[0] + lam * k, dk[1])
    return best[1], D


LAMS = [1.5, 8.0, 25.0]
LAM_COLS = ["#9ec5f4", "#257de0", "#0b3d7a"]   # light to dark = cheap to expensive groups
TRUE = [0] * 6 + [1] * 5 + [2] * 3


def fig_toy():
    X = toy_points()
    C = ((X[:, None, :] - X[None, :, :]) ** 2).sum(-1)
    fig, axes = plt.subplots(1, 3, figsize=(11.4, 4.0))
    for ax, lam in zip(axes, LAMS):
        reps, _ = facility_brute(C, lam, kmax=6)
        reps = list(reps)
        assign = np.array(reps)[C[:, reps].argmin(1)]
        # stable colors across panels: order groups by the true cluster of their representative
        reps.sort(key=lambda r: (TRUE[r], -np.sum(assign == r)))
        used, extra, gcol = set(), iter(COLS[3:]), {}
        for r in reps:
            gcol[r] = COLS[TRUE[r]] if TRUE[r] not in used else next(extra)
            used.add(TRUE[r])
        for r in reps:
            col = gcol[r]
            m = assign == r
            for i in np.where(m)[0]:
                ax.plot([X[i, 0], X[r, 0]], [X[i, 1], X[r, 1]], color=col, lw=1.2, zorder=1)
            ax.scatter(X[m, 0], X[m, 1], s=55, color=col, edgecolors="white", lw=1, zorder=2)
            ax.scatter(*X[r], s=230, facecolors="white", edgecolors=col, lw=2.5, zorder=3)
            ax.scatter(*X[r], s=55, color=col, zorder=4)
        ax.text(0.03, 0.97, f"price per group λ = {lam:g}\n{len(reps)} groups", transform=ax.transAxes,
                va="top", fontsize=11, color=INK)
        ax.set_aspect("equal")
        ax.set_xticks([])
        ax.set_yticks([])
        for s in ax.spines.values():
            s.set_color("#e5e5e5")
        ax.set_xlim(-1.6, 4.0)
        ax.set_ylim(-1.4, 4.4)
    axes[-1].text(0.97, 0.03, "ringed dot = a group's representative\nline = \"explained by\"",
                 transform=axes[-1].transAxes, ha="right", va="bottom", fontsize=9, color=INK2)
    fig.tight_layout()
    fig.savefig(OUT / "toy_facility.png", dpi=180)
    plt.close(fig)

    _, D = facility_brute(C, 0.0, kmax=6)
    Ks = np.array(sorted(D))
    Dv = np.array([D[k][0] for k in Ks])
    fig, ax = plt.subplots(figsize=(5.2, 3.6))
    ax.plot(Ks, Dv, "--", color=INK2, lw=1.5)
    ax.text(Ks[-1] + 0.1, Dv[-1], "mismatch only", color=INK2, va="center", fontsize=9)
    for lam, col in zip(LAMS, LAM_COLS):
        tot = Dv + lam * Ks
        ax.plot(Ks, tot, "-o", color=col, lw=2, ms=6, markeredgecolor="white")
        k = Ks[tot.argmin()]
        ax.plot(k, tot.min(), "o", ms=14, mfc="none", mec=col, mew=2)
        ax.text(Ks[-1] + 0.1, tot[-1], f"total, λ = {lam:g}", color=INK, va="center", fontsize=9)
    ax.set_xticks(Ks)
    ax.set_xlim(0.7, Ks[-1] + 1.4)
    ax.set_xlabel("number of groups K")
    ax.set_ylabel("cost")
    style(ax)
    fig.tight_layout()
    fig.savefig(OUT / "toy_tradeoff.png", dpi=180)
    plt.close(fig)


def gap_matrix(X):
    G = np.sqrt(((X[:, None, :] - X[None, :, :]) ** 2).sum(-1))
    for k in range(len(X)):
        G = np.minimum(G, np.maximum(G[:, k:k + 1], G[k:k + 1, :]))
    return G


def fig_gap():
    rng = np.random.default_rng(0)
    t = np.linspace(0, 1, 26)
    flock = np.c_[12 * t, 2.5 * np.sin(2.2 * t)] + rng.normal(0, 0.25, (26, 2))
    flock = np.vstack([flock, flock[::2] + [0.3, 0.9]])
    splinter = rng.normal([6.5, -3.6], 0.35, (5, 2))
    X = np.vstack([flock, splinter])
    rep = int(np.argmin(np.abs(X[:len(flock), 0] - 6)))
    E = np.sqrt(((X - X[rep]) ** 2).sum(1))
    G = gap_matrix(X)[rep]
    vmax = max(E.max(), G.max())
    fig, axes = plt.subplots(1, 2, figsize=(9.0, 3.4))
    for ax, d, txt in [(axes[0], E, "straight-line distance"), (axes[1], G, "largest hop between birds")]:
        sc = ax.scatter(X[:, 0], X[:, 1], c=d, cmap="viridis_r", vmin=0, vmax=vmax, s=50,
                        edgecolors="white", lw=0.6)
        ax.scatter(*X[rep], s=230, facecolors="none", edgecolors=INK, lw=2)
        ax.text(0.02, 0.97, txt, transform=ax.transAxes, va="top", fontsize=11)
        ax.set_aspect("equal")
        ax.set_xticks([])
        ax.set_yticks([])
        for s in ax.spines.values():
            s.set_color("#e5e5e5")
        ax.set_ylim(-5, 5)
    axes[0].annotate("representative", X[rep], X[rep] + [-2.5, -4.0], fontsize=9, color=INK2,
                     arrowprops=dict(arrowstyle="-", color=INK2, lw=0.8))
    axes[1].annotate("separated\nsplinter", splinter.mean(0), splinter.mean(0) + [3.0, -0.3],
                     fontsize=9, color=INK2, va="center",
                     arrowprops=dict(arrowstyle="-", color=INK2, lw=0.8))
    cb = fig.colorbar(sc, ax=axes, shrink=0.8, pad=0.02)
    cb.set_label("distance to the representative")
    fig.savefig(OUT / "gap_distance.png", dpi=180, bbox_inches="tight")
    plt.close(fig)


YANG = [("I", "independent", []), ("G", "global", [(0, 1, 3), (0, 2, 3), (1, 2, 3)]),
        ("C", "clustered", [(0, 1, 5)]), ("H", "hierarchical", [(0, 1, 5), (0, 2, 1.5), (1, 2, 1.5)])]


def yang_movie():
    """One Exp 1 scene per structure (one that the participant got right). Line width =
    how strongly two dots' motions are coupled in the generating process (dots 1 and 2 are
    the pair; data/yang2021 keeps that column order)."""
    import json
    from matplotlib.animation import FFMpegWriter
    data = json.load(open(ROOT / "data" / "yang2021" / "exp1.json"))
    trials = [next(r for r in data if r["ground_truth"] == s and r["choice"] == s and r["pid"] == 3)
              for s, _, _ in YANG]
    fig, axes = plt.subplots(1, 4, figsize=(10, 2.9))
    dots, links = [], []
    for ax, (s, name, edges), r in zip(axes, YANG, trials):
        ax.add_patch(plt.Circle((0, 0), 1, fill=False, color="#e0e0e0", lw=1))
        ax.set_xlim(-1.25, 1.25)
        ax.set_ylim(-1.25, 1.25)
        ax.set_aspect("equal")
        ax.axis("off")
        ax.text(0, -1.42, f"{s}  {name}", ha="center", va="top", fontsize=12)
        links.append([(ax.plot([], [], color=INK if w > 2 else "#9c9c9c", lw=w, zorder=1)[0], i, j)
                      for i, j, w in edges])
        dots.append(ax.scatter([0, 0, 0], [0, 0, 0], s=130, c=["#257de0", "#f47230", "#00b894"],
                               edgecolors="white", lw=1.5, zorder=2))
    fig.subplots_adjust(left=0.01, right=0.99, top=0.98, bottom=0.12, wspace=0.05)
    out = OUT / "yang_structures.mp4"
    w = FFMpegWriter(fps=25)
    with w.saving(fig, str(out), dpi=90):
        for f in range(0, 201, 2):
            for sc, ls, r in zip(dots, links, trials):
                ph = np.array(r["phi"][f])
                xy = np.c_[np.cos(ph), np.sin(ph)]
                sc.set_offsets(xy)
                for ln, i, j in ls:
                    ln.set_data(xy[[i, j], 0], xy[[i, j], 1])
            w.grab_frame()
    plt.close(fig)


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    fig_toy()
    fig_gap()
    yang_movie()
    print("wrote", OUT)
