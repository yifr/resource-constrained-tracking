"""
Look inside the facility-location grouping for one Boids run (a JSON from experiments/boids.jl).

    python3 figures/boids_inspect.py output/boids/startle_3.0_s1.json [--lam 8]

Writes output/anim/inspect_<run>_lam<lam>.mp4 with three panels:
  left    the flock, birds colored by the group they end up in (ground truth); x = predator
  middle  the optimizer's choice at price lambda, as groups: each perceived group is a shaded
          region around its birds, with an arrow for the group's mean velocity (1 s ahead).
          A bird in a group of its own gets a ring.
  right   the trade-off it solves: mismatch D(K) with at most K groups, plus
          lambda K, for each K. The chosen count is the lowest point; the text gives the range
          of prices over which that count stays optimal (write-up, section 1b). Each group is anchored on one of its birds (its representative).
"""
import argparse
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.animation import FFMpegWriter  # noqa: E402
from matplotlib.patches import Circle, Polygon  # noqa: E402
from scipy.spatial import ConvexHull  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from human_targets import INK, INK2  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
ANIM = ROOT / "output" / "anim"
GROUP_COLS = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
LONE = "#5a5a5a"
PAD = 0.7        # padding of a group's region around its birds (world units)


def region(pts, pad=PAD):
    """Padded convex hull of a group's birds (works for 1 or 2 birds)."""
    ang = np.linspace(0, 2 * np.pi, 12, endpoint=False)
    cloud = (pts[:, None, :] + pad * np.stack([np.cos(ang), np.sin(ang)], 1)[None]).reshape(-1, 2)
    return cloud[ConvexHull(cloud).vertices]


def price_interval(D, K):
    """Prices lambda for which K minimizes D(r) + lambda r over r = 1..len(D)."""
    lo = max([0.0] + [(D[K - 1] - D[r - 1]) / (r - K) for r in range(K + 1, len(D) + 1)])
    hi = min([np.inf] + [(D[r - 1] - D[K - 1]) / (K - r) for r in range(1, K)])
    return lo, hi


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run")
    ap.add_argument("--lam", type=float, default=8.0)
    a = ap.parse_args()
    path = Path(a.run)
    d = json.load(open(path))
    k = d["lambdas"].index(a.lam)
    label = np.array(d["label"])
    N = len(label)
    P = np.array(d["P"]).reshape(-1, 2, N).transpose(0, 2, 1)   # JSON3: column-major per frame
    pred, dt, wins = d["PRED"], d["dt"], d["windows"]
    wt = np.array([w["t"] for w in wins])
    comps = sorted(set(label), key=lambda c: -np.sum(label == c))
    true_col = {c: (GROUP_COLS[i % len(GROUP_COLS)] if np.sum(label == c) > 1 else LONE)
                for i, c in enumerate(comps)}
    Ks = np.arange(1, d["kmax"] + 1)

    fig = plt.figure(figsize=(14, 5.2))
    ax_t = fig.add_axes([0.01, 0.14, 0.30, 0.78])
    ax_p = fig.add_axes([0.32, 0.14, 0.30, 0.78])
    ax_k = fig.add_axes([0.70, 0.22, 0.28, 0.66])
    for ax, txt in [(ax_t, "how the flock ends up (ground truth)"),
                    (ax_p, f"perceived groups (λ = {a.lam:g})")]:
        ax.set_aspect("equal")
        ax.set_xticks([])
        ax.set_yticks([])
        for s in ax.spines.values():
            s.set_color("#e5e5e5")
        ax.text(0.5, 1.02, txt, transform=ax.transAxes, ha="center", fontsize=10, color=INK)
    sc_t = ax_t.scatter(P[0, :, 0], P[0, :, 1], s=20, c=[true_col[c] for c in label],
                        edgecolors="white", linewidths=0.6, zorder=3)
    sc_p = ax_p.scatter(P[0, :, 0], P[0, :, 1], s=18, linewidths=0, zorder=3)
    shapes = []
    pr = [ax.plot([], [], "x", color=INK, ms=9, mew=2, zorder=5)[0] for ax in (ax_t, ax_p)]

    ax_k.set_xlabel("number of groups K", fontsize=10, color=INK)
    ax_k.set_ylabel("mismatch D(K) + λK", fontsize=10, color=INK)
    ax_k.set_xticks(Ks)
    ax_k.set_xlim(0.5, Ks[-1] + 0.5)
    ax_k.spines[["top", "right"]].set_visible(False)
    ax_k.grid(axis="y", color="#eeeeee")
    tot_line, = ax_k.plot([], [], "-o", color=INK, ms=4, lw=1.5, label="D(K) + λK (total)")
    d_line, = ax_k.plot([], [], "--", color=INK2, lw=1, label="D(K) (mismatch only)")
    best, = ax_k.plot([], [], "o", ms=11, mfc="none", mec="#f47230", mew=2, label="optimal K")
    ax_k.legend(loc="upper right", fontsize=8, frameon=False)
    k_txt = ax_k.text(0.02, -0.25, "", transform=ax_k.transAxes, fontsize=9, color=INK2)
    info = fig.text(0.32, 0.05, "", fontsize=10, color=INK)
    tl = fig.text(0.01, 0.05, "", fontsize=10, color=INK2)

    cen = P.mean(axis=1)
    dev = np.abs(P - cen[:, None, :]).max(axis=1)
    half = np.maximum(np.maximum(dev[:, 0], dev[:, 1]) + 2.5, 8.0)
    half = np.convolve(np.pad(half, 12, mode="edge"), np.ones(25) / 25, mode="valid")
    out = ANIM / f"inspect_{path.stem}_lam{a.lam:g}.mp4"
    writer = FFMpegWriter(fps=round(1 / dt), bitrate=2600)
    last_i = None
    with writer.saving(fig, str(out), dpi=100):
        for f in range(P.shape[0]):
            t = f * dt
            i = np.searchsorted(wt, t, side="right") - 1
            if i >= 0:
                pc = wins[i]["percepts"][k]
                reps = np.array(pc["reps"]) - 1
                lab = np.array(pc["finest"]) - 1                  # group index per bird
                order = np.argsort([-len(g) for g in pc["groups"]])
                gcol = {g: GROUP_COLS[r % len(GROUP_COLS)] for r, g in enumerate(order)}
                cols = [gcol[g] for g in lab]
                sc_p.set_facecolors(cols)
                for sh in shapes:
                    sh.remove()
                shapes = []
                fv = min(f + 1, P.shape[0] - 1)
                for g, members in enumerate(pc["groups"]):
                    m = np.array(members) - 1
                    col = gcol[g]
                    if len(m) == 1:
                        shapes.append(ax_p.add_patch(Circle(P[f, m[0]], 0.8, fill=False, ec=col, lw=1.8, zorder=2)))
                        continue
                    poly = region(P[f, m])
                    shapes.append(ax_p.add_patch(Polygon(poly, fc=col, alpha=0.22, ec="none", zorder=1)))
                    shapes.append(ax_p.add_patch(Polygon(poly, fill=False, ec=col, lw=1.2, zorder=2)))
                    c0 = P[f, m].mean(0)
                    vel = (P[fv, m].mean(0) - c0) / dt if fv > f else np.zeros(2)
                    shapes.append(ax_p.annotate("", xy=c0 + vel, xytext=c0, zorder=4,
                                                arrowprops=dict(arrowstyle="-|>", color=INK, lw=1.6)))
                if i != last_i:
                    D = np.array(wins[i]["D"])
                    tot_line.set_data(Ks, D + a.lam * Ks)
                    d_line.set_data(Ks, D)
                    ax_k.set_ylim(0, 1.15 * max(D[0] + a.lam, D[-1] + a.lam * Ks[-1]))
                    nrep = len(reps)
                    if nrep <= Ks[-1]:
                        best.set_data([nrep], [D[nrep - 1] + a.lam * nrep])
                        lo, hi = price_interval(D, nrep)
                        k_txt.set_text(f"K = {nrep} is optimal for {lo:.0f} ≤ λ ≤ "
                                       f"{'∞' if np.isinf(hi) else f'{hi:.0f}'}")
                    else:
                        best.set_data([], [])
                        k_txt.set_text(f"K = {nrep} (beyond the plotted range)")
                    info.set_text(f"objective = mismatch {pc['mismatch']:.1f}  +  λ × {nrep} = "
                                  f"{pc['mismatch'] + a.lam * nrep:.1f}")
                    last_i = i
            else:
                sc_p.set_facecolors(INK2)
            sc_t.set_offsets(P[f])
            sc_p.set_offsets(P[f])
            for ax, p_ in zip((ax_t, ax_p), pr):
                ax.set_xlim(cen[f, 0] - half[f], cen[f, 0] + half[f])
                ax.set_ylim(cen[f, 1] - half[f], cen[f, 1] + half[f])
                pp = pred[f]
                p_.set_data([pp[0]] if pp else [], [pp[1]] if pp else [])
            ev = "" if d["t_event"] == 0 else "   (event at %.0f s)" % d["t_event"]
            tl.set_text(f"t = {t:4.1f} s{ev}")
            writer.grab_frame()
    plt.close(fig)
    print("wrote", out)


if __name__ == "__main__":
    main()
