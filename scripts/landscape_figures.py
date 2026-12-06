"""
The cost landscape of the two-level model for two real Exp 1 trials (Yang et al. 2021):
one the model finds clear-cut, one borderline.

For a trial, the cost of interpretation s at prices (lambda, r) is
    F_s(lambda, r) = min over configurations of class s of  A + r B + lambda (n1 + n2),
a piecewise-linear surface. The model reports the lowest (deepest) surface; the price map is
this picture seen from below, and the robustness score is how far lambda can move at the
fitted r before another surface dips beneath the winner.

    python3 scripts/landscape_figures.py      (after julia --project=. scripts/yang_configs.jl)

Writes docs/tutorial/media/yang_landscape.html (interactive 3D),
yang_landscape_3d.png and yang_landscape_slice.png.
"""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from human_targets import INK, INK2  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
A_DIR = ROOT / "output" / "analysis"
OUT = ROOT / "docs" / "tutorial" / "media"
CLASSES = ["I", "G", "C", "H"]
NAMES = {"I": "independent", "G": "global", "C": "clustered", "H": "hierarchical"}
CLS_COL = {"I": "#9a9a9a", "G": "#257de0", "C": "#f47230", "H": "#00b894"}
TRIALS = [(641, "clear-cut"), (339, "borderline")]
LG = np.linspace(0.0, 1.0, 81)
RG = np.linspace(0.05, 1.0, 77)


def surfaces(cfg, L, R):
    A, B = np.array(cfg["A"]), np.array(cfg["B"])
    n = np.array(cfg["n1"]) + np.array(cfg["n2"])
    cls = np.array(cfg["cls"])
    tot = A + R[..., None] * B + L[..., None] * n
    return {s: tot[..., cls == s].min(-1) for s in CLASSES}


def describe(t, rob, lam):
    return (f"person: {NAMES[t['choice']]}, {t['conf']} confidence, {t['rt']:.1f} s; "
            f"model: {NAMES[t['model']]}")


def main():
    cfgs = json.load(open(A_DIR / "yang_configs.json"))
    R = json.load(open(A_DIR / "yang_robustness.json"))
    lam, r0 = R["lambda"], R["r"]
    rows = []
    for idx, kind in TRIALS:
        t = R["trials"][idx]
        rob = min(lam - t["lo"], t["hi"] - lam)
        rows.append((idx, kind, t, rob))
        print(f"trial {idx} ({kind}): truth {t['truth']}, model {t['model']}, "
              f"interval [{t['lo']}, {t['hi']}], distance to flip {rob:.3f}; {describe(t, rob, lam)}")

    # ---------- slice at the fitted r: cost of each interpretation vs lambda ----------
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.9), sharey=True)
    for ax, (idx, kind, t, rob) in zip(axes, rows):
        F = surfaces(cfgs[idx], LG, np.full_like(LG, r0))
        for s in CLASSES:
            ax.plot(LG, F[s], color=CLS_COL[s], lw=2.2 if s == t["model"] else 1.6)
        ax.axvline(lam, color=INK2, ls="--", lw=1)
        # the flip: nearest lambda where the winner changes
        lo, hi = t["lo"], t["hi"]
        flip = lo if lam - lo < hi - lam else hi
        y_here = F[t["model"]][np.argmin(abs(LG - lam))]
        ax.annotate("", xy=(flip, y_here - 0.35), xytext=(lam, y_here - 0.35),
                    arrowprops=dict(arrowstyle="->", color=INK, lw=1.4))
        ax.text((lam + flip) / 2, y_here - 0.5, "distance\nto a flip", ha="center", va="top",
                fontsize=8.5, color=INK)
        ax.text(lam + 0.01, 0.15, "fitted λ", color=INK2, fontsize=8.5, rotation=90, va="bottom")
        ax.text(0.02, 0.97, f"{kind} scene\n{describe(t, rob, lam)}", transform=ax.transAxes,
                va="top", fontsize=8.5, color=INK2)
        ax.set_xlabel("price per group, λ")
        ax.set_xlim(0, 1.0)
        ax.set_ylim(0, 4.2)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylabel("total cost of the interpretation\n(lower = deeper valley)")
    # direct labels on the right edge of the first panel, legend for both
    handles = [plt.Line2D([], [], color=CLS_COL[s], lw=2) for s in CLASSES]
    fig.legend(handles, [NAMES[s] for s in CLASSES], loc="upper center", ncol=4, frameon=False,
               bbox_to_anchor=(0.5, 1.04))
    fig.tight_layout()
    fig.savefig(OUT / "yang_landscape_slice.png", dpi=180, bbox_inches="tight")
    plt.close(fig)

    # ---------- static 3D ----------
    L, Rr = np.meshgrid(LG, RG, indexing="ij")
    fig = plt.figure(figsize=(11, 5))
    for k, (idx, kind, t, rob) in enumerate(rows):
        ax = fig.add_subplot(1, 2, k + 1, projection="3d")
        F = surfaces(cfgs[idx], L, Rr)
        stack = np.stack([F[s] for s in CLASSES])
        win = stack.argmin(0)
        floor = -0.6
        cols = np.array([matplotlib.colors.to_rgba(CLS_COL[s], 0.55) for s in CLASSES])
        ax.plot_surface(L, Rr, np.full_like(L, floor), facecolors=cols[win], shade=False,
                        rstride=1, cstride=1, linewidth=0)
        for s in CLASSES:
            Z = np.where(F[s] <= 4.5, F[s], np.nan)
            ax.plot_surface(L, Rr, Z, color=CLS_COL[s], alpha=0.35, rstride=4, cstride=4,
                            linewidth=0.3, edgecolor=CLS_COL[s], shade=False)
        zs = [F[s][np.argmin(abs(LG - lam)), np.argmin(abs(RG - r0))] for s in CLASSES]
        ax.plot([lam, lam], [r0, r0], [floor, max(z for z in zs if z <= 4.5)], color=INK, lw=1.2)
        for s, z in zip(CLASSES, zs):
            if z <= 4.5:
                ax.scatter([lam], [r0], [z], color=CLS_COL[s], s=28, edgecolor=INK, depthshade=False)
        ax.set_xlabel("price per group, λ")
        ax.set_ylabel("price of the second level, r")
        ax.set_zlabel("total cost")
        ax.set_zlim(floor, 4.5)
        ax.view_init(elev=22, azim=-58)
        ax.text2D(0.02, 0.95, f"{kind} scene", transform=ax.transAxes, fontsize=10, color=INK)
    handles = [plt.Line2D([], [], color=CLS_COL[s], lw=6, alpha=0.6) for s in CLASSES]
    fig.legend(handles, [NAMES[s] for s in CLASSES], loc="lower center", ncol=4, frameon=False)
    fig.subplots_adjust(left=0, right=1, top=1, bottom=0.08, wspace=0.02)
    fig.savefig(OUT / "yang_landscape_3d.png", dpi=180)
    plt.close(fig)

    # ---------- interactive 3D (plotly) ----------
    import plotly.graph_objects as go
    from plotly.subplots import make_subplots
    fig = make_subplots(rows=1, cols=2, specs=[[{"type": "scene"}, {"type": "scene"}]],
                        subplot_titles=[f"{kind} scene: {describe(t, rob, lam)}" for _, kind, t, rob in rows],
                        horizontal_spacing=0.02)
    for k, (idx, kind, t, rob) in enumerate(rows):
        F = surfaces(cfgs[idx], L, Rr)
        stack = np.stack([F[s] for s in CLASSES])
        win = stack.argmin(0)
        floor = -0.6
        dcs = []
        for i, s in enumerate(CLASSES):
            dcs += [[i / 4, CLS_COL[s]], [(i + 1) / 4, CLS_COL[s]]]
        fig.add_trace(go.Surface(x=LG, y=RG, z=np.full_like(L, floor).T, surfacecolor=win.T.astype(float),
                                 colorscale=dcs, cmin=-0.5, cmax=3.5, showscale=False, opacity=0.6,
                                 hoverinfo="skip"), 1, k + 1)
        for s in CLASSES:
            Z = np.where(F[s] <= 4.5, F[s], np.nan).T
            fig.add_trace(go.Surface(x=LG, y=RG, z=Z, colorscale=[[0, CLS_COL[s]], [1, CLS_COL[s]]],
                                     showscale=False, opacity=0.55, name=NAMES[s], showlegend=(k == 0),
                                     hovertemplate=NAMES[s] + "<br>λ %{x:.2f}<br>r %{y:.2f}<br>cost %{z:.2f}<extra></extra>"),
                          1, k + 1)
        zs = [F[s][np.argmin(abs(LG - lam)), np.argmin(abs(RG - r0))] for s in CLASSES]
        fig.add_trace(go.Scatter3d(x=[lam, lam], y=[r0, r0], z=[floor, max(z for z in zs if z <= 4.5)],
                                   mode="lines", line=dict(color=INK, width=4), showlegend=False,
                                   hoverinfo="skip"), 1, k + 1)
        fig.add_trace(go.Scatter3d(x=[lam] * 4, y=[r0] * 4, z=zs, mode="markers",
                                   marker=dict(size=4, color=[CLS_COL[s] for s in CLASSES],
                                               line=dict(color=INK, width=1)),
                                   showlegend=False, text=[NAMES[s] for s in CLASSES],
                                   hovertemplate="fitted prices<br>%{text}: %{z:.2f}<extra></extra>"), 1, k + 1)
    axes = dict(xaxis_title="price per group, λ", yaxis_title="price of 2nd level, r", zaxis_title="total cost",
                zaxis_range=[-0.6, 4.5], camera=dict(eye=dict(x=-1.5, y=-1.6, z=0.8)))
    fig.update_layout(scene=axes, scene2=axes, height=560, margin=dict(l=0, r=0, t=40, b=0),
                      font=dict(family="Inter, sans-serif", size=11, color=INK),
                      legend=dict(orientation="h", x=0.5, xanchor="center", y=0.02))
    fig.update_annotations(font_size=11)
    fig.write_html(OUT / "yang_landscape.html", include_plotlyjs="cdn", full_html=True)
    print("wrote yang_landscape_{slice,3d}.png and yang_landscape.html")


if __name__ == "__main__":
    main()
