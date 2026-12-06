"""
One sample animation per motion structure (I, G, C, H): an Exp 1 scene of that structure
on which participant and model both answered correctly.

Left, four panels: the same moving dots, each with one interpretation drawn on top as a
fixed diagram (independent of the model's fit):
    I  no links: every dot moves on its own
    G  equal links between all three dots: one shared motion
    C  a bold link on one pair; the third dot on its own
    H  thin links between all three (shared global motion) plus the bold pair link
  The pair in C and H is the pair whose velocities are most correlated over the scene
  (always dots 1+2 in C and H scenes).
  black frame = the true structure of the scene
  blue fill   = the model's current most probable report
Right: P(report) for each structure. Blue = model on this scene, updating as evidence
  accumulates. Orange = participants' final reports on all Exp 1 scenes of this structure:
  mean over the 12 participants, error bars +- 1 s.e.m. across participants.

Usage: python3 scripts/summary_animation.py [timecourse.json]
Writes output/anim/sample_<structure>.mp4.
"""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.animation import FFMpegWriter  # noqa: E402
from matplotlib.patches import Patch, Rectangle  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from human_targets import INK, INK2, NAMES, STRUCTS  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "output" / "anim"
DOT_COLORS = ["#00b894", "#f2a600", "#6a4ce2"]
BLUE, ORANGE = "#257de0", "#f47230"
BLUE_TINT = "#e3effc"
PAIRS = {1: (0, 1), 2: (1, 2), 3: (0, 2)}
FPS = 50
HOLD = 1.5
# one scene per case, in this order
CASES = ["agree:I", "agree:G", "agree:C", "agree:H"]


def human_by_structure():
    """Per true structure: mean and s.e.m. across participants of P(report)."""
    rows = json.load(open(ROOT / "data" / "yang2021" / "exp1.json"))
    pids = sorted({r["pid"] for r in rows})
    out = {}
    for s in STRUCTS:
        per = np.array([[np.mean([r["choice"] == c for r in rows if r["pid"] == p and r["ground_truth"] == s])
                         for c in STRUCTS] for p in pids])
        out[s] = (per.mean(0), per.std(0, ddof=1) / np.sqrt(len(pids)))
    return out


def choose(trials):
    picked = []
    for case in CASES:
        if case.startswith("agree:"):
            s = case.split(":")[1]
            c = [t for t in trials if t["label"] == "agree" and t["truth"] == s]
            # prefer scenes the participant got right on both presentations
            c.sort(key=lambda t: -sum(x == s for x in t["person_choices"]))
        else:
            c = [t for t in trials if t["label"] == case]
        if c:
            picked.append(c[0])
    return picked


class Panel:
    def __init__(self, fig, rect, cls):
        self.cls = cls
        self.ax = fig.add_axes(rect)
        ax = self.ax
        ax.set_xlim(-1.3, 1.3)
        ax.set_ylim(-1.3, 1.45)
        ax.set_aspect("equal")
        ax.set_xticks([])
        ax.set_yticks([])
        self.bg = ax.add_patch(Rectangle((-1.3, -1.3), 2.6, 2.75, color="white", zorder=0))
        ax.add_patch(plt.Circle((0, 0), 1, fill=False, color="#e5e5e5", lw=1, zorder=1))
        ax.text(0, 1.3, f"{cls}  {NAMES[cls]}", ha="center", va="center", fontsize=10, color=INK)
        self.glob = [ax.plot([], [], color="#9c9c9c", lw=0, solid_capstyle="round", zorder=2)[0]
                     for _ in range(3)]
        self.pair = ax.plot([], [], color=INK, lw=0, solid_capstyle="round", zorder=3)[0]
        self.dots = ax.scatter([0] * 3, [0] * 3, s=110, c=DOT_COLORS, zorder=4,
                               edgecolors="white", linewidths=1.2)

    def frame(self, is_truth, is_model):
        for s in self.ax.spines.values():
            s.set_color(INK if is_truth else "#d0d0d0")
            s.set_linewidth(3 if is_truth else 0.8)

    def draw(self, xy, pair, is_model):
        self.dots.set_offsets(xy)
        self.bg.set_color(BLUE_TINT if is_model else "white")
        glob_w = {"I": 0, "G": 4, "C": 0, "H": 2}[self.cls]
        for line, (i, j) in zip(self.glob, [(0, 1), (1, 2), (0, 2)]):
            line.set_data([xy[i, 0], xy[j, 0]], [xy[i, 1], xy[j, 1]])
            line.set_linewidth(glob_w)
        if self.cls in ("C", "H"):
            i, j = pair
            self.pair.set_data([xy[i, 0], xy[j, 0]], [xy[i, 1], xy[j, 1]])
            self.pair.set_linewidth(6)
        else:
            self.pair.set_linewidth(0)


def main(tc_path):
    data = json.load(open(tc_path))
    scenes = choose(data["trials"])
    human_rates = human_by_structure()
    fig = plt.figure(figsize=(11.2, 5.2))
    panels = {}
    W, H = 0.205, 0.44
    for k, cls in enumerate(STRUCTS):
        r, c = divmod(k, 2)
        panels[cls] = Panel(fig, [0.02 + c * (W + 0.015), 0.52 - r * (H + 0.03), W, H], cls)

    bx = fig.add_axes([0.56, 0.15, 0.40, 0.70])
    xs = np.arange(4)
    mbars = bx.bar(xs - 0.19, [0] * 4, width=0.36, color=BLUE)
    hbars = bx.bar(xs + 0.19, [0] * 4, width=0.36, color=ORANGE)
    bx.set_xticks(xs, [f"{s}\n{NAMES[s]}" for s in STRUCTS], fontsize=9)
    bx.set_ylim(0, 1.05)
    bx.set_ylabel("P(report)")
    bx.spines[["top", "right"]].set_visible(False)
    bx.grid(axis="y", color="#e5e5e5", lw=0.8)
    bx.set_axisbelow(True)
    bx.legend(handles=[Patch(color=BLUE, label="optimization choices"),
                       Patch(facecolor="white", edgecolor=INK, lw=2.5, label="ground truth"),
                       Patch(color=ORANGE, label="participant final choices (± s.e.m.)"),
                       Patch(color=BLUE_TINT, label="model current choice")],
              loc="lower left", fontsize=8, frameon=False, bbox_to_anchor=(-0.02, 1.0), ncol=2,
              columnspacing=1.0, handlelength=1.4)
    clock = fig.text(0.235, 0.015, "", ha="center", color=INK2, fontsize=9)

    for tr in scenes:
        path = OUT / f"sample_{tr['truth']}.mp4"
        writer = FFMpegWriter(fps=FPS, bitrate=2400)
        with writer.saving(fig, str(path), dpi=110):
            t = np.array(tr["t"])
            phi = np.array(tr["phi"])
            st_t = np.array([s["t"] for s in tr["steps"]])
            v = np.diff(phi, axis=0)
            cc = np.corrcoef(v.T)
            pair = max([(0, 1), (1, 2), (0, 2)], key=lambda p: cc[p])
            human, human_se = human_rates[tr["truth"]]
            for p in panels.values():
                p.frame(p.cls == tr["truth"], False)
            for b, h in zip(hbars, human):
                b.set_height(h)
            eb = bx.errorbar(xs + 0.19, human, yerr=human_se, fmt="none", ecolor=INK, elinewidth=1.5,
                             capsize=3, zorder=5)
            for f in range(len(t) + int(HOLD * FPS)):
                k = min(f, len(t) - 1)
                xy = np.c_[np.cos(phi[k]), np.sin(phi[k])]
                s = np.searchsorted(st_t, t[k], side="right") - 1
                step = tr["steps"][s] if s >= 0 else None
                probs = step["probs"] if step else [0.25] * 4
                pick = STRUCTS[int(np.argmax(probs))] if step else None
                for cls, p in panels.items():
                    p.draw(xy, pair, cls == pick)
                for b, v in zip(mbars, probs):
                    b.set_height(v if step else 0)
                clock.set_text(f"{t[k]:.2f} s")
                writer.grab_frame()
        eb.remove()
        print("wrote", path, f"(trial {tr['trial']}, participant: {tr['person_choices']})")
    plt.close(fig)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else ROOT / "output/model/innovation_gls/timecourse.json")
