"""
Label perceived groups in Boids scenes (one observer).

    python3 scripts/boids_label.py [--name p1] [--n 104] [--speed 1.0]

Each scene loops a few seconds of flock motion, in real time, around one of the model's
evidence windows (output/boids/*.json). Label while it moves (or pause with space):

  drag      lasso a group: the birds inside (and just outside the line) become a new
            group; birds already in another group move to the new one
  click     on a bird: put it in a group of its own (click again: back to the rest)
  gray      birds not in any group are one group together ("the rest")
  u / c     undo the last change / clear the whole timeline
  a         save this grouping as one interpretation and start another (if you can see
            the scene more than one way)
  Enter     save and go to the next scene (a single flock: just press Enter)
  space     pause / play       + / -   faster / slower       q   save and quit

Groupings can change over time (keyframes). Every change applies from the moment it is
made onward, so to show a flock splitting, leave it as one group early in the loop and
lasso the splinter at the moment you see it break away (pause with space to pick the
moment). Before your first change everything is one group: if you see groups from the
very start, label them at the start of the loop. On the next loop the colors replay your
timeline. Groups stay attached to the birds as they move.

Saves one JSON line per scene to data/boids_labels/<name>.jsonl:
    run, t (the scene's window), clip [t0, t1] (simulation seconds shown),
    interpretations [{keyframes: [{t, groups}], groups (final state)}], rt, when.
Rerunning resumes where you stopped. Trials are a fixed random sample of windows.
"""
import argparse
import json
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.collections import LineCollection
from matplotlib.path import Path as MPath
from matplotlib.widgets import LassoSelector

ROOT = Path(__file__).resolve().parent.parent
RUNS = ROOT / "output" / "boids"
OUT = ROOT / "data" / "boids_labels"
COLS = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647", "#8c564b"]
REST = "#8a8a8a"
INK = "#191919"
BEFORE, AFTER = 2.5, 1.0   # seconds of motion before / after the scene's window
TRAIL = 0.4                # seconds of trail behind each bird
NEAR = 0.9                 # lasso also takes birds this close to its line (world units)
CLICK = 1.2                # a click selects the nearest bird within this distance


def trial_list(n):
    rng = np.random.default_rng(2026)
    cands = []
    for f in sorted(RUNS.glob("*_s*.json")):
        d = json.load(open(f))
        for w in d["windows"]:
            if w["t"] >= 2.0:
                cands.append((f.stem, w["t"]))
    idx = rng.choice(len(cands), size=min(n, len(cands)), replace=False)
    return [cands[i] for i in idx]


def positions(d):
    N = len(d["label"])
    return np.array(d["P"]).reshape(-1, 2, N).transpose(0, 2, 1)


class Labeler:
    def __init__(self, trials, out_path, speed=1.0):
        self.trials, self.out_path, self.speed = trials, out_path, speed
        done = set()
        if out_path.exists():
            for line in open(out_path):
                r = json.loads(line)
                done.add((r["run"], round(r["t"], 3)))
        self.todo = [tr for tr in trials if (tr[0], round(tr[1], 3)) not in done]
        self.n_done = len(trials) - len(self.todo)
        self.cache = {}
        self.fig, self.ax = plt.subplots(figsize=(9, 9.6))
        self.fig.subplots_adjust(left=0.02, right=0.98, bottom=0.02, top=0.9)
        self.head = self.fig.text(0.5, 0.965, "", ha="center", va="center", fontsize=12, color=INK)
        self.help = self.fig.text(0.5, 0.925, "drag = lasso a group · click a bird = on its own · changes apply from this moment on\n"
                                  "u undo · c clear · a = another interpretation · Enter = next · space pause · +/- speed · q quit",
                                  ha="center", va="center", fontsize=9.5, color="#666666")
        self.fig.canvas.mpl_connect("key_press_event", self.on_key)
        self.fig.canvas.mpl_connect("button_press_event", self.on_press)
        self.fig.canvas.mpl_connect("button_release_event", self.on_release)
        self.drag_t0 = None
        self.lasso = LassoSelector(self.ax, onselect=self.on_lasso, useblit=True,
                                   props=dict(color=INK, lw=1.5))
        self.timer = self.fig.canvas.new_timer(interval=30)
        self.timer.add_callback(self.tick)
        self.ax.set_aspect("equal")
        self.ax.set_xticks([])
        self.ax.set_yticks([])
        for s in self.ax.spines.values():
            s.set_color("#e5e5e5")
        self.trails = LineCollection([], colors="#c8c8c8", linewidths=1.3, zorder=1)
        self.ax.add_collection(self.trails)
        self.dots = self.ax.scatter([], [], s=60, edgecolors="white", linewidths=0.8, zorder=3)
        self.pred, = self.ax.plot([], [], "x", color="#ec4647", ms=12, mew=3, zorder=4)
        self.next_trial()
        self.timer.start()

    # ---------------------------------------------------------------- scenes
    def run(self, name):
        if name not in self.cache:
            d = json.load(open(RUNS / f"{name}.json"))
            self.cache = {name: (d, positions(d))}
        return self.cache[name]

    def next_trial(self):
        if not self.todo:
            self.timer.stop()
            self.head.set_text(f"All {len(self.trials)} scenes labeled. Thank you! Close the window.")
            self.dots.set_offsets(np.empty((0, 2)))
            self.trails.set_segments([])
            self.pred.set_data([], [])
            self.fig.canvas.draw_idle()
            return
        self.cur = self.todo[0]
        d, P = self.run(self.cur[0])
        self.dt, self.P, self.PRED = d["dt"], P, d["PRED"]
        self.N = P.shape[1]
        fw = int(round(self.cur[1] / self.dt))
        self.f0 = max(int(round(TRAIL / self.dt)) + 1, fw - int(round(BEFORE / self.dt)))
        self.f1 = min(P.shape[0] - 1, fw + int(round(AFTER / self.dt)))
        clip = P[self.f0:self.f1 + 1]
        c = clip.reshape(-1, 2).mean(0)
        half = max(np.abs(clip - c).max() + 2.0, 8.0)
        self.ax.set_xlim(c[0] - half, c[0] + half)
        self.ax.set_ylim(c[1] - half, c[1] + half)
        self.keys = {}                          # frame -> group id per bird (-1 = the rest)
        self.history = []
        self.interps = []
        self.next_id = 0
        self.paused = False
        self.clock0, self.pause_f = time.time(), None
        self.t_start = time.time()
        self.f = self.f0
        self.draw()

    # ---------------------------------------------------------------- motion
    def on_press(self, e):
        if e.inaxes is self.ax and self.drag_t0 is None:
            self.drag_t0 = time.time()                         # hold the birds still while drawing

    def on_release(self, e):
        if self.drag_t0 is not None:
            self.clock0 += time.time() - self.drag_t0          # resume from the same moment
            self.drag_t0 = None

    def frame_now(self):
        if self.paused or self.drag_t0 is not None:
            return self.f
        n = self.f1 - self.f0 + 1
        k = int((time.time() - self.clock0) * self.speed / self.dt)
        return self.f0 + k % n

    def tick(self):
        if not self.todo:
            return
        f = self.frame_now()
        if f != self.f:
            self.f = f
            self.draw()

    def draw(self):
        f, nt = self.f, int(round(TRAIL / self.dt))
        self.dots.set_offsets(self.P[f])
        seg = self.P[f - nt:f + 1]
        self.trails.set_segments([seg[:, i, :] for i in range(self.N)])
        pr = self.PRED[f]
        self.pred.set_data([pr[0]] if pr else [], [pr[1]] if pr else [])
        self.recolor(draw=False)
        self.fig.canvas.draw_idle()

    def recolor(self, draw=True):
        lab = self.lab
        used = sorted(set(lab[lab >= 0]))
        self.dots.set_facecolors([REST if g < 0 else COLS[g % len(COLS)] for g in lab])
        n = len(used) + (np.any(lab < 0))
        extra = f"   ·   {len(self.keys)} change(s)" if self.keys else ""
        extra += f"   ·   {len(self.interps)} interpretation(s) saved" if self.interps else ""
        state = "   ·   paused" if self.paused else ("" if self.speed == 1 else f"   ·   speed ×{self.speed:g}")
        self.head.set_text(f"scene {self.n_done + 1} of {len(self.trials)}   ·   {n} group{'s' if n != 1 else ''} now"
                           f"{extra}{state}")
        if draw:
            self.fig.canvas.draw_idle()

    # ---------------------------------------------------------------- input
    @property
    def lab(self):
        """Grouping in force at the current frame: the latest keyframe at or before it."""
        ks = [k for k in self.keys if k <= self.f]
        return self.keys[max(ks)] if ks else np.full(self.N, -1)

    def new_id(self):
        self.next_id += 1
        return self.next_id

    def edit(self, new_lab):
        self.history.append(dict(self.keys))
        self.keys = dict(self.keys)
        self.keys[self.f] = new_lab
        self.recolor()

    def on_lasso(self, verts):
        p = self.P[self.f]
        v = np.array(verts)
        if len(v) < 4 or np.ptp(v, 0).max() < CLICK:           # a click
            c = v.mean(0)
            dist = np.linalg.norm(p - c, axis=1)
            i = int(dist.argmin())
            if dist[i] > CLICK:
                return
            cur = self.lab
            new = cur.copy()
            if cur[i] >= 0 and np.sum(cur == cur[i]) == 1:
                new[i] = -1                                    # was alone: back to the rest
            else:
                new[i] = self.new_id()
            self.edit(new)
            return
        inside = MPath(v).contains_points(p)
        near = np.min(np.linalg.norm(p[:, None, :] - v[None, :, :], axis=2), axis=1) < NEAR
        sel = inside | near
        if sel.any():
            new = self.lab.copy()
            new[sel] = self.new_id()
            self.edit(new)

    def on_key(self, e):
        k = e.key
        if k == "q":
            plt.close(self.fig)
        elif k == " ":
            if self.paused:
                self.clock0 = time.time() - (self.f - self.f0) * self.dt / self.speed
            self.paused = not self.paused
            self.recolor()
        elif k in ("+", "="):
            self.set_speed(min(self.speed * 1.25, 3.0))
        elif k == "-":
            self.set_speed(max(self.speed / 1.25, 0.25))
        elif k == "u" and self.history:
            self.keys = self.history.pop()
            self.recolor()
        elif k == "c" and self.keys:
            self.history.append(dict(self.keys))
            self.keys = {}
            self.recolor()
        elif k == "a":
            self.store_interp()
            self.keys, self.history = {}, []
            self.recolor()
        elif k == "enter":
            if not self.interps or self.keys:
                self.store_interp()
            self.save()

    def set_speed(self, s):
        f = self.f
        self.speed = round(s, 3)
        self.clock0 = time.time() - (f - self.f0) * self.dt / self.speed
        self.recolor()

    @staticmethod
    def partition(lab):
        groups = [list(map(int, np.where(lab == g)[0] + 1)) for g in sorted(set(lab[lab >= 0]))]
        rest = list(map(int, np.where(lab < 0)[0] + 1))
        return groups + ([rest] if rest else [])

    def store_interp(self):
        keys = [{"t": round(f * self.dt, 3), "groups": self.partition(self.keys[f])} for f in sorted(self.keys)]
        final = keys[-1]["groups"] if keys else [list(range(1, self.N + 1))]
        self.interps.append({"keyframes": keys, "groups": final, "n_groups": len(final)})

    def save(self):
        rec = {"run": self.cur[0], "t": self.cur[1],
               "clip": [round(self.f0 * self.dt, 3), round(self.f1 * self.dt, 3)], "interpretations": self.interps,
               "rt": round(time.time() - self.t_start, 2), "when": time.strftime("%Y-%m-%d %H:%M:%S")}
        with open(self.out_path, "a") as f:
            f.write(json.dumps(rec) + "\n")
        self.todo.pop(0)
        self.n_done += 1
        self.next_trial()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", default="p1")
    ap.add_argument("--n", type=int, default=104)
    ap.add_argument("--speed", type=float, default=1.0)
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    lab = Labeler(trial_list(a.n), OUT / f"{a.name}.jsonl", a.speed)
    plt.show()
    return lab


if __name__ == "__main__":
    main()
