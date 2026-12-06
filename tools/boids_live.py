"""
Live view of experiments/boids_stream.jl.

    julia -t 2 --project=. experiments/boids_stream.jl | python3 tools/boids_live.py

Left:  birds colored by their current physical group (connected through near neighbors).
Right: the model's latest percept. Each bird gets the color of its smallest perceived
       group; a perceived group takes the color of the physical group most of its birds
       are in (gray if it spans several, white if the bird is in no group). Same colors
       left and right = the model agrees with the physical grouping.
Close the window or Ctrl-C to stop. --save FILE also writes every frame's line to FILE.
"""
import argparse
import json
import sys
import threading

import matplotlib.pyplot as plt
import numpy as np

COLS = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
MIXED, NONE, LONE, INK = "#9c9c9c", "#ffffff", "#5a5a5a", "#191919"

latest = {"frame": None}


def reader(save):
    out = open(save, "w") if save else None
    for line in sys.stdin:
        if out:
            out.write(line)
        try:
            latest["frame"] = json.loads(line)
        except json.JSONDecodeError:
            continue
    latest["eof"] = True


def colors(fr, prev_map):
    phys = np.array(fr["physical"])
    # stable colors for physical groups: keep a group's color if it shares most birds with
    # the group that had that color last frame
    sizes = {c: int(np.sum(phys == c)) for c in set(phys)}
    order = sorted(sizes, key=lambda c: -sizes[c])
    cmap, used = {}, set()
    for c in order:
        if sizes[c] == 1:
            cmap[c] = LONE
            continue
        members = set(np.where(phys == c)[0])
        best = max(((len(members & m), col) for col, m in prev_map.items() if col not in used),
                   default=(0, None))
        col = best[1] if best[0] > 0 else next(x for x in COLS if x not in used)
        cmap[c] = col
        used.add(col)
    new_map = {cmap[c]: set(np.where(phys == c)[0]) for c in order if sizes[c] > 1}
    left = [cmap[c] for c in phys]
    fin = np.array(fr["finest"]) if fr["finest"] else np.zeros(len(phys), int)
    right = np.array([NONE] * len(phys), dtype=object)
    for g, members in enumerate(fr["groups"], start=1):
        m = np.array(members) - 1
        mine = np.where(fin == g)[0]
        if len(mine) == 0:
            continue
        comps, cnt = np.unique(phys[m], return_counts=True)
        top = comps[np.argmax(cnt)]
        right[mine] = cmap[top] if cnt.max() / len(m) >= 0.8 and sizes[top] > 1 else MIXED
    return left, list(right), new_map


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--save", default=None)
    a = ap.parse_args()
    threading.Thread(target=reader, args=(a.save,), daemon=True).start()
    plt.ion()
    fig, axes = plt.subplots(1, 2, figsize=(11, 5.5))
    scs = []
    for ax, title in zip(axes, ["physical groups (near-neighbor chains)", "model percept"]):
        ax.set_aspect("equal")
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_title(title, fontsize=10)
        scs.append(ax.scatter([], [], s=22, linewidths=0.7))
    preds = [ax.plot([], [], "x", color=INK, ms=9, mew=2)[0] for ax in axes]
    info = fig.text(0.5, 0.02, "", ha="center", fontsize=9, color="#666666")
    prev_map, half = {}, 10.0
    while plt.fignum_exists(fig.number) and not latest.get("eof"):
        fr = latest["frame"]
        if fr is not None:
            P = np.array(fr["pos"])
            cen = P.mean(0)
            half = 0.9 * half + 0.1 * max(np.abs(P - cen).max() + 3, 8)
            left, right, prev_map = colors(fr, prev_map)
            for ax, sc, col, pr in zip(axes, scs, (left, right), preds):
                sc.set_offsets(P)
                sc.set_facecolors(col)
                sc.set_edgecolors([INK if c == NONE else "white" for c in col])
                ax.set_xlim(cen[0] - half, cen[0] + half)
                ax.set_ylim(cen[1] - half, cen[1] + half)
                p = fr.get("predator")
                pr.set_data([p[0]] if p else [], [p[1]] if p else [])
            if fr["solve_s"] is None:      # first solve still running
                info.set_text(f"t = {fr['t']:.1f} s   ·   waiting for the first percept")
            else:
                info.set_text(f"t = {fr['t']:.1f} s   ·   percept from evidence {fr['percept_age']:.2f} s old"
                              f"   ·   last solve {fr['solve_s']:.2f} s   ·   {len(fr['groups'])} perceived groups")
        plt.pause(0.04)


if __name__ == "__main__":
    main()
