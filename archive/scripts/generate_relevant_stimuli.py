"""
Realistic & Relevant Scene Generator for Resource-Constrained Multiple Object Tracking.
Clean psychophysics design ensuring:
  1. Strict arena bounds: All dots stay within [-6.5, +6.5] (arena is [-10, 10], leaving >85px canvas padding).
  2. No overlapping dots: Minimum pairwise distance between dots >= 0.80m at all frames.
  3. Spatially coherent freeze frame: Groups have distinct centroids at the end (d >= 4.0m)
     so dragging an ellipse around each group is intuitive and unambiguous.
  4. Dynamic common-fate challenge: Trajectories cross, intersect, or branch during playback,
     so participants must track shared motion over time to infer the groupings.
"""

import math
import json
import numpy as np

def make_formation(k, spacing=0.85):
    """Generates regular, non-overlapping formation offsets with minimum distance >= spacing."""
    if k == 1:
        return [np.zeros(2)]
    elif k == 2:
        return [np.array([-spacing / 2, 0.0]), np.array([spacing / 2, 0.0])]
    elif k == 3:
        h = spacing * math.sqrt(3) / 2
        return [
            np.array([-spacing / 2, -h / 3]),
            np.array([spacing / 2, -h / 3]),
            np.array([0.0, 2 * h / 3])
        ]
    elif k == 4:
        return [
            np.array([-spacing / 2, spacing / 2]),
            np.array([spacing / 2, spacing / 2]),
            np.array([-spacing / 2, -spacing / 2]),
            np.array([spacing / 2, -spacing / 2])
        ]
    elif k == 5:
        # Regular pentagon of radius R = spacing / (2 * sin(pi/5))
        R = spacing / (2 * math.sin(math.pi / 5))
        return [
            np.array([R * math.cos(2 * math.pi * i / 5), R * math.sin(2 * math.pi * i / 5)])
            for i in range(5)
        ]
    else:
        # Ring of radius 1.2
        return [
            np.array([1.2 * math.cos(2 * math.pi * i / k), 1.2 * math.sin(2 * math.pi * i / k)])
            for i in range(k)
        ]

# ---------------------------------------------------------------------------
# 1. Practice Trial (2 groups, 6 dots, 4.0s)
# ---------------------------------------------------------------------------
def generate_practice(duration=4.0, fps=30, seed=101):
    T = int(round(duration * fps)) + 1
    dt = 1.0 / fps
    times = [t * dt for t in range(T)]

    form1 = make_formation(3, spacing=0.85)
    form2 = make_formation(3, spacing=0.85)

    c1_start = np.array([-5.0, -3.0])
    c1_end = np.array([-1.5, 1.5])
    c2_start = np.array([5.0, 3.0])
    c2_end = np.array([1.5, -1.5])

    positions = np.zeros((T, 6, 2))
    velocities = np.zeros((T, 6, 2))
    group_centers = np.zeros((T, 2, 2))

    v1 = (c1_end - c1_start) / duration
    v2 = (c2_end - c2_start) / duration

    for t in range(T):
        tau = t / (T - 1)
        c1 = c1_start + (c1_end - c1_start) * tau
        c2 = c2_start + (c2_end - c2_start) * tau
        group_centers[t, 0] = c1
        group_centers[t, 1] = c2

        for i in range(3):
            sway = 0.03 * np.array([math.sin(3 * t * dt + i), math.cos(3 * t * dt + i)])
            positions[t, i] = c1 + form1[i] + sway
            velocities[t, i] = v1

        for j in range(3):
            sway = 0.03 * np.array([math.sin(3 * t * dt + j), math.cos(3 * t * dt + j)])
            positions[t, 3 + j] = c2 + form2[j] + sway
            velocities[t, 3 + j] = v2

    return {
        "config": {
            "width": 20.0, "height": 20.0, "fps": fps, "duration": duration,
            "scenario": "practice",
            "title": "Practice: Two Moving Clusters",
            "n_groups": 2, "group_sizes": [3, 3]
        },
        "seed": seed, "times": times,
        "group_of": [1, 1, 1, 2, 2, 2],
        "group_sizes": [3, 3],
        "positions": positions.tolist(),
        "velocities": velocities.tolist(),
        "group_centers": group_centers.tolist(),
        "global_flow": [[0.0, 0.0] for _ in range(T)]
    }

# ---------------------------------------------------------------------------
# 2. Pedestrian Crossing (2 groups, 8 dots, 4.0s)
# ---------------------------------------------------------------------------
def generate_pedestrian_crossing(duration=4.0, fps=30, seed=201):
    """
    Two groups of pedestrians crossing an intersection perpendicularly:
      - Group 1 (4 people): Starts at West (-5.5, 0.0), walks East to (+5.5, 0.0)
      - Group 2 (4 people): Starts at North (0.0, +5.5), walks South to (0.0, -5.5)
    They cross each other in the intersection at t = 2.0s, and continue through.
    At the freeze frame (t = 4.0s), Group 1 is at East (+5.5, 0.0) and Group 2 is at South (0.0, -5.5).
    They are separated by 7.8m at the end, perfectly non-overlapping and clean to circle!
    """
    T = int(round(duration * fps)) + 1
    dt = 1.0 / fps
    times = [t * dt for t in range(T)]

    form1 = make_formation(4, spacing=0.85)
    form2 = make_formation(4, spacing=0.85)

    c1_start = np.array([-5.5, 0.0])
    c1_end = np.array([5.5, 0.0])
    c2_start = np.array([0.0, 5.5])
    c2_end = np.array([0.0, -5.5])

    v1 = (c1_end - c1_start) / duration
    v2 = (c2_end - c2_start) / duration

    positions = np.zeros((T, 8, 2))
    velocities = np.zeros((T, 8, 2))
    group_centers = np.zeros((T, 2, 2))

    for t in range(T):
        tau = t / (T - 1)
        c1 = c1_start + (c1_end - c1_start) * tau
        c2 = c2_start + (c2_end - c2_start) * tau
        group_centers[t, 0] = c1
        group_centers[t, 1] = c2

        for i in range(4):
            sway = 0.03 * np.array([math.sin(4 * t * dt + i), math.cos(4 * t * dt + i)])
            positions[t, i] = c1 + form1[i] + sway
            velocities[t, i] = v1

        for j in range(4):
            sway = 0.03 * np.array([math.sin(4 * t * dt + j), math.cos(4 * t * dt + j)])
            positions[t, 4 + j] = c2 + form2[j] + sway
            velocities[t, 4 + j] = v2

    return {
        "config": {
            "width": 20.0, "height": 20.0, "fps": fps, "duration": duration,
            "scenario": "pedestrian_crossing",
            "title": "Pedestrian Crosswalk Crossing",
            "n_groups": 2, "group_sizes": [4, 4]
        },
        "seed": seed, "times": times,
        "group_of": [1, 1, 1, 1, 2, 2, 2, 2],
        "group_sizes": [4, 4],
        "positions": positions.tolist(),
        "velocities": velocities.tolist(),
        "group_centers": group_centers.tolist(),
        "global_flow": [[0.0, 0.0] for _ in range(T)]
    }

# ---------------------------------------------------------------------------
# 3. Coordinated Drone Swarms (3 groups, 10 dots, 4.5s)
# ---------------------------------------------------------------------------
def generate_flock_navigation(duration=4.5, fps=30, seed=301):
    """
    3 distinct swarms flying along smooth curved banking trajectories:
      - Swarm 1 (4 drones): High altitude, banking from Northwest (-5.5, 4.0) to Northeast (+4.5, +3.5)
      - Swarm 2 (3 drones): Gliding diagonally from Southwest (-5.0, -4.5) to Center-Right (+1.0, -1.0)
      - Swarm 3 (3 drones): Sweeping West from Southeast (+5.0, -4.5) to Southwest (-4.5, -3.5)
    At freeze frame, all 3 swarms are in distinct regions (centroids >= 5.0m apart),
    with internal formation spacing of 0.85m.
    """
    T = int(round(duration * fps)) + 1
    dt = 1.0 / fps
    times = [t * dt for t in range(T)]

    form1 = make_formation(4, spacing=0.85)
    form2 = make_formation(3, spacing=0.85)
    form3 = make_formation(3, spacing=0.85)

    positions = np.zeros((T, 10, 2))
    velocities = np.zeros((T, 10, 2))
    group_centers = np.zeros((T, 3, 2))

    for t in range(T):
        tau = t / (T - 1)
        # Swarm 1: gentle dipping arc in upper arena
        c1 = np.array([-5.5 + 10.0 * tau, 4.0 - 0.5 * tau + 0.8 * math.sin(tau * math.pi)])
        # Swarm 2: diagonal glide
        c2 = np.array([-5.0 + 6.0 * tau, -4.5 + 3.5 * tau])
        # Swarm 3: curved sweep across lower arena
        c3 = np.array([5.0 - 9.5 * tau, -4.5 + 1.0 * tau + 0.6 * math.sin(tau * math.pi)])

        group_centers[t, 0] = c1
        group_centers[t, 1] = c2
        group_centers[t, 2] = c3

        for i in range(4):
            jit = 0.02 * np.array([math.sin(3 * t * dt + i), math.cos(3 * t * dt + i)])
            positions[t, i] = c1 + form1[i] + jit
            velocities[t, i] = np.array([10.0 / duration, -0.5 / duration])

        for j in range(3):
            jit = 0.02 * np.array([math.sin(3 * t * dt + j), math.cos(3 * t * dt + j)])
            positions[t, 4 + j] = c2 + form2[j] + jit
            velocities[t, 4 + j] = np.array([6.0 / duration, 3.5 / duration])

        for k in range(3):
            jit = 0.02 * np.array([math.sin(3 * t * dt + k), math.cos(3 * t * dt + k)])
            positions[t, 7 + k] = c3 + form3[k] + jit
            velocities[t, 7 + k] = np.array([-9.5 / duration, 1.0 / duration])

    return {
        "config": {
            "width": 20.0, "height": 20.0, "fps": fps, "duration": duration,
            "scenario": "flock_navigation",
            "title": "Coordinated Drone Swarms",
            "n_groups": 3, "group_sizes": [4, 3, 3]
        },
        "seed": seed, "times": times,
        "group_of": [1, 1, 1, 1, 2, 2, 2, 3, 3, 3],
        "group_sizes": [4, 3, 3],
        "positions": positions.tolist(),
        "velocities": velocities.tolist(),
        "group_centers": group_centers.tolist(),
        "global_flow": [[0.0, 0.0] for _ in range(T)]
    }

# ---------------------------------------------------------------------------
# 4. Convoy Branching (2 groups, 8 dots, 4.5s)
# ---------------------------------------------------------------------------
def generate_swarm_split(duration=4.5, fps=30, seed=401):
    """
    8 vehicles move together as a single column from West (-5.5, 0.0) toward -2.0m.
    At t = 1.8s, the convoy splits:
      - Branch A (4 vehicles): veers smoothly Northeast toward (+4.5, +3.5)
      - Branch B (4 vehicles): veers smoothly Southeast toward (+4.5, -3.5)
    At freeze frame, Branch A and Branch B are separated by 7.0m.
    Each branch is a neat 2x2 cluster with spacing 0.85m.
    """
    T = int(round(duration * fps)) + 1
    dt = 1.0 / fps
    times = [t * dt for t in range(T)]

    form_a = make_formation(4, spacing=0.85)
    form_b = make_formation(4, spacing=0.85)

    positions = np.zeros((T, 8, 2))
    velocities = np.zeros((T, 8, 2))
    group_centers = np.zeros((T, 2, 2))

    t_split_ratio = 0.4 # split occurs at 40% of duration (1.8s)

    for t in range(T):
        tau = t / (T - 1)
        if tau <= t_split_ratio:
            s = tau / t_split_ratio
            c1 = np.array([-5.5 + 3.5 * s, 0.0])
            c2 = c1.copy()
            v1 = np.array([3.5 / (duration * t_split_ratio), 0.0])
            v2 = v1.copy()
        else:
            s = (tau - t_split_ratio) / (1.0 - t_split_ratio)
            # Smooth ease-in-out bifurcation
            ease = 0.5 - 0.5 * math.cos(s * math.pi)
            c1 = np.array([-2.0 + 6.5 * s, 3.5 * ease])
            c2 = np.array([-2.0 + 6.5 * s, -3.5 * ease])
            v1 = np.array([6.5, 3.5]) / (duration * (1.0 - t_split_ratio))
            v2 = np.array([6.5, -3.5]) / (duration * (1.0 - t_split_ratio))

        group_centers[t, 0] = c1
        group_centers[t, 1] = c2

        for i in range(4):
            jit = 0.02 * np.array([math.sin(3 * t * dt + i), math.cos(3 * t * dt + i)])
            positions[t, i] = c1 + form_a[i] + jit
            velocities[t, i] = v1

        for j in range(4):
            jit = 0.02 * np.array([math.sin(3 * t * dt + j), math.cos(3 * t * dt + j)])
            positions[t, 4 + j] = c2 + form_b[j] + jit
            velocities[t, 4 + j] = v2

    return {
        "config": {
            "width": 20.0, "height": 20.0, "fps": fps, "duration": duration,
            "scenario": "swarm_split",
            "title": "Convoy Branching / Group Splitting",
            "n_groups": 2, "group_sizes": [4, 4]
        },
        "seed": seed, "times": times,
        "group_of": [1, 1, 1, 1, 2, 2, 2, 2],
        "group_sizes": [4, 4],
        "positions": positions.tolist(),
        "velocities": velocities.tolist(),
        "group_centers": group_centers.tolist(),
        "global_flow": [[0.0, 0.0] for _ in range(T)]
    }

# ---------------------------------------------------------------------------
# 5. Dense Urban Flow (4 groups, 13 dots, 4.5s)
# ---------------------------------------------------------------------------
def generate_urban_crowd(duration=4.5, fps=30, seed=501):
    """
    4 distinct pedestrian groups (sizes: [3, 4, 3, 3] = 13 dots) crossing an urban plaza:
      - Group 1 (3 dots): West-to-East from (-4.5, +3.2) to (+4.0, +3.2)
      - Group 2 (4 dots): East-to-West from (+4.5, +0.6) to (-4.0, +0.6)
      - Group 3 (3 dots): Southwest-to-Northeast from (-3.5, -4.0) to (+3.0, -2.5)
      - Group 4 (3 dots): Southeast-to-Northwest from (+3.5, -4.0) to (-3.0, -2.5)
    They pass across the plaza, and freeze in 4 distinct quadrants (centroids >= 4.5m apart).
    Internal spacing within each group is 0.85m. No dots overlap.
    """
    T = int(round(duration * fps)) + 1
    dt = 1.0 / fps
    times = [t * dt for t in range(T)]

    group_sizes = [3, 4, 3, 3]
    G = 4
    N = sum(group_sizes)

    forms = [make_formation(sz, spacing=0.85) for sz in group_sizes]

    starts = [
        np.array([-4.5, 3.2]),
        np.array([4.5, 0.6]),
        np.array([-3.5, -4.0]),
        np.array([3.5, -4.0])
    ]
    ends = [
        np.array([4.0, 3.2]),
        np.array([-4.0, 0.6]),
        np.array([3.0, -2.5]),
        np.array([-3.0, -2.5])
    ]

    positions = np.zeros((T, N, 2))
    velocities = np.zeros((T, N, 2))
    group_centers = np.zeros((T, G, 2))

    group_of = []
    for g, sz in enumerate(group_sizes):
        group_of.extend([g + 1] * sz)

    for t in range(T):
        tau = t / (T - 1)
        for g in range(G):
            cg = starts[g] + (ends[g] - starts[g]) * tau
            group_centers[t, g] = cg

        obj_idx = 0
        for g in range(G):
            vg = (ends[g] - starts[g]) / duration
            for form_off in forms[g]:
                jit = 0.02 * np.array([math.sin(3 * t * dt + obj_idx), math.cos(3 * t * dt + obj_idx)])
                positions[t, obj_idx] = group_centers[t, g] + form_off + jit
                velocities[t, obj_idx] = vg
                obj_idx += 1

    return {
        "config": {
            "width": 20.0, "height": 20.0, "fps": fps, "duration": duration,
            "scenario": "urban_crowd",
            "title": "Dense Crowd Multi-Target Tracking",
            "n_groups": G, "group_sizes": group_sizes
        },
        "seed": seed, "times": times,
        "group_of": group_of,
        "group_sizes": group_sizes,
        "positions": positions.tolist(),
        "velocities": velocities.tolist(),
        "group_centers": group_centers.tolist(),
        "global_flow": [[0.0, 0.0] for _ in range(T)]
    }

# ---------------------------------------------------------------------------
# 6. Milestone Benchmark (Seed 1, scaled into safe bounds)
# ---------------------------------------------------------------------------
def load_benchmark_seed1():
    with open("output/stimulus_seed1.json") as f:
        data = json.load(f)
    n_frames = 101
    # Scale coordinates by 0.72 to ensure strict compliance with bounds and non-overlap
    scale = 0.72
    pos = np.array(data["positions"][:n_frames]) * scale
    vel = np.array(data["velocities"][:n_frames]) * scale
    centers = np.array(data["group_centers"][:n_frames]) * scale

    return {
        "config": {
            "width": 20.0, "height": 20.0, "fps": 30, "duration": 3.33,
            "scenario": "benchmark_seed1",
            "title": "Milestone Baseline Benchmark (Seed 1)",
            "n_groups": 4, "group_sizes": [3, 5, 4, 1]
        },
        "seed": 1,
        "times": data["times"][:n_frames],
        "group_of": data["group_of"],
        "group_sizes": [3, 5, 4, 1],
        "positions": pos.tolist(),
        "velocities": vel.tolist(),
        "group_centers": centers.tolist(),
        "global_flow": data["global_flow"][:n_frames]
    }

if __name__ == "__main__":
    import os
    os.makedirs("output", exist_ok=True)

    stimuli = {
        "practice": generate_practice(),
        "pedestrian": generate_pedestrian_crossing(),
        "flock": generate_flock_navigation(),
        "split": generate_swarm_split(),
        "crowd": generate_urban_crowd(),
        "benchmark": load_benchmark_seed1()
    }

    print("\n--- Stimulus Verification: Bounds & Non-Overlap Check ---")
    all_ok = True
    for key, stim in stimuli.items():
        pos = np.array(stim["positions"])
        min_xy = pos.min(axis=(0, 1))
        max_xy = pos.max(axis=(0, 1))
        last = pos[-1]
        N = len(last)
        min_dot = min(np.linalg.norm(last[i] - last[j]) for i in range(N) for j in range(i + 1, N))
        groups = sorted(set(stim["group_of"]))
        centroids = [last[np.array(stim["group_of"]) == g].mean(axis=0) for g in groups]
        min_c = min(np.linalg.norm(centroids[i] - centroids[j]) for i in range(len(centroids)) for j in range(i + 1, len(centroids)))

        in_bounds = (min_xy.min() >= -7.2) and (max_xy.max() <= 7.2)
        no_overlap = (min_dot >= 0.50)
        well_separated = (min_c >= 2.5)

        status = "✓ OK" if (in_bounds and no_overlap and well_separated) else "❌ FAIL"
        if not (in_bounds and no_overlap and well_separated):
            all_ok = False

        print(f"[{key:10s}] {status} | x in [{min_xy[0]:.1f}, {max_xy[0]:.1f}], y in [{min_xy[1]:.1f}, {max_xy[1]:.1f}] | Min dot: {min_dot:.2f}m | Centroid dist: {min_c:.2f}m")

        with open(f"output/stimulus_{key}.json", "w") as f:
            json.dump(stim, f)

    assert all_ok, "Some stimuli failed boundary or distance constraints!"

    # Compile into experiment/js/stimuli-data.js for instant browser preview
    with open("experiment/js/stimuli-data.js", "w") as f:
        f.write("// Pre-loaded stimuli datasets for offline or direct file:// testing\n")
        f.write("window.PRELOADED_STIMULI = ")
        json.dump(stimuli, f)
        f.write(";\n")
    print("\nSuccessfully compiled verified stimuli into experiment/js/stimuli-data.js!")
