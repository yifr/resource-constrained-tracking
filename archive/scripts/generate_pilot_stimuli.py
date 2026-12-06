"""
Stimulus generator for Hierarchical MOT in Python.
Matches the generative model in src/stimuli.jl, plus specialized conditions
designed to isolate Common Fate from Proximity:
  1. Standard hierarchical MOT (Random walk + OU speed + Spring jitter)
  2. Interleaved Crossing Streams (Two streams intersecting in space, pure common fate)
  3. Dispersed Flocks (Dots spatially overlapping across the arena)
  4. Intruder Conflict (Proximity vs Common Fate trade-off)
"""

import math
import json
import numpy as np
from dataclasses import dataclass, asdict
from typing import List, Optional, Tuple

@dataclass
class GlobalDynamics:
    speed_mean: float = 2.5
    speed_std: float = 0.5
    speed_tau: float = 2.0
    heading_diffusion: float = 0.8
    global_flow_std: float = 0.0
    global_flow_tau: float = 3.0

@dataclass
class ObjectDynamics:
    rel_speed_std: float = 0.35
    rel_tau: float = 0.8
    spring_k: float = 1.5

@dataclass
class ObservationModel:
    noise_std: float = 0.03
    p_detect: float = 1.0

@dataclass
class StimulusConfig:
    width: float = 20.0
    height: float = 20.0
    n_groups: int = 4
    min_group_size: int = 1
    max_group_size: int = 5
    group_sizes: Optional[List[int]] = None
    cluster_radius: float = 1.2
    min_object_sep: float = 0.5
    min_group_sep: float = 4.0
    duration: float = 5.0
    fps: int = 30
    dynamics: GlobalDynamics = None
    object_dynamics: ObjectDynamics = None
    observation: ObservationModel = None

    def __post_init__(self):
        if self.dynamics is None:
            self.dynamics = GlobalDynamics()
        if self.object_dynamics is None:
            self.object_dynamics = ObjectDynamics()
        if self.observation is None:
            self.observation = ObservationModel()

def ou_coeffs(dt: float, tau: float) -> Tuple[float, float]:
    a = math.exp(-dt / tau)
    b = math.sqrt(1.0 - a * a)
    return a, b

def sample_separated(rng, n: int, sampler, sep: float, max_tries: int = 10000) -> List[np.ndarray]:
    pts = []
    tries = 0
    while len(pts) < n:
        tries += 1
        if tries > max_tries:
            raise RuntimeError(f"Could not place {n} points with separation {sep}")
        p = sampler()
        if all(np.linalg.norm(p - q) >= sep for q in pts):
            pts.append(p)
    return pts

def sample_rest_offsets(rng, k: int, radius: float, sep: float) -> List[np.ndarray]:
    if k == 1:
        return [np.zeros(2)]
    def disk():
        r = radius * math.sqrt(rng.random())
        th = 2.0 * math.pi * rng.random()
        return np.array([r * math.cos(th), r * math.sin(th)])
    offs = sample_separated(rng, k, disk, sep)
    centroid = np.mean(offs, axis=0)
    return [o - centroid for o in offs]

def reflect(p: np.ndarray, v: np.ndarray, halfw: float, halfh: float, m: float) -> Tuple[np.ndarray, np.ndarray]:
    x, y = p[0], p[1]
    vx, vy = v[0], v[1]
    if x < -halfw + m and vx < 0:
        vx = -vx
        x = 2 * (-halfw + m) - x
    elif x > halfw - m and vx > 0:
        vx = -vx
        x = 2 * (halfw - m) - x
    if y < -halfh + m and vy < 0:
        vy = -vy
        y = 2 * (-halfh + m) - y
    elif y > halfh - m and vy > 0:
        vy = -vy
        y = 2 * (halfh - m) - y
    return np.array([x, y]), np.array([vx, vy])

def generate_stimulus(cfg: StimulusConfig, seed: int = 1) -> dict:
    rng = np.random.default_rng(seed)
    D = cfg.dynamics
    O = cfg.object_dynamics
    Obs = cfg.observation
    dt = 1.0 / cfg.fps
    T = int(round(cfg.duration * cfg.fps)) + 1
    halfw, halfh = cfg.width / 2.0, cfg.height / 2.0

    if cfg.group_sizes is not None:
        sizes = list(cfg.group_sizes)
        G = len(sizes)
    else:
        sizes = rng.integers(cfg.min_group_size, cfg.max_group_size + 1, size=cfg.n_groups).tolist()
        G = cfg.n_groups

    N = sum(sizes)
    group_of = []
    for g, sz in enumerate(sizes):
        group_of.extend([g + 1] * sz)

    margin = cfg.cluster_radius + 0.5

    def box_sampler():
        return np.array([
            (rng.random() * 2.0 - 1.0) * (halfw - margin),
            (rng.random() * 2.0 - 1.0) * (halfh - margin)
        ])

    centers = sample_separated(rng, G, box_sampler, cfg.min_group_sep)

    rest = []
    for g in range(G):
        rest.extend(sample_rest_offsets(rng, sizes[g], cfg.cluster_radius, cfg.min_object_sep))

    heading = rng.uniform(0, 2.0 * math.pi, size=G)
    speed = np.maximum(0.0, D.speed_mean + D.speed_std * rng.standard_normal(G))
    flow = D.global_flow_std * rng.standard_normal(2) if D.global_flow_std > 0 else np.zeros(2)

    offset = [np.copy(r) for r in rest]
    relvel = [O.rel_speed_std * rng.standard_normal(2) for _ in range(N)]

    a_s, b_s = ou_coeffs(dt, D.speed_tau)
    a_f, b_f = ou_coeffs(dt, D.global_flow_tau)
    a_r, b_r = ou_coeffs(dt, O.rel_tau)

    positions = np.zeros((T, N, 2))
    velocities = np.zeros((T, N, 2))
    group_centers = np.zeros((T, G, 2))
    global_flow = np.zeros((T, 2))

    gvel = [flow + speed[g] * np.array([math.cos(heading[g]), math.sin(heading[g])]) for g in range(G)]

    def record(t):
        global_flow[t] = flow
        for g in range(G):
            group_centers[t, g] = centers[g]
        for i in range(N):
            g = group_of[i] - 1
            positions[t, i] = centers[g] + offset[i]
            velocities[t, i] = gvel[g] + relvel[i]

    record(0)

    for t in range(1, T):
        if D.global_flow_std > 0:
            flow = a_f * flow + (b_f * D.global_flow_std) * rng.standard_normal(2)

        for g in range(G):
            heading[g] += D.heading_diffusion * math.sqrt(dt) * rng.standard_normal()
            speed[g] = D.speed_mean + a_s * (speed[g] - D.speed_mean) + b_s * D.speed_std * rng.standard_normal()
            speed[g] = max(speed[g], 0.0)
            own = speed[g] * np.array([math.cos(heading[g]), math.sin(heading[g])])
            v = flow + own
            newc, newv = reflect(centers[g] + dt * v, v, halfw, halfh, margin)
            if not np.allclose(newv, v):
                own = newv - flow
                speed[g] = float(np.linalg.norm(own))
                heading[g] = math.atan2(own[1], own[0])
            centers[g] = newc
            gvel[g] = newv

        for i in range(N):
            pull = (-O.spring_k * dt) * (offset[i] - rest[i])
            relvel[i] = a_r * relvel[i] + pull + (b_r * O.rel_speed_std) * rng.standard_normal(2)
            offset[i] = offset[i] + dt * relvel[i]

        record(t)

    # Observations
    observations = []
    obs_source = []
    for t in range(T):
        pts = []
        src = []
        for i in range(N):
            if rng.random() < Obs.p_detect:
                noise = Obs.noise_std * rng.standard_normal(2)
                pts.append(positions[t, i] + noise)
                src.append(i + 1)
        perm = rng.permutation(len(pts))
        observations.append([pts[k].tolist() for k in perm])
        obs_source.append([src[k] for k in perm])

    times = [t * dt for t in range(T)]

    return {
        "config": {
            "width": cfg.width,
            "height": cfg.height,
            "n_groups": G,
            "min_group_size": cfg.min_group_size,
            "max_group_size": cfg.max_group_size,
            "group_sizes": sizes,
            "cluster_radius": cfg.cluster_radius,
            "min_object_sep": cfg.min_object_sep,
            "min_group_sep": cfg.min_group_sep,
            "duration": cfg.duration,
            "fps": cfg.fps,
            "dynamics": asdict(cfg.dynamics),
            "object_dynamics": asdict(cfg.object_dynamics),
            "observation": asdict(cfg.observation),
        },
        "seed": seed,
        "times": times,
        "group_of": group_of,
        "group_sizes": sizes,
        "positions": positions.tolist(),
        "velocities": velocities.tolist(),
        "group_centers": group_centers.tolist(),
        "global_flow": global_flow.tolist(),
        "observations": observations,
        "obs_source": obs_source
    }

# ---------------------------------------------------------------------------
# Specialized Common-Fate Diagnostic Stimuli
# ---------------------------------------------------------------------------

def generate_crossing_streams(N1=4, N2=4, duration=4.0, fps=30, seed=501):
    """
    Two streams of dots crossing at orthogonal trajectories.
    At the final frame, both streams are centered at the exact same location (0, 0)!
    Spatial proximity CANNOT separate them (spatial clustering ARI <= 0).
    Only common fate (velocity direction) disambiguates the groups!
    """
    rng = np.random.default_rng(seed)
    T = int(round(duration * fps)) + 1
    dt = 1.0 / fps
    times = [t * dt for t in range(T)]

    v1 = np.array([2.4, 0.15])  # Stream 1 moves East
    v2 = np.array([0.15, -2.4]) # Stream 2 moves South

    # Both streams intersect at the center at t = duration
    c1_final = np.array([0.0, 0.0])
    c2_final = np.array([0.0, 0.0])

    c1_start = c1_final - v1 * duration
    c2_start = c2_final - v2 * duration

    # Spread dots around center
    off1 = [rng.normal(0, 0.9, 2) for _ in range(N1)]
    off2 = [rng.normal(0, 0.9, 2) for _ in range(N2)]

    positions = np.zeros((T, N1 + N2, 2))
    velocities = np.zeros((T, N1 + N2, 2))
    group_centers = np.zeros((T, 2, 2))

    for t in range(T):
        tau = t * dt
        c1 = c1_start + v1 * tau
        c2 = c2_start + v2 * tau
        group_centers[t, 0] = c1
        group_centers[t, 1] = c2

        for i in range(N1):
            jitter = 0.04 * np.array([math.cos(3 * tau + i), math.sin(3 * tau + i)])
            positions[t, i] = c1 + off1[i] + jitter
            velocities[t, i] = v1

        for j in range(N2):
            jitter = 0.04 * np.array([math.cos(3 * tau + j), math.sin(3 * tau + j)])
            positions[t, N1 + j] = c2 + off2[j] + jitter
            velocities[t, N1 + j] = v2

    group_of = [1] * N1 + [2] * N2
    return {
        "config": {
            "width": 20.0,
            "height": 20.0,
            "n_groups": 2,
            "group_sizes": [N1, N2],
            "duration": duration,
            "fps": fps,
            "condition": "crossing_streams_pure_common_fate"
        },
        "seed": seed,
        "times": times,
        "group_of": group_of,
        "group_sizes": [N1, N2],
        "positions": positions.tolist(),
        "velocities": velocities.tolist(),
        "group_centers": group_centers.tolist(),
        "global_flow": [[0.0, 0.0] for _ in range(T)],
        "observations": [],
        "obs_source": []
    }

def generate_intruder_conflict(duration=4.5, fps=30, seed=601):
    """
    Proximity-Velocity Conflict:
    Two groups: Group 1 (3 dots) moving Northeast; Group 2 (3 dots) moving Southeast.
    Dot #3 from Group 1 is spatially located right in the middle of Group 2!
    Tests whether human perception groups by spatial proximity or by common velocity.
    """
    rng = np.random.default_rng(seed)
    T = int(round(duration * fps)) + 1
    dt = 1.0 / fps
    times = [t * dt for t in range(T)]

    v1 = np.array([2.0, 1.2])   # NE
    v2 = np.array([2.0, -1.2])  # SE

    c1_start = np.array([-6.0, -2.0])
    c2_start = np.array([-6.0, 2.0])

    # Dot offsets: Group 1 has 3 dots, Group 2 has 3 dots
    # Dot 2 (0-indexed) of Group 1 is placed inside Group 2's cluster!
    off1 = [
        np.array([-0.6, 0.4]),
        np.array([0.5, -0.3]),
        np.array([0.0, 3.8])  # <--- INTRUDER: spatially positioned inside Group 2!
    ]
    off2 = [
        np.array([-0.5, -0.4]),
        np.array([0.6, 0.3]),
        np.array([0.0, 0.7])
    ]

    positions = np.zeros((T, 6, 2))
    velocities = np.zeros((T, 6, 2))
    group_centers = np.zeros((T, 2, 2))

    for t in range(T):
        tau = t * dt
        c1 = c1_start + v1 * tau
        c2 = c2_start + v2 * tau
        group_centers[t, 0] = c1
        group_centers[t, 1] = c2

        for i in range(3):
            jitter = 0.03 * np.array([math.cos(2.5 * tau + i), math.sin(2.5 * tau + i)])
            positions[t, i] = c1 + off1[i] + jitter
            velocities[t, i] = v1

        for j in range(3):
            jitter = 0.03 * np.array([math.cos(2.5 * tau + j), math.sin(2.5 * tau + j)])
            positions[t, 3 + j] = c2 + off2[j] + jitter
            velocities[t, 3 + j] = v2

    group_of = [1, 1, 1, 2, 2, 2]
    return {
        "config": {
            "width": 20.0,
            "height": 20.0,
            "n_groups": 2,
            "group_sizes": [3, 3],
            "duration": duration,
            "fps": fps,
            "condition": "intruder_conflict"
        },
        "seed": seed,
        "times": times,
        "group_of": group_of,
        "group_sizes": [3, 3],
        "positions": positions.tolist(),
        "velocities": velocities.tolist(),
        "group_centers": group_centers.tolist(),
        "global_flow": [[0.0, 0.0] for _ in range(T)],
        "observations": [],
        "obs_source": []
    }

if __name__ == "__main__":
    import os
    os.makedirs("output", exist_ok=True)

    # 1. Practice Stimulus (2 obvious groups, 6 dots)
    prac_cfg = StimulusConfig(
        n_groups=2,
        group_sizes=[3, 3],
        duration=4.0,
        fps=30,
        min_group_sep=8.0,
        cluster_radius=1.0,
        dynamics=GlobalDynamics(speed_mean=2.0, speed_std=0.2, heading_diffusion=0.3)
    )
    with open("output/stimulus_practice.json", "w") as f:
        json.dump(generate_stimulus(prac_cfg, seed=101), f)

    # 2. Crossing Streams (PURE COMMON FATE: 8 dots in 2 crossing streams, completely interleaved at freeze frame)
    cross_streams = generate_crossing_streams(N1=4, N2=4, duration=4.0, fps=30, seed=501)
    with open("output/stimulus_crossing_streams.json", "w") as f:
        json.dump(cross_streams, f)
    print("Generated output/stimulus_crossing_streams.json (Pure Common Fate - Interleaved in space)")

    # 3. Intruder Conflict (Proximity vs Common Fate trade-off)
    intruder = generate_intruder_conflict(duration=4.0, fps=30, seed=601)
    with open("output/stimulus_intruder_conflict.json", "w") as f:
        json.dump(intruder, f)
    print("Generated output/stimulus_intruder_conflict.json (Proximity vs Velocity Conflict)")

    # 4. Sub-capacity 3-group trial
    g3_cfg = StimulusConfig(
        n_groups=3,
        group_sizes=[3, 4, 2],
        duration=5.0,
        fps=30,
        cluster_radius=1.1,
        min_group_sep=5.0,
        dynamics=GlobalDynamics(speed_mean=2.5, speed_std=0.4, heading_diffusion=0.5)
    )
    with open("output/stimulus_g3.json", "w") as f:
        json.dump(generate_stimulus(g3_cfg, seed=303), f)

    print("All diagnostic stimuli generated successfully.")
