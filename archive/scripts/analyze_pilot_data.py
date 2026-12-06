"""
Offline analysis script for jsPsych MOT Grouping Behavioral Data.
Connects human partitions to the 15.C57 Facility Location Optimization Model:
  1. Computes human-vs-ground-truth metrics (ARI, K mismatch, Pairwise agreement)
  2. Evaluates the Facility Location cost matrix c_ij = ||p_i - p_j||^2 / sigma_p^2 + ||v_i - v_j||^2 / sigma_v^2
  3. Solves the K-facility location problem for K in 1..N
  4. Identifies the effective human resource budget K_eff that best matches human grouping!
"""

import json
import os
import sys
import numpy as np

def compute_ari(labels_true, labels_pred):
    labels_true = np.asarray(labels_true)
    labels_pred = np.asarray(labels_pred)
    n = len(labels_true)
    if n <= 1:
        return 1.0

    classes_t, idx_t = np.unique(labels_true, return_inverse=True)
    classes_p, idx_p = np.unique(labels_pred, return_inverse=True)
    n_t = len(classes_t)
    n_p = len(classes_p)

    contingency = np.zeros((n_t, n_p), dtype=int)
    for i in range(n):
        contingency[idx_t[i], idx_p[i]] += 1

    comb2 = lambda x: (x * (x - 1)) // 2
    sum_comb_c = comb2(contingency).sum()
    sum_comb_a = comb2(contingency.sum(axis=1)).sum()
    sum_comb_b = comb2(contingency.sum(axis=0)).sum()
    comb_n = comb2(n)

    expected = (sum_comb_a * sum_comb_b) / comb_n
    max_idx = 0.5 * (sum_comb_a + sum_comb_b)
    denom = max_idx - expected
    if denom == 0:
        return 1.0
    return float((sum_comb_c - expected) / denom)

def compute_cost_matrix(P, V, sigp=1.2, sigv=0.5):
    N = len(P)
    P = np.asarray(P)
    V = np.asarray(V) if len(V) > 0 else np.zeros((N, 2))
    c = np.zeros((N, N))
    for i in range(N):
        for j in range(N):
            dp2 = np.sum((P[i] - P[j]) ** 2)
            dv2 = np.sum((V[i] - V[j]) ** 2)
            c[i, j] = dp2 / (sigp ** 2) + dv2 / (sigv ** 2)
    return c

def solve_k_facility_location_greedy(c, K):
    """
    K-medoids / facility location solver with hard budget K.
    For small instances (N <= 25), evaluates optimal representative subsets.
    """
    import itertools
    N = len(c)
    K = min(K, N)
    best_cost = float('inf')
    best_reps = None

    # Exhaustive search over all subsets of size K
    # For N=13, comb(13, 4) = 715 (instantaneous). For N=22, comb(22, 4) = 7315.
    if math_comb(N, K) <= 15000:
        for subset in itertools.combinations(range(N), K):
            sub_c = c[:, subset]
            cost = np.sum(np.min(sub_c, axis=1))
            if cost < best_cost:
                best_cost = cost
                best_reps = list(subset)
    else:
        # Greedy heuristic if combinations exceed threshold
        selected = [int(np.argmin(np.sum(c, axis=0)))]
        while len(selected) < K:
            sub_c = c[:, selected]
            curr_min = np.min(sub_c, axis=1)
            # Pick next facility that gives greatest marginal cost reduction
            best_cand = -1
            best_red = -1
            for j in range(N):
                if j not in selected:
                    new_min = np.minimum(curr_min, c[:, j])
                    red = np.sum(curr_min - new_min)
                    if red > best_red:
                        best_red = red
                        best_cand = j
            selected.append(best_cand)
        best_reps = selected
        best_cost = np.sum(np.min(c[:, best_reps], axis=1))

    # Assign each object to nearest facility
    rep_map = np.argmin(c[:, best_reps], axis=1)
    labels = [best_reps[k] for k in rep_map]
    # Canonicalize
    unique_reps = list(set(labels))
    rep_to_id = {r: i + 1 for i, r in enumerate(unique_reps)}
    canonical_labels = [rep_to_id[r] for r in labels]
    return canonical_labels, best_cost

def math_comb(n, k):
    import math
    return math.comb(n, k) if hasattr(math, 'comb') else 1000

def analyze_dataset(data_path):
    with open(data_path) as f:
        trials = json.load(f)

    # Filter only test trials from mot-grouping
    mot_trials = [t for t in trials if t.get('trial_type') == 'mot-grouping' and not t.get('is_practice')]

    if not mot_trials:
        print(f"No test trials found in {data_path}.")
        return

    print("=" * 78)
    print(f"ANALYSIS REPORT: {len(mot_trials)} TEST TRIALS")
    print("=" * 78)

    for idx, t in enumerate(mot_trials):
        cond = t.get('condition', f'Trial {idx+1}')
        N = t['n_objects']
        true_K = t['true_n_groups']
        human_K = t['human_n_groups']
        human_group = t['human_group_of']
        true_group = t['true_group_of']
        ari_truth = t['ari']
        replays = t['replay_count']
        rt_s = t['rt_grouping_ms'] / 1000.0

        pos = t.get('final_positions', [])
        vel = t.get('final_velocities', [])
        c = compute_cost_matrix(pos, vel, sigp=1.2, sigv=0.5)

        # Solve model for K = 1..min(N, 7)
        model_results = {}
        for k in range(1, min(N + 1, 8)):
            mod_labels, mod_cost = solve_k_facility_location_greedy(c, k)
            ari_human_mod = compute_ari(human_group, mod_labels)
            model_results[k] = (mod_cost, ari_human_mod)

        # Find model K that best predicts human partition
        best_k_for_human = max(model_results.keys(), key=lambda k: model_results[k][1])
        best_model_ari = model_results[best_k_for_human][1]

        print(f"\n[{idx+1}] Condition: {cond} (N={N} dots)")
        print(f"    Ground Truth Groups (G*): {true_K}  |  Human Inferred (K): {human_K}")
        print(f"    Human vs Truth ARI: {ari_truth:.3f}   |  Replays: {replays}  |  RT: {rt_s:.1f}s")
        print(f"    Model Comparison across Budgets K:")
        for k in range(1, min(N + 1, 8)):
            cost, ari_m = model_results[k]
            mark = " <--- Best Fit to Human" if k == best_k_for_human else ""
            print(f"       K={k}: Mismatch Cost = {cost:6.2f} | ARI(Human, Model) = {ari_m:.3f}{mark}")
        print(f"    ==> Effective Human Resource Capacity: K* = {best_k_for_human} (Agreement = {best_model_ari:.3f})")

    print("\n" + "=" * 78)

if __name__ == "__main__":
    if len(sys.argv) > 1:
        path = sys.argv[1]
    else:
        # Check default download path
        path = "mot_grouping_data.json"
        if not os.path.exists(path):
            print(f"Usage: python3 scripts/analyze_pilot_data.py <path_to_mot_grouping_data.json>")
            print("To generate data, complete the experiment at experiment/index.html and click 'Download Data (JSON)'!")
            sys.exit(0)
    analyze_dataset(path)
