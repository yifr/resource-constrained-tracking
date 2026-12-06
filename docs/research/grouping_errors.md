# Grouping-induced behavioral errors: candidate datasets

Written 2026-12-06. Goal: one more real-data example in which perceptual grouping causes a measurable error, which our facility-location (FL) model could reproduce in about half a day.

## Ranked candidates

### 1. Bill, Pailian, Gershman & Drugowitsch (2020), PNAS 117:24581, "Hierarchical structure is employed by humans during visual motion perception". MOT experiment. RECOMMENDED

- **Stimuli.** 7 dots on a circle (angle only), OU angular velocities mixed by a structure matrix `L = B diag(lam)`. This is the same stimulus family as Yang et al. 2021. Five test conditions with 3 targets each: `independent_test`, `global`, `counter` (groups {1,2,3} and {4,5,6,7} counter-rotate), `hierarchy_124` (global + counter-rotating {1,2,3} and {4,5,6}, plus dot 7 as a loosely coupled "moon"; targets 1,2,4), `hierarchy_127` (same structure; targets 1,2,7). Tracking lasts 6 s, followed by 3 clicks. Generator parameters (B, lambda, tau, fps, seeds) are in `rmot/generate_stim/config_load_speed_and_seed_23.py` and `generate_trials_via_script.sh` in https://github.com/DrugowitschLab/motion-structure-used-in-perception
- **Data.** Public at https://doi.org/10.6084/m9.figshare.9856271 (file https://ndownloader.figshare.com/files/17670059, 444 kB). It holds 20 MATLAB v5 `.mat` files (`responses/Response_File_Test_P{n}.mat`), each a 150-element struct array `ResponseInfo` (30 trials x 5 conditions). They load with `scipy.io.loadmat(..., squeeze_me=True, struct_as_record=False)`. Downloaded to `external/bill2020_mot/`.
- **Columns per trial.** `subNum, condition, speed` (per-subject thresholded speed factor 1.75 to 2.75), `targets` (dot ids), `Response_{1,2,3}_stim` (dot id clicked), `response_k_correct`, `Accuracy_NumItems_Correct`, `Response_k_Time`, color cues per cluster, event timestamps, `Start_Tracking_Frame`/`End_Frame_FromOriginal` (542 to 901 at 60 fps), `Block`. I checked that the clicked ids match `Accuracy_NumItems_Correct` on all 3000 trials.
- **Trajectories are NOT in the download.** They come from the authors' generator with fixed seeds (`wldseed = 100000*int(100*speed) + 100*seedbase + participant`). To get exact trajectories we would have to run their code, which our safety rule forbids unless you decide otherwise. Our own reimplementation of the generator (about 40 lines, parameters copied) gives trials that are statistically matched but not identical. That is enough for condition-level predictions.
- **The grouping error, computed from the data** (per-subject means, ± SEM, n = 20). P(a given distractor is clicked on a trial):

| condition | targets | accuracy | distractor click rates |
|---|---|---|---|
| independent | 1,2,4 | .745 ± .018 | 3: .19, 5: .19, 6: .19, 7: .21 (uniform) |
| global | 1,2,4 | .904 ± .009 | 3: .07, 5: .07, 6: .08, 7: .07 (uniform) |
| counter | 1,2,4 | .928 ± .010 | **3: .133** vs 5,6,7: .028 (ratio 4.8; 18/20 subjects) |
| hierarchy_124 | 1,2,4 | .797 ± .011 | 3: .183, 5/6: .139, 7 (lone): .148 (13/20 have 3 > 7) |
| hierarchy_127 | 1,2,7 | .825 ± .014 | **3 (in target group): .203** vs 4,5,6 (other group): .107 (ratio 1.9; 17/20 subjects); 38.7% of wrong clicks land on dot 3 (chance 25%) |

  The key point is that a distractor sharing a motion group with targets is clicked about 2x (H127) to 5x (counter) as often as other distractors. With no structure (independent, global), errors are uniform. Same-group dots keep their random relative angles, while dots in different groups (counter-rotating) cross often. Proximity alone would therefore predict the opposite. This is an inference from the design, not checked on trajectories.
- **Model mapping.** c_ij = mismatch in (angle, angular velocity) over a window, as in the boids/Yang code. The model output is the groups per frame. The error readout has to be added and is the main modelling choice. For example: targets are stored as labels on groups plus per-object offsets only for representatives, and a target absorbed into a group that also holds distractors is recovered by a uniform pick within that group. Figure to reproduce: distractor click rate by category (in-target-group / other-group / lone) x condition, data vs model. Also optionally the accuracy ordering IND < H124 < H127 < GLO < CNT, which is the grouping *benefit* in the same data.
- **Feasibility (half day): yes, qualitatively.** Generator reimplementation ~1 h, FL on features ~1 h (reuse existing code), readout + figure ~2 h. Matching absolute accuracies needs a noise/lapse model. Aim for the pattern, not the levels.

### 2. Chakravarthi, Nordqvist, Poncet & Adamian (2023), Cognition 239:105565, "Fundamental units of numerosity estimation"

- **Effect.** 24 colored circles judged against an ungrouped comparison. The PSE drops when the circles are grouped by color or connectedness. Computed from Exp 1 (n = 25, staircase reversals, the authors' rule): baseline 23.2, 4 colors 22.1 ± .4, 6 colors 22.6, connect-12 23.1. That is about 1 item (5%) of underestimation, relative to baseline.
- **Data.** https://osf.io/wmxqn/ (4 zips, ~0.1 to 0.3 MB each; tab-separated `.txt` per subject x condition: trialnum, staircasenum, testednum, testorder, resp). Dot positions are not saved (random grid + jitter), so stimuli can be reconstructed only statistically.
- **Mapping.** c_ij = color + distance (connected pairs at 0). This needs an extra assumption linking the number of groups to perceived number (e.g., N_hat = N - a(N - K)). The effect is small and the link is ad hoc. **Feasible, but weaker evidence.**

### 3. Brady & Alvarez (2011) Exp 1 / registered replication by Papenmeier & Timm (2021), AP&P 83:1329

- **Effect.** Recalled size of a circle is biased toward the mean size of its same-color group: 1.34 ± 0.23 px in the replication (n = 663), much smaller than the original.
- **Data.** https://osf.io/ha45r/ (`06_Performed_Analysis.zip`, 2 MB; `04_Open_Material.zip` has the exact 30 displays). Stimuli are exactly reconstructable (9 circles, fixed positions/sizes/colors, ±10 px jitter).
- **Mapping.** c_ij = color (+ size). Reported size = pulled toward the group representative. Easy (~3 h), but the effect is tiny, and with color-only costs the grouping is trivial, so it tests the model weakly.

## Checked and rejected

- Lew & Vul 2015 (JoV): no public data found.
- Chakravarthi & Bertamini 2020: the Aberdeen dataset (doi 10.20392/a5d0e345-...) is behind a bot check, so I could not download it.
- Utochkin & Brady (osf.io/v7yde): the bias is toward the whole-display mean, with no subgroups.
- Franconeri et al. 2009, Yantis 1992, Scholl et al. 2001, Manassi/Herzog crowding: no trial-level data found, and stimuli are not points or need a different model class.

## Recommendation

Use Bill et al. 2020 MOT. It is the same stimulus family and features as our Yang 2021 analysis, the data are public and small, and the error (target-distractor confusion within a motion group) is large and consistent across subjects. **Explain-back:** you should be able to say why the readout you choose predicts in-group confusions and uniform errors in IND/GLO, and why dot 3 in `counter` is confused more often than 5/6/7. Under uniform within-group loss, the readout gives 2/3 vs 1/4, a ratio of 2.7, while the data show 4.8. The readout is core modelling work, so draft it yourself first.

## Reproducing the numbers

`/private/tmp/claude-501/s/554251773613/scratchpad/grp/mot_stats.py <dir with .mat files>` (run with `python3 -I`); `chak_pse.py` in the same folder for candidate 2. Scratch scripts may be cleared, so the logic is: per subject x condition, mean over trials of 1[distractor d in clicked set].
