# Multiple Object Tracking: Perceptual Grouping Psychophysics Pilot

This folder contains a web-based psychophysics behavioral experiment designed to probe human perceptual grouping (specifically the Gestalt principle of *common fate*) in dynamic 2D scenes.

It is part of the final project for **MIT 15.C57 (Optimization Methods)**:
> **Resource-Constrained Multiple Object Tracking: Modeling Perceptual Grouping as Facility Location**  
> *Jonathan Tjandra, Laura Xia, Yoni Friedman*

---

## 🔬 How the Interface Works

1. **Observation Phase (Single-Pass Online Tracking)**:
   - The participant observes a 2D arena of moving white dots for 4 seconds.
   - **Single-Pass (No Replays)**: In real life and in the computational model, tracking is an *online* single-pass filtering process. Replays are intentionally disabled so participants cannot iteratively parse busy scenes across multiple viewings.
   - **No Trails**: Raw unlabeled point detections match the exact input given to the Kalman filter.

2. **Interactive Grouping Phase (Expanding Circle & Spacebar)**:
   - At the end of the trajectory, dots freeze at their final positions.
   - **✨ Expanding Circle**: Click near the center of a cluster and drag outward to expand a circle and group multiple dots at once!
   - **⌨️ New Group (<kbd>Space</kbd>)**: Press Spacebar (or click `+ New Group`) to instantly advance to the next color in the palette.
   - **🖱️ Precision Clicks**: Click individual dots to add or remove them from the active group.
   - **⟲ Clear All**: Resets assignments for the trial.
   - **Confirm & Submit**: Automatically canonicalizes labels and logs full pairwise co-assignment matrices.

3. **Metrics Computed On-the-Fly**:
   - Inferred number of groups: $K_{\text{human}}$
   - Human partition vector: $\hat{z} \in \{1, \dots, K\}^N$
   - Full pairwise assignment matrix: $\hat{X}_{ij} \in \{0, 1\}^{N \times N}$
   - Adjusted Rand Index ($ARI(\hat{z}, z^*)$) against ground truth
   - Observation RT, grouping interaction RT, and replay counts

---

## 🚀 Running the Pilot Locally

### Option A: Open directly in your browser (No server needed!)
Double-click `index.html` or open it from terminal:
```bash
open experiment/index.html
```
Because stimulus data is pre-compiled into `js/stimuli-data.js`, the experiment runs **100% offline with zero CORS or network restrictions**.

### Option B: Local HTTP Server
```bash
cd experiment
python3 -m http.server 8000
```
Then visit `http://localhost:8000` in your browser.

---

## 📁 File Structure

```
experiment/
├── index.html                  # Main experiment entry point
├── css/
│   └── experiment.css          # Modern dark-mode visual psychophysics UI styling
├── js/
│   ├── jspsych.js              # Standalone, offline-ready jsPsych v7 core
│   ├── jspsych-mot-grouping.js # Custom jsPsych plugin for MOT motion playback & click-to-group
│   ├── stimuli-data.js         # Pre-loaded stimuli (practice, crossing, 3-group, seed1, seed7)
│   └── experiment.js           # Timeline, trial configurations, instructions, and debrief
└── README.md                   # This documentation
```

---

## 🧪 Included Stimulus Conditions

| Stimulus ID | Objects ($N$) | True Groups ($G^*$) | Description & Optimization Purpose |
| :--- | :---: | :---: | :--- |
| `practice` | 6 | 2 | Guided practice with instant visual feedback & ARI score. |
| `crossing` | 6 | 2 | **Conflict condition**: Two groups cross paths in the center. Tests whether humans group by velocity similarity ($\sigma_v$) or snap to spatial proximity ($\sigma_p$). |
| `g3` | 9 | 3 | **Sub-capacity condition**: 3 groups of unequal sizes (3, 4, 2 dots). Baseline performance. |
| `seed1` | 13 | 4 | **Benchmark condition**: Exact 13-object, 4-group scene from the milestone report. Matches the Gurobi Pareto frontier. |
| `seed7` | 22 | 7 | **Super-capacity condition**: 7 groups (22 dots). Exceeds visual working memory capacity ($K > 4$). Directly tests the hypothesis that humans merge groups according to a facility location budget. |

---

## 🛠 Generating New Stimuli

You can generate additional stimuli using the Python generator (matching `src/stimuli.jl` exactly):
```bash
python3 scripts/generate_pilot_stimuli.py
```
To repackage them into `experiment/js/stimuli-data.js`, run:
```bash
python3 -c "
import json
data = {
    'practice': json.load(open('output/stimulus_practice.json')),
    'crossing': json.load(open('output/stimulus_crossing.json')),
    'g3': json.load(open('output/stimulus_g3.json')),
    'seed1': json.load(open('output/stimulus_seed1.json')),
    'seed7': json.load(open('output/stimulus_seed7.json')),
}
open('experiment/js/stimuli-data.js', 'w').write('window.PRELOADED_STIMULI = ' + json.dumps(data) + ';')
print('Repackaged stimuli-data.js!')
"
```
