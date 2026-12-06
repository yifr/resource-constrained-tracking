# Gestalt grouping as perceptual optimization

Perceptual grouping as facility location: every object is explained by a representative,
explaining it by a dissimilar one costs mismatch, and every group has a price λ.
15.C57 final project (Jonathan Tjandra, Laura Xia, Yoni Friedman).

## Layout

```
src/Grouping.jl       the model: facility location (price or cap; LP relaxation; weak
                      formulation), two-level facility location, largest-hop distance,
                      softmax read-out
experiments/          one script per experiment; each builds its own mismatch matrix
  yang.jl             three dots (Yang et al. 2021): fit, predictions, sensitivity analyses
  gestalt.jl          static Gestalt displays (proximity, similarity, lines, regions)
  boids.jl            flocks: the observer (boids_sim.jl simulates the flock)
  boids_analysis.jl   formulations, dual prices, sweeps over λ
  boids_stream.jl     real-time flock + grouping, streamed as JSON
figures/              Python plotting; reads JSON from output/
tools/                interactive: label flocks by hand, compare labels with the model, live viewer
report/               the write-up (report.tex)
docs/tutorial/        long-form tutorial and its media
```

## Reproduce

Gurobi needs `Optimization-Methods/gurobi.lic` (two levels above this folder). The Yang et al.
data go in `data/yang2021/{exp1,exp2}.json` (not in the repository).

```
julia --project=. experiments/yang.jl            # fit + analyses -> output/model, output/analysis
julia --project=. experiments/gestalt.jl         # -> output/gestalt
python3 figures/human_targets.py
python3 figures/compare_figures.py output/model/facility/predictions.json facility
python3 figures/analysis_figures.py yang
python3 figures/gestalt_figures.py
```

The report's figures are then in `docs/tutorial/media/` (copy the two `facility_*` figures
from `output/figs/`), and `report/report.tex` compiles with `latexmk -pdf`.
