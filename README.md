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

Gurobi needs `Optimization-Methods/gurobi.lic` (two levels above this folder).

The Yang et al. (2021) data are not in this repository. Get them from the authors' code
release and export them to JSON:

```
git clone https://github.com/DrugowitschLab/motion-structure-identification external/motion-structure-identification
python3 -I tools/export_yang_data.py external/motion-structure-identification data/yang2021
```

Their trials are stored as Python pickles; the export reads them with an unpickler that only
allows the numpy classes the files need.

```
julia --project=. experiments/yang.jl            # -> output/model, output/analysis
julia --project=. experiments/gestalt.jl         # -> output/gestalt
zsh figures/make_figures.sh                      # every figure -> docs/tutorial/media
```

The report's figures are copied to `report/figs/`; `report/report.tex` compiles with `latexmk -pdf`.
