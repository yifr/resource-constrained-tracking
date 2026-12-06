#!/bin/zsh
# Every figure in the report and the tutorial, from the model outputs in output/.
# Run from the project root after:
#   julia --project=. experiments/yang.jl
#   julia --project=. experiments/gestalt.jl
#   julia --project=. experiments/boids.jl ...           (runs in output/boids, output/boids_sigp1,
#   julia --project=. experiments/boids_analysis.jl       output/boids_sigp4; see the README)
#   python3 figures/boids_inspect.py output/boids/predator_0.0_s2.json --lam 8
set -e
M=docs/tutorial/media
mkdir -p $M

# Yang et al.: people vs model (report Fig. 1A-B), sensitivity analyses (Fig. 1C)
python3 figures/human_targets.py
python3 figures/compare_figures.py output/model/facility/predictions.json facility
cp output/figs/facility_exp1_confusion.png output/figs/facility_exp2_psychometric.png $M/
python3 figures/analysis_figures.py

# Gestalt displays (report Fig. 2)
python3 figures/gestalt_figures.py

# Tutorial only: toy example, gap distance, the four structures (animation)
python3 figures/tutorial_figures.py

pal() {  # $1 = filter chain, $2 = input, $3 = output gif
  ffmpeg -loglevel error -y -i $2 -vf "$1,split[a][b];[a]palettegen=max_colors=64[p];[b][p]paletteuse=dither=bayer" $3
}
pal "fps=20" $M/yang_structures.mp4 $M/yang_structures.gif
rm -f $M/yang_structures.mp4
# A flock split: ground truth + perceived groups (first two panels of the inspection video)
pal "crop=870:520:0:0,fps=12,scale=640:-1" output/anim/inspect_predator_0.0_s2_lam8.mp4 $M/boids_split.gif

# The report's figures, in one place
mkdir -p report/figs
cp $M/facility_exp1_confusion.png $M/facility_exp2_psychometric.png $M/yang_robustness.png $M/gestalt_groups.png report/figs/
ls $M report/figs
