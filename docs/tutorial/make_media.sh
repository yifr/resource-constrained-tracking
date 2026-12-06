#!/bin/zsh
# Media for docs/tutorial/tutorial.md. Run from the project root after scripts/boids_observer.jl
# and scripts/boids_inspect.py.
set -e
M=docs/tutorial/media
A=output/anim
mkdir -p $M
python3 scripts/tutorial_figures.py
# needs output/analysis/ from scripts/boids_analysis.jl, scripts/structure_fl_analysis.jl and the
# --sig-p 1 / --sig-p 4 runs of boids_observer.jl (output/boids_sigp1, output/boids_sigp4)
python3 scripts/analysis_figures.py
cp output/figs/facility_exp1_confusion.png output/figs/facility_exp2_psychometric.png $M/

pal() {  # $1 = filter chain, $2 = input, $3 = output gif
  ffmpeg -loglevel error -y -i $2 -vf "$1,split[a][b];[a]palettegen=max_colors=64[p];[b][p]paletteuse=dither=bayer" $3
}

# The four Yang structures (rendered by tutorial_figures.py)
pal "fps=20" $M/yang_structures.mp4 $M/yang_structures.gif
rm -f $M/yang_structures.mp4

# A flock split: ground truth + perceived groups (first two panels of the inspection video)
pal "crop=870:520:0:0,fps=12,scale=640:-1" $A/inspect_predator_0.0_s2_lam8.mp4 $M/boids_split.gif
ls -la $M
