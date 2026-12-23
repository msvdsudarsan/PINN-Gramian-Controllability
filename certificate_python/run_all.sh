#!/bin/sh
# Reproduces every number, table and figure of the manuscript.
set -e
mkdir -p results
python3 igrf_fit.py                      # IGRF-14 surrogate coefficients (igrf_coef.npy)
python3 pitch_bound.py                   # Proposition 4
python3 exp_sat.py 20000 4000 psd 0      # proposed output, dipole field
python3 exp_sat.py 20000 4000 chol 0     # ablation: positive-diagonal Cholesky
python3 exp_sat.py 20000 4000 sym 0      # ablation: unconstrained symmetric
python3 exp_sat.py 20000 4000 psd 1      # repeated training
python3 exp_sat.py 20000 4000 psd 2
python3 exp_circ.py 20000 4000 psd 0     # index-one RC network
python3 exp_igrf.py 30000 6000 0 0       # IGRF-14, equatorial orbit
python3 exp_igrf.py 30000 6000 5 0       # IGRF-14, 5 degrees
python3 exp_igrf.py 20000 4000 param 0   # IGRF-14, 0-30 degrees, dipole settings
python3 exp_igrf.py 40000 8000 param2 0  # IGRF-14, 0-30 degrees, wider network
for n in 4 8 16 32; do python3 exp_scale.py $n 10000 2000 ends; done   # end-driven line
python3 exp_scale.py 4 30000 6000 ends
for n in 4 8 16 32; do python3 exp_scale.py $n 30000 6000 dist; done   # sources at every other node
python3 exp_scale.py 32 0 6000 dist 30000    # n = 32: 6000 more L-BFGS iterations
python3 exp_scale.py 32 0 6000 dist 30000c   # n = 32: 6000 more L-BFGS iterations
for x in sat_psd_0 sat_chol_0 sat_sym_0 sat_psd_1 sat_psd_2 circ igrf_0 igrf_5 igrf_param igrf_param2; do python3 post.py $x; done
for x in sat_psd_0 igrf_0 igrf_5 igrf_param igrf_param2; do python3 sharp.py $x; done
python3 worked.py
python3 make_outputs.py
python3 graphical_abstract.py
