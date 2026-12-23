# PINN-Gramian-Controllability

**From residual to guarantee: certified controllability decisions with physics-informed neural Gramians**

Code, data and results for the paper by Sri Venkata Durga Sudarsan Madhyannapu and Sravanam Pradheep Kumar, prepared for submission to *Neural Networks* (Elsevier).

## What the paper is about

The reachability Gramian of a linear system decides whether every state can be reached, and its smallest eigenvalue tells how much control energy the hardest direction needs. A physics-informed neural network can be trained, from the governing equation alone, to represent the Gramians of a whole family of systems (for example, a satellite on orbits of every inclination). The question the paper answers is: **when does such a network's output prove that a system is controllable, and how can this be checked without computing the true Gramian?**

The main results are:

* **Error representation and bound (Theorem 1).** For any approximation of the Gramian, the error at the final time is an explicit integral of the residual of the differential Lyapunov equation. With a scalar bound on the transition matrix (a weighted logarithmic norm, or a matrix exponential when the dynamics matrix is constant), this gives a computable bound `beta`. No differential equation is solved.
* **Sharper certificate (Corollary 1).** When the dynamics matrix is constant, or has the form `a(t) A0 + b(t) I`, the transition matrix is a matrix exponential, and the bound `beta_sharp` keeps the transition matrix inside the norm. It is about two times smaller than `beta` for the satellite and two to seventeen times smaller in the scaling study.
* **Certified decisions (Theorem 2).** If the smallest eigenvalue of the network output exceeds `beta`, the system is certified controllable, with two-sided bounds on the least control energy for any target state. If the smallest eigenvalue plus `beta` is below a threshold `tau`, the hardest direction is certified to need energy above `1/tau`. Otherwise the decision is reported as undecided.
* **Scaling in the state dimension.** On an RC line with a current source at every other node, every tested size (n = 4, 8, 16, 32) is certified controllable with `beta_sharp`; for n = 32 this needs a longer L-BFGS stage (18000 iterations in all), and the result file of every stage is kept. With sources only at the two ends, the smallest Gramian eigenvalue falls from 5.8e-3 (n = 4) to 3.1e-12 (n = 16) of the largest, and at n = 32 the reference solver itself cannot separate it from zero, so no double-precision method can decide there; n = 4 is still certified.
* **Network class (Propositions 2 and 3).** The output `W = c (t/T) L L^T` with a full square factor `L` satisfies `W(0) = 0` exactly, is positive semidefinite, can represent loss of controllability, and is dense in the relevant function class. A positive-diagonal Cholesky output is positive definite for every input, so a rank test on it always reports controllability.
* **Index-one descriptor systems (Proposition 1).** The slow Gramian of the reduced system is the object to learn; the full reachable set is obtained through the consistency map.
* **Magnetorquer satellite (Proposition 4).** Under a dipole geomagnetic field the pitch block of the one-orbit Gramian equals `sin^2(i)` times a fixed matrix, so equatorial orbits are uncontrollable in that model. With the IGRF-14 field an equatorial orbit is controllable over one orbit, and a network trained for that orbit certifies it.

## Repository contents

All code and results of this paper are in the folder [`certificate_python/`](certificate_python). Run every command below from inside that folder.


| File | Purpose |
|------|---------|
| `core.py` | Network class (three output forms), residual, training (Adam then L-BFGS), certificate and decision rule |
| `reference.py` | Reference Gramians by an explicit Runge-Kutta method of order 8 (`DOP853`, tolerance 1e-11) |
| `satellite.py` | Linearised attitude model obtained by differentiating the full nonlinear rigid-body model; dipole field in the orbit frame |
| `igrf_field.py`, `igrf_fit.py`, `igrf_sys.py` | IGRF-14 field along the orbit (through `ppigrf`), Chebyshev surrogate used by both the network and the reference solver |
| `circuit.py` | Index-one RC network in modified nodal form and its slow system |
| `t_circ.py`, `t_igrf.py` | Reference Gramian solvers with compiled right-hand sides, used by `exp_circ.py` and `exp_igrf.py` |
| `*.json`, `*_hist.npy`, `*_params.pkl`, `log_*.txt` | Raw training output: summary results, loss histories, trained network parameters and run logs |
| `pitch_bound.py` | Numerical check of Proposition 4 (pitch block identity and constant `c_p`) |
| `exp_sat.py` | Trains the parametric satellite network (dipole field), output form and seed as arguments |
| `exp_igrf.py` | Trains the IGRF-14 networks: single orbit at a given inclination (`0`, `5`), parametric over 0-30 deg with the dipole settings (`param`) or with a wider network (`param2`) |
| `exp_circ.py` | Trains the parametric RC-network model |
| `exp_scale.py` | Scaling study in the state dimension (RC line, n = 4, 8, 16, 32), with sources at both ends (`ends`) or at every other node (`dist`); computes `beta` and `beta_sharp`; `python3 exp_scale.py n 0 k dist TAG` continues the run saved as `TAG` with `k` more L-BFGS iterations (used for n = 32) |
| `sharp.py` | Adds `beta_sharp` (Corollary 1) and the corresponding decisions to the satellite and IGRF-14 result files |
| `post.py` | Evaluates every trained network on a parameter grid: certificate, reference, decisions, timings |
| `worked.py` | Worked example in physical units (certified RMS dipole moment for 1-degree reorientations) |
| `make_outputs.py` | Builds every figure, table and number used in the manuscript from `results/*.json` (figures in `results/`, LaTeX tables and number macros in `results/tex/`) |
| `graphical_abstract.py` | Builds the graphical abstract from the same result files |
| `run_all.sh` | Runs everything in order |
| `results/` | Result files (JSON), trained parameters and figures |

## Which script produces which result

| Manuscript item | Produced by |
|-----------------|-------------|
| Figure 1 (dipole map) | `exp_sat.py 20000 4000 psd 0`, `post.py sat_psd_0`, `sharp.py sat_psd_0`, `make_outputs.py` |
| Figure 2 (IGRF-14 map), single-orbit decisions | `exp_igrf.py` (`0`, `5`, `param`, `param2`), `post.py igrf_*`, `sharp.py igrf_*`, `make_outputs.py` |
| Figure 3 (RC network) | `exp_circ.py`, `post.py circ`, `make_outputs.py` |
| Table 1 (output forms) and repeated training | `exp_sat.py` with `chol`, `sym`, and seeds 1, 2; `post.py` |
| Table 2 and the end-driven line (scaling) | `exp_scale.py` (`ends`, `dist`, and the two continuation runs for n = 32), `make_outputs.py` |
| Supplementary Tables S5-S7 | `post.py`, `make_outputs.py` |
| Proposition 4 numbers | `pitch_bound.py` |
| Worked example | `worked.py` |

## How to run

```
cd certificate_python
pip install -r requirements.txt
bash run_all.sh
```

All computations are in double precision on CPU. On four CPU cores one parametric training run takes between about 7 and 15 minutes; the whole set takes a few hours. Every number in the manuscript is read from the files in `results/`; nothing is typed in by hand.

## Requirements

Python 3.11 or later, JAX, Optax, NumPy, SciPy, Matplotlib and ppigrf (IGRF-14 coefficients). Exact versions are listed in `certificate_python/requirements.txt`.

## Files of the earlier version (May 2026)

The files in the top level of this repository (`PINN_Gramian_Verification.m` and its output log, `pinn_gramian_train.py`, `generate_figures.py`, `utils.py`, `requirements.txt` and `Fig1`–`Fig3`) belong to an earlier version of this work and are kept unchanged for reference. They are not used by the paper described above; every number, table and figure of that paper comes from the code in `certificate_python/`.

## Licence

MIT licence (see `LICENSE`).
