# Ideal MCT and ideal TMCT of hard spheres

This repository holds the code and the numerical data for the following article:

> Y. Kimura, "Exponent parameter and intrinsic wave-vector cutoff in the ideal
> time-convolutionless mode-coupling theory of hard spheres", submitted to APS Open Science.

The code solves ideal mode-coupling theory (ideal MCT) and ideal time-convolutionless
mode-coupling theory (ideal TMCT). Both use the Percus–Yevick (PY) structure factor of
monodisperse hard spheres, with all damping constants set to zero (γ_α = 0).

For each theory, the code computes:

- the critical point and the critical nonergodicity parameters;
- the exponent parameter λ from the stability matrix and from a static analysis;
- the time-dependent coherent and incoherent correlators;
- the mean-square displacement and the long-time self-diffusion coefficient.

## Requirements

- Python 3.10 or later
- NumPy ≥ 2.0, SciPy and Matplotlib (see `requirements.txt`)

The code was tested with Python 3.13, NumPy 2.5, SciPy 1.18 and Matplotlib 3.11.

```
pip install -r requirements.txt
```

## Quick start

All commands below are run from the repository root.

**1. Redraw the figures of the paper from the stored data.** This takes a few seconds.

```
cd code && python3 figs_qstar.py        # writes ../figures/*.pdf, *.png
```

**2. Recompute the key numbers.** This takes about 3 minutes on one core.

```
bash scripts/quick_check.sh
```

The expected output is:

```
TMCT dq=0.2 qc= 28.0 phi_c=0.582435232 lambda=0.8550 ... gamma=3.35 ...
MCT dq=0.2 qc= 28.0 phi_c=0.516502546 lambda=0.7069 ... gamma=2.34 ...
TMCT phi=0.58 qc=28.0: Ds=1.8273e-07 ...
```

**2b. Effective exponent of D_s in the simulation range.** About 2 minutes per theory.

```
cd code
python3 effective_exponent.py TMCT    # gamma_eff = 2.604
python3 effective_exponent.py MCT     # gamma_eff = 1.906
```

**3. Recompute all results of the paper.**

```
bash scripts/run_all.sh [WORKDIR]       # default WORKDIR: ./output
```

This takes several hours on one core. The runs at q_c σ = 60 need about 2–3 GB of memory.
The script lists each step together with the figure or table that it produces.

## Units and conventions

- Length is measured in units of the hard-sphere diameter σ, velocity in units of the thermal
  velocity v_th, and time in units of t_0 = σ/v_th.
- Wave numbers lie on the grid q_i = (i + 1/2)Δq, with i = 0, …, q_c/Δq − 1, where q_c is the
  cutoff.
- The grid spacing is Δq σ = 0.2 unless the environment variable `TMCT_DQ` is set.
- `MCT` and `TMCT` in file names and arguments mean ideal MCT and ideal TMCT.
- The intrinsic cutoff of ideal TMCT is q* σ = 28.

## Contents

### `code/`

**Core modules**

| File | Content |
|---|---|
| `dynamics.py` | PY input, the memory kernels, and the time integration (decimation scheme of Fuchs *et al.*). `python3 dynamics.py PHI THEORY QC` writes `res_*.npz`. |
| `lam.py` | Exponents a and b from λ. |
| `lam_test.py` | Fixed-point iteration; the check that removing the lowest grid point changes neither φ_c nor λ. |
| `crit.py` | Classification of liquid and glass states by the fixed-point iteration. |
| `lam_dq.py` | φ_c (from the eigenvalue of the stability matrix) and λ for a given Δq and q_c. Appends to `lam_dq.dat`. |
| `fc_dq.py` | Refined φ_c and the critical nonergodicity parameter, written to `fc_*.dat`. |

**Analysis of λ and the β relaxation**

| File | Content |
|---|---|
| `lam_split.py` | λ of ideal TMCT split into ½⟨K^c⟩_w and λ_D. |
| `lam_static2.py` | λ from the static analysis of the fixed points. |
| `critN.py` | Critical decay at φ_c, with N points per time block. |
| `vsdecay.py` | von Schweidler law just below φ_c. |

**Self-diffusion and α relaxation**

| File | Content |
|---|---|
| `ds_scan.py` | D_s along φ = φ_c(1 − ε). |
| `ds_low.py` | D_s at low and intermediate φ. |
| `ds_qcdep.py` | D_s versus q_c. |
| `ds_dq.py` | D_s versus Δq. |
| `effective_exponent.py` | Effective exponent of D_s for 0.04 ≤ ε ≤ 0.15 (quick check). |
| `logslope.py` | Appendix B: slope of 1/D_s versus ln q_c and the free-particle estimate. |
| `tau_scan.py` | α-relaxation times τ_c and τ_s (f = 1/e) at q σ = 7.3 and 4.1. |

**Figures**

| File | Content |
|---|---|
| `export_curves.py` | Reduces full `*.npz` results to the columns used in the figures. |
| `figs_qstar.py`, `figstyle.py` | All figures of the paper. |

### `data/` (results used in the paper; Δq σ = 0.2 unless stated otherwise)

**Static results**

| File | Content |
|---|---|
| `lam_dq.dat` | φ_c, λ, a, b and γ versus q_c (one line per run of `lam_dq.py`). |
| `lam_dq_gridcheck.dat` | The same at q_c σ = 28 for Δq σ = 0.4 and 0.1. |
| `fc_{MCT,TMCT}_qc{28,40}.dat` | q σ and f_q^{∞,c}; the header gives φ_c. |

**Self-diffusion and α relaxation**

| File | Content |
|---|---|
| `ds_scan_*_qc{28,25.4}.dat` | ε, φ, and D_s from ∫Δφ_s^{(0)} dt and from M_2/6t. |
| `ds_low_*_qc{28,25.4}.dat` | φ, and D_s from both expressions. |
| `ds_qcdep_*.dat` | q_c, state point, φ, D_s and run time. |
| `ds_dq_gridcheck.dat` | D_s of ideal TMCT for Δq σ = 0.4, 0.2 and 0.1. |
| `tau_scan_*_qc28.dat` | ε, φ, τ_c(7.3), τ_s(7.3), τ_c(4.1), τ_s(4.1) and D_s. |

**Time-dependent results, logs and MD data**

| File | Content |
|---|---|
| `curves/*.npz` | Time-dependent results at q_c σ = 28: t, f_c and f_s at q σ = 4.1, 7.3 and 10.5, M_2 and the memory kernel of the MSD (`m0`). The files `*_N1024.npz` use N = 1024. |
| `logs/` | Output of `critN.py`, `vsdecay.py`, `lam_static2.py` and `lam_split.py` (table of λ determinations). |
| `md2003_sigma_vth.dat` | MD self-diffusion coefficients for comparison (see below). |

The MD data in `md2003_sigma_vth.dat` are taken from Table 1 of M. Tokuyama, H. Yamazaki and
Y. Terada, Physica A **328**, 367 (2003). They have been converted to units of σ v_th
(D/(σ v_th) = (√3/2) D/d_0, with d_0 = a v_0, a = σ/2 and v_0 = √3 v_th).

## License and citation

The code is released under the MIT License (see `LICENSE`). If you use the code or the data,
please cite the article above (see also `CITATION.cff`).
