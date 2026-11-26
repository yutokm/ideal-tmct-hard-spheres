"""Effective exponent of D_s between eps = 0.15 and 0.04 (eps = 1 - phi/phi_c), q_c sigma = 28.
usage: python3 effective_exponent.py THEORY      (THEORY = TMCT or MCT)
Expected: TMCT 2.604 (D_s = 4.3206e-03, 1.3831e-04); MCT 1.906 (1.1608e-02, 9.3511e-04)."""
import sys
import numpy as np
from dynamics import Model, solve, diffusion

PHI_C = {"TMCT": 0.5824352322, "MCT": 0.5165025463}   # q_c sigma = 28, dq sigma = 0.2
th = sys.argv[1]
D = {}
for eps in (0.15, 0.04):
    D[eps] = diffusion(solve(Model(PHI_C[th] * (1 - eps), 28.0), th, tmax=1e14))
    print(f"{th} eps={eps}: D_s={D[eps]:.6e}", flush=True)
print(f"{th} gamma_eff = {np.log(D[0.15] / D[0.04]) / np.log(0.15 / 0.04):.4f}")
