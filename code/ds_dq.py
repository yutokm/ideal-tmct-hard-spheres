"""D_s of ideal TMCT or MCT at fixed eps = 1 - phi/phi_c for several grid spacings (qc = 28).
usage: python3 ds_dq.py THEORY DQ:PHIC [DQ:PHIC ...]
phi_c must be the critical point for the same grid spacing (lam_dq.py).
Appends to ds_dq_gridcheck.dat."""
import sys
from dynamics import Model, solve, diffusion
th = sys.argv[1]
for arg in sys.argv[2:]:
    dq, pc = map(float, arg.split(":"))
    for eps in [0.15, 0.10, 0.07, 0.04, 0.01]:
        D = diffusion(solve(Model(pc * (1 - eps), 28.0, dq), th, tmax=1e14))
        line = f"{th} dq={dq} eps={eps} D={D:.5e}"
        print(line, flush=True); open("ds_dq_gridcheck.dat", "a").write(line + "\n")
