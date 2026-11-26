"""D_s along phi = phi_c (1 - eps) for one theory and cutoff.
usage: python3 ds_scan.py THEORY QC [PHI_C]
If PHI_C is omitted it is found by bisection (crit.classify).
Output: ds_scan_{THEORY}_qc{QC}.dat with columns eps, phi, D(int m0), D(M2/6t)."""
import sys, time
import numpy as np
from dynamics import Model, solve, diffusion
from crit import classify

theory, qc = sys.argv[1], float(sys.argv[2])
if len(sys.argv) > 3:
    pc = float(sys.argv[3])
else:
    lo, hi = (0.49, 0.62) if theory == "MCT" else (0.55, 0.70)
    while hi - lo > 2e-9:
        mid = 0.5 * (lo + hi)
        if classify(mid, qc, theory)[0]: hi = mid
        else: lo = mid
    pc = hi
print(f"{theory} qc={qc}: phi_c = {pc:.9f}", flush=True)
fn = f"ds_scan_{theory}_qc{qc:g}.dat"
with open(fn, "w") as f:
    f.write(f"# {theory} qc={qc} phi_c={pc:.9f}\n# eps phi D_int D_M2\n")
eps_list = [0.40, 0.30, 0.20, 0.15, 0.10, 0.07, 0.05, 0.035, 0.025, 0.017, 0.012, 0.008, 0.005, 0.003, 0.002]
for eps in eps_list:
    phi = pc * (1 - eps)
    t0 = time.time()
    r = solve(Model(phi, qc), theory, tmax=1e14)
    D = diffusion(r); D2 = r["M2"][-1] / 6 / r["t"][-1]
    with open(fn, "a") as f:
        f.write(f"{eps:.4f} {phi:.7f} {D:.6e} {D2:.6e}\n")
    print(f"  eps={eps:.4f} phi={phi:.5f} D={D:.4e} (M2/6t {D2:.4e}) {time.time()-t0:.0f}s", flush=True)
