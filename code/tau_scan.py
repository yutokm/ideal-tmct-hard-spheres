"""alpha-relaxation times along phi = phi_c (1 - eps).
usage: python3 tau_scan.py THEORY QC PHI_C
Output: tau_scan_{THEORY}_qc{QC}.dat: eps phi tau_c tau_s (at q sigma = 7.3 and 4.1, f = 1/e) D"""
import sys, time
import numpy as np
from dynamics import Model, solve, diffusion
theory, qc, pc = sys.argv[1], float(sys.argv[2]), float(sys.argv[3])
fn = f"tau_scan_{theory}_qc{qc:g}.dat"
with open(fn, "w") as f:
    f.write(f"# {theory} qc={qc} phi_c={pc:.9f}\n# eps phi tau_c(7.3) tau_s(7.3) tau_c(4.1) tau_s(4.1) D\n")
def tau(t, y):
    i = np.argmax(y < np.exp(-1.0))
    if y[i] >= np.exp(-1.0): return np.nan
    lt = np.log(t[i-1:i+1]); yy = y[i-1:i+1]
    return float(np.exp(lt[0] + (np.exp(-1.0) - yy[0]) * (lt[1] - lt[0]) / (yy[1] - yy[0])))
for eps in [0.40, 0.30, 0.20, 0.15, 0.10, 0.07, 0.05, 0.035, 0.025, 0.017, 0.012, 0.008, 0.005, 0.003, 0.002]:
    phi = pc * (1 - eps); t0 = time.time()
    r = solve(Model(phi, qc), theory, tmax=1e14)
    q = r["q"]; out = []
    for qq in (7.3, 4.1):
        i = np.argmin(abs(q - qq)); out += [tau(r["t"], r["fc"][:, i]), tau(r["t"], r["fs"][:, i])]
    D = diffusion(r)
    with open(fn, "a") as f:
        f.write(f"{eps:.4f} {phi:.7f} " + " ".join(f"{x:.6e}" for x in out) + f" {D:.6e}\n")
    print(f"{theory} eps={eps} tau={out} D={D:.4e} {time.time()-t0:.0f}s", flush=True)
