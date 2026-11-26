"""D_s at low/intermediate phi for one theory and cutoff. usage: ds_low.py THEORY QC phi..."""
import sys
from dynamics import Model, solve, diffusion
th, qc = sys.argv[1], float(sys.argv[2])
fn = f"ds_low_{th}_qc{qc:g}.dat"
for p in sys.argv[3:]:
    r = solve(Model(float(p), qc), th, tmax=1e12)
    D = diffusion(r); D2 = r["M2"][-1] / 6 / r["t"][-1]
    with open(fn, "a") as f: f.write(f"{float(p):.4f} {D:.6e} {D2:.6e}\n")
    print(th, qc, p, D, D2, flush=True)
