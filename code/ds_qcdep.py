"""D_s versus cutoff above q* (dq from TMCT_DQ).
usage: ds_qcdep.py THEORY QC:PHIC [QC:PHIC ...]
Appends to ds_qcdep_{THEORY}.dat (cwd); finished entries are skipped on restart."""
import sys, os, time
from dynamics import Model, solve, diffusion
th = sys.argv[1]
fn = f"ds_qcdep_{th}.dat"
done = set()
if os.path.exists(fn):
    for l in open(fn):
        w = l.split()
        if len(w) >= 3: done.add((w[0], w[1]))
for arg in sys.argv[2:]:
    qc, pc = arg.split(":"); qcv, pc = float(qc), float(pc)
    pts = [("eps", e, pc * (1 - e)) for e in [0.15, 0.10, 0.07, 0.04]] + [("phi", p, p) for p in [0.40, 0.20]]
    for kind, v, phi in pts:
        key = (qc, f"{kind}={v:g}")
        if key in done: continue
        t0 = time.time()
        D = diffusion(solve(Model(phi, qcv), th, tmax=1e14))
        line = f"{qc} {kind}={v:g} {phi:.7f} {D:.6e} {time.time()-t0:.0f}s"
        print(line, flush=True); open(fn, "a").write(line + "\n")
