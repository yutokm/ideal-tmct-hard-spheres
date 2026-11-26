"""Refine phi_c and extrapolate f^c(q) on the glass side. usage: fc_dq.py THEORY QC PC0 (dq from TMCT_DQ)
writes fc_{TH}_qc{int(QC)}.dat with header phi_c=..."""
import sys, numpy as np
from scipy.optimize import least_squares
from dynamics import Model
from lam_dq import fp, stab
th, qc, p0 = sys.argv[1], float(sys.argv[2]), float(sys.argv[3])
ds = [8e-6, 4e-6, 2e-6, 1e-6, 5e-7, 2.5e-7]
rows, fs, f = [], [], None
for d in ds:
    m = Model(p0 + d, qc); V = m.Vc.reshape(m.M, m.M, m.M)
    f = fp(V, th, f0=f, tol=1e-14); E, L = stab(V, th, f)
    rows.append((p0 + d, E, L)); fs.append(f.copy())
r = np.array(rows)
res = lambda x: 1 - r[:, 1] - (x[1]*np.sqrt(np.maximum(r[:, 0]-x[0], 0)) + x[2]*(r[:, 0]-x[0]))
pc = least_squares(res, [p0 - 1e-8, 1, 0], x_scale=[1e-7, 1, 1]).x[0]
s = np.sqrt(r[:, 0] - pc); F = np.array(fs)
fc = np.array([np.polyfit(s, F[:, i], 2)[-1] for i in range(F.shape[1])])
fc = np.clip(fc, 0, 1)
lam = np.polyfit(s, r[:, 2], 2)[-1]
np.savetxt(f"fc_{th}_qc{int(qc)}.dat", np.c_[m.q, fc],
           header=f"{th} qc={qc} phi_c={pc:.10f} (dq={m.dq}, glass-side extrapolation) lambda={lam:.4f}")
print(f"{th} qc={qc} dq={m.dq}: phi_c={pc:.10f} lambda={lam:.4f}", flush=True)
