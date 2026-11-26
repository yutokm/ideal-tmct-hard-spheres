"""Local von Schweidler exponent b = d ln(f^c - f)/d ln t just below phi_c.
usage: python3 vsdecay.py THEORY QC EPS [N]   (needs fc_{THEORY}_qc{QC}.dat from fc_dq.py)"""
import sys
import numpy as np
from dynamics import Model, solve

theory, qc, eps = sys.argv[1], int(sys.argv[2]), float(sys.argv[3])
N = int(sys.argv[4]) if len(sys.argv) > 4 else 256
suf = "" if N == 256 else f"_N{N}"
hdr = open(f"fc_{theory}_qc{qc}.dat").readline()
phic = float(hdr.split("phi_c=")[1].split()[0])
fcq = np.loadtxt(f"fc_{theory}_qc{qc}.dat")[:, 1]
phi = phic * (1 - eps)
r = solve(Model(phi, float(qc)), theory, N=N, tmax=1e16)
np.savez_compressed(f"vs_{theory}_qc{qc}_eps{eps:g}{suf}.npz", **r)
t = r["t"]; o = np.argsort(t); t = t[o]
for iq in [10, 18, 26]:
    d = fcq[iq] - r["fc"][o, iq]
    print(f"{theory} qc={qc} eps={eps:g} q={r['q'][iq]:.1f} f^c={fcq[iq]:.4f}")
    for lo, hi in [(0.003, 0.01), (0.01, 0.03), (0.03, 0.1)]:
        s = (d > lo * fcq[iq]) & (d < hi * fcq[iq]) & (t > 1e2)
        if s.sum() > 5:
            b = np.polyfit(np.log(t[s]), np.log(d[s]), 1)[0]
            print(f"   (f^c-f)/f^c in [{lo},{hi}]: b = {b:.3f}")
