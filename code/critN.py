"""Critical decay at phi = phi_c (q_c sigma = 28) with N points per time block.
usage: python3 critN.py THEORY N   (needs fc_{THEORY}_qc28.dat from fc_dq.py)"""
import sys, time, numpy as np
from dynamics import Model, solve
th, N = sys.argv[1], int(sys.argv[2])
hdr = open(f"fc_{th}_qc28.dat").readline(); pc = float(hdr.split("phi_c=")[1].split()[0])
fcq = np.loadtxt(f"fc_{th}_qc28.dat")[:, 1]
t0=time.time(); r = solve(Model(pc, 28.0), th, N=N, tmax=1e11)
np.savez_compressed(f"crit_{th}_qc28_N{N}.npz", **r)
t = r["t"]; o = np.argsort(t); t = t[o]
for iq in [10, 26]:
    df = r["fc"][o, iq] - fcq[iq]
    for t1 in [1e2, 1e3, 1e4, 1e5, 1e6, 1e7, 1e8]:
        s = (t >= t1) & (t <= 10*t1) & (df > 0)
        print(f"{th} N={N} q={r['q'][iq]:.1f} a[{t1:.0e}] = {-np.polyfit(np.log(t[s]), np.log(df[s]), 1)[0]:.3f}", flush=True)
print("time", time.time()-t0)
