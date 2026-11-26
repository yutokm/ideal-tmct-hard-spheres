"""Appendix B: slope of 1/D_s versus ln q_c compared with the free-particle estimate
    B = (4/3) rho sigma^2 c(sigma^-)^2 tau_hat / v_th,  tau_hat = sqrt(pi)/2.
Reads ds_qcdep_TMCT.dat (ds_qcdep.py)."""
import numpy as np
rows = [l.split() for l in open("ds_qcdep_TMCT.dat") if l.strip()]
for phi in (0.2, 0.4):
    key = f"phi={phi:g}"
    d = np.array([(float(r[0]), float(r[3])) for r in rows if r[1] == key and float(r[0]) >= 28])
    slope = np.polyfit(np.log(d[:, 0]), 1 / d[:, 1], 1)[0]
    rho = 6 * phi / np.pi
    l1 = (1 + 2 * phi) ** 2 / (1 - phi) ** 4
    l2 = -(1 + phi / 2) ** 2 / (1 - phi) ** 4
    c0 = -l1 - 6 * phi * l2 - 0.5 * phi * l1
    B = 4 / 3 * rho * c0 ** 2 * np.sqrt(np.pi) / 2
    print(f"phi={phi}: c(sigma-)={c0:.3f}  B_free={B:.2f}  fitted slope (qc=28-60)={slope:.2f}")
