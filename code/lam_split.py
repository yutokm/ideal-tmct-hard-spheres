"""lambda_TMCT = 1/2 <K>_w + lambda_D at given qc. usage: lam_split.py QC PHIC"""
import sys, numpy as np
from lam_test import reduced_V, fixed_point
qc, pc = float(sys.argv[1]), float(sys.argv[2])
out = []
for de in [1e-7, 4e-7, 1e-6]:
    V = reduced_V(pc + de, qc, False); f = fixed_point(V, "TMCT")
    k = f > 1e-100; V = V[k][:, k][:, :, k]; f = f[k]
    Vs = V + V.transpose(0, 2, 1); C = np.einsum("qkp,p->qk", Vs, f); K = -np.log(f)
    A = (K**2)[:, None] * C * f[None, :]
    w, vr = np.linalg.eig(A); e = np.abs(vr[:, np.argmax(w.real)].real)
    wl, vl = np.linalg.eig(A.T); eh = np.abs(vl[:, np.argmax(wl.real)].real); eh /= eh @ e
    N2 = np.sum(eh * e**2 / K)
    P1 = np.sum(eh * K**2 * (0.5 * ((C * f[None, :]) @ e**2))) / N2
    P2 = np.sum(eh * K**2 * 0.5 * np.einsum("qkp,k,p->q", Vs, f*e, f*e)) / N2
    ww = eh * e**2 / K; avgK = np.sum(ww*K)/np.sum(ww)
    out.append((P1, 0.5*avgK, P2))
o = np.array(out); x = np.sqrt([1e-7, 4e-7, 1e-6])
ex = [np.polyfit(x, o[:, i], 2)[-1] for i in range(3)]
print(f"qc={qc}: C-term {ex[0]:.4f}  (1/2<K>_w {ex[1]:.4f})  lambda_D {ex[2]:.4f}  sum {ex[0]+ex[2]:.4f}")
