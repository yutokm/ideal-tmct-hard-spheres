"""Static check: fit g(sigma) = alpha*sqrt(sigma) + beta*sigma + c (c absorbs the error of the reference f^c);
beta equation gives alpha = 1/sqrt(1-lambda)."""
import sys, numpy as np
from dynamics import Model
from lam_test import fixed_point


def eigvecs(A):
    w, vr = np.linalg.eig(A); e = np.abs(vr[:, np.argmax(w.real)].real)
    wl, vl = np.linalg.eig(A.T); eh = np.abs(vl[:, np.argmax(wl.real)].real)
    return e, eh / (eh @ e)

th, qc, pc = sys.argv[1], float(sys.argv[2]), float(sys.argv[3])
eps = np.array([1e-6, 2e-6, 4e-6, 8e-6, 1.6e-5, 3.2e-5, 6.4e-5])
mc = Model(pc, qc); M = mc.M; Vc = mc.Vc.reshape(M, M, M)
fc = fixed_point(Vc, th)
for d_ in [1e-9, 1e-8, 1e-7]:
    if fc is not None: break
    fc = fixed_point(Model(pc + d_, qc).Vc.reshape(M, M, M), th)
keep = fc > 1e-100
Vck = Vc[keep][:, keep][:, :, keep]; f0 = fc[keep]
Vs = Vck + Vck.transpose(0, 2, 1); C = np.einsum("qkp,p->qk", Vs, f0)
if th == "MCT":
    w = 1 - f0; A = w[:, None]**2 * C
else:
    w = -np.log(f0); A = w[:, None]**2 * C * f0[None, :]
e, eh = eigvecs(A); N = np.sum(eh * e**2 / w)
sig, g = [], []
for e_ in eps:
    V = Model(pc + e_, qc).Vc.reshape(M, M, M)
    f = fixed_point(V, th)[keep]
    dF = np.einsum("qkp,k,p->q", V[keep][:, keep][:, :, keep] - Vck, f0, f0)
    sig.append(np.sum(eh * w**2 * dF) / N)
    g.append(eh @ ((f - f0) if th == "MCT" else (-np.log(f) - w)))
sig, g = np.array(sig), np.array(g); s = np.sqrt(sig)
X = np.c_[s, sig, np.ones_like(s)]
coef = np.linalg.lstsq(X, g, rcond=None)[0]
alpha = abs(coef[0])
print(f"{th:4s} qc={qc:.0f}: lambda_static = {1 - 1/alpha**2:.4f}  (offset c={coef[2]:.2e}, beta={coef[1]:.3g})", flush=True)
