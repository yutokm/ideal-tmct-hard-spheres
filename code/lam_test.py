"""Fixed-point utilities, and the check that removing the lowest grid point changes neither
phi_c nor lambda.  usage: python3 lam_test.py THEORY QC PHI_LO PHI_HI drop|full"""
import sys
import numpy as np
from dynamics import Model
from lam import exponents


def reduced_V(phi, qc, drop0):
    m = Model(phi, qc)
    M = m.M
    V = m.Vc.reshape(M, M, M)
    if drop0:
        V = V[1:, 1:, 1:]
    return V


def fixed_point(V, theory, tol=1e-14, f0=None):
    M = V.shape[0]
    Vf = V.reshape(M, M * M)
    f = np.ones(M) if f0 is None else f0.copy()
    while True:
        F = Vf @ np.outer(f, f).ravel()
        fn = F / (1 + F) if theory == "MCT" else np.exp(-1 / np.maximum(F, 1e-300))
        if fn.max() < 1e-4:
            return None
        if np.max(np.abs(fn - f)) < tol:
            return fn
        f = fn


def phic(theory, qc, drop0, lo, hi, eps=1e-9):
    while hi - lo > eps:
        mid = 0.5 * (lo + hi)
        if fixed_point(reduced_V(mid, qc, drop0), theory, tol=1e-13) is None:
            lo = mid
        else:
            hi = mid
    return hi


def lam_at(theory, V):
    f = fixed_point(V, theory)
    keep = f > 1e-100            # modes with f ~ 0 do not couple (TMCT, large q)
    if not keep.all():
        V = V[keep][:, keep][:, :, keep]
        f = f[keep]
    Vs = V + V.transpose(0, 2, 1)
    C = np.einsum("qkp,p->qk", Vs, f)
    if theory == "MCT":
        A = (1 - f)[:, None] ** 2 * C
    else:
        K = -np.log(f)
        A = (K ** 2)[:, None] * C * f[None, :]
    w, vr = np.linalg.eig(A); e = np.abs(vr[:, np.argmax(w.real)].real)
    wl, vl = np.linalg.eig(A.T); eh = np.abs(vl[:, np.argmax(wl.real)].real); eh /= eh @ e
    if theory == "MCT":
        N2 = np.sum(eh * e**2 / (1 - f))
        P = 0.5 * np.sum(eh * (1 - f) ** 2 * np.einsum("qkp,k,p->q", Vs, e, e))
    else:
        N2 = np.sum(eh * e**2 / K)
        P = np.sum(eh * K**2 * (0.5 * (C * f[None, :]) @ (e**2)
                                + 0.5 * np.einsum("qkp,k,p->q", Vs, f * e, f * e)))
    return P / N2, f


if __name__ == "__main__":
    theory, qc, lo, hi = sys.argv[1], float(sys.argv[2]), float(sys.argv[3]), float(sys.argv[4])
    drop0 = sys.argv[5] == "drop"
    pc = phic(theory, qc, drop0, lo, hi)
    eps = [1e-7, 4e-7, 1e-6]
    Ls = [lam_at(theory, reduced_V(pc + e, qc, drop0))[0] for e in eps]
    L = np.polyfit(np.sqrt(eps), Ls, 2)[-1]
    a, b = exponents(L)
    print(f"{theory} qc={qc:.0f} {'drop q0' if drop0 else 'full   '}: phi_c={pc:.8f} "
          f"lambda={L:.4f} a={a:.3f} b={b:.3f}", flush=True)
