"""Grid-spacing check: phi_c and lambda for given dq and qc (ideal MCT / TMCT).

Instead of bisecting to 1e-9 (too slow on fine grids), we
 1. bisect to ~1e-5 to bracket phi_c,
 2. compute the glass-side fixed point at phi_c^(0) + delta for a decreasing
    sequence of delta (each start from the previous solution),
 3. fit 1 - E_max = A s + B s^2 (s = sqrt(phi - phi_c)) to get phi_c, and
 4. extrapolate lambda(delta) to delta -> 0 in powers of s.
usage: python3 lam_dq.py THEORY DQ QC [QC ...]
"""
import sys, time
import numpy as np
from scipy.optimize import least_squares
from dynamics import Model
from lam import exponents


def V_of(phi, qc, dq):
    m = Model(phi, qc, dq)
    return m.Vc.reshape(m.M, m.M, m.M), m.q


def fp(V, th, f0=None, tol=1e-13, maxit=400000):
    M = V.shape[0]; Vf = V.reshape(M, M * M)
    f = np.ones(M) if f0 is None else f0.copy()
    for it in range(maxit):
        F = Vf @ np.outer(f, f).ravel()
        fn = F / (1 + F) if th == "MCT" else np.exp(-1 / np.maximum(F, 1e-300))
        if fn.max() < 1e-4:
            return None
        if np.max(np.abs(fn - f)) < tol:
            return fn
        f = fn
    raise RuntimeError("no convergence")


def stab(V, th, f):
    keep = f > 1e-100
    V = V[keep][:, keep][:, :, keep]; f = f[keep]
    Vs = V + V.transpose(0, 2, 1); C = np.einsum("qkp,p->qk", Vs, f)
    if th == "MCT":
        A = (1 - f)[:, None] ** 2 * C
    else:
        K = -np.log(f); A = (K ** 2)[:, None] * C * f[None, :]
    w, vr = np.linalg.eig(A); i = np.argmax(w.real); E = w[i].real
    e = np.abs(vr[:, i].real)
    wl, vl = np.linalg.eig(A.T); eh = np.abs(vl[:, np.argmax(wl.real)].real); eh /= eh @ e
    if th == "MCT":
        N2 = np.sum(eh * e**2 / (1 - f))
        P = 0.5 * np.sum(eh * (1 - f) ** 2 * np.einsum("qkp,k,p->q", Vs, e, e))
    else:
        N2 = np.sum(eh * e**2 / K)
        P = np.sum(eh * K**2 * (0.5 * ((C * f[None, :]) @ (e**2))
                                + 0.5 * np.einsum("qkp,k,p->q", Vs, f * e, f * e)))
    return E, P / N2


def run(th, dq, qc, lo, hi):
    t0 = time.time()
    while hi - lo > 1e-6:
        mid = 0.5 * (lo + hi)
        if fp(V_of(mid, qc, dq)[0], th, tol=1e-10) is None: lo = mid
        else: hi = mid
    p0 = lo
    deltas = list(np.geomspace(2e-4, 2e-6, 9))
    rows, f = [], None
    for d in deltas:
        phi = hi + d
        V, q = V_of(phi, qc, dq)
        f = fp(V, th, f0=f)
        E, L = stab(V, th, f)
        rows.append((phi, E, L))
    r = np.array(rows)
    # 1 - E = A s + B s^2 + C s^3, s = sqrt(phi - pc)
    def res(x):
        s = np.sqrt(np.maximum(r[:, 0] - x[0], 0))
        return 1 - r[:, 1] - (x[1] * s + x[2] * s**2 + x[3] * s**3)
    sol = least_squares(res, [p0, 1, 0, 0])
    pc = sol.x[0]
    s = np.sqrt(r[:, 0] - pc)
    lam = np.polyfit(s, r[:, 2], 2)[-1]
    lam3 = np.polyfit(s, r[:, 2], 3)[-1]
    a, b = exponents(lam)
    g = 1 / (2 * a) + 1 / (2 * b)
    fq = f
    hq = (q > 5) & (fq < 1e-4)
    qstar = q[np.argmax(hq)] if hq.any() else np.nan
    line = (f"{th} dq={dq} qc={qc:5.1f} phi_c={pc:.9f} lambda={lam:.4f} (cubic {lam3:.4f}) "
            f"a={a:.3f} b={b:.3f} gamma={g:.2f} q(f<1e-4)={qstar:.2f} [{time.time()-t0:.0f}s]")
    print(line, flush=True)
    with open("lam_dq.dat", "a") as fo:
        fo.write(line + "\n")


if __name__ == "__main__":
    th, dq = sys.argv[1], float(sys.argv[2])
    for qc in map(float, sys.argv[3:]):
        lo, hi = (0.50, 0.60) if th == "MCT" else (0.575, 0.70)
        run(th, dq, qc, lo, hi)
