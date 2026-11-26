"""
Time-dependent solver for ideal MCT and ideal TMCT of hard spheres with the
Percus-Yevick structure factor (gamma_alpha = 0).

Accompanies: Y. Kimura, "Exponent parameter and intrinsic wave-vector cutoff in the ideal
time-convolutionless mode-coupling theory of hard spheres".

Units: sigma = 1, v_th = 1, t0 = sigma/v_th = 1.

All equations are written in the common form of the paper,
    d^2 y/dt^2 = W [ 1 - a*y - int_0^t m(t-s) dy/ds ds ],   y(0) = y'(0) = 0
  ideal MCT : y = 1 - f,     a = 1, W = Omega_alpha^2
  ideal TMCT: y = K = -ln f, a = 0, W = Omega_alpha^2
  MSD       : y = M2/6,      a = 0, W = v_th^2 = 1, m = Dphi_s^(0)(t)
with Omega_c^2 = q^2/S(q), Omega_s^2 = q^2.

Memory kernels (bipolar coordinates, grid q_i = (i+1/2) dq, i = 0..M-1, M = qc/dq):
  m_c(q) = rho S_q/(32 pi^2 q^5) sum_{k,p} dq^2 k p S_k S_p
             [(q^2+k^2-p^2) c_k + (q^2-k^2+p^2) c_p]^2 f_c(k) f_c(p)
  m_s(q) = rho/(16 pi^2 q^5) sum_{k,p} dq^2 k p S_k c_k^2 (q^2+k^2-p^2)^2 f_c(k) f_s(p)
  m_0    = rho/(6 pi^2) sum_k dq k^4 c_k^2 S_k f_c(k) f_s(k)

Time integration: decimation scheme of Fuchs et al. (1991). The convolution is
discretised with the step averages of the kernel, split at t/2; d^2y/dt^2 uses a
second-order backward difference; the implicit equation is iterated to 1e-12.

The grid spacing is dq = 0.2 unless the environment variable TMCT_DQ is set.
"""
import os
import numpy as np


# ----------------------------------------------------------------------------
# static input
# ----------------------------------------------------------------------------
def py_cS(q, phi):
    """Percus-Yevick c(q), S(q) for hard spheres (sigma = 1)."""
    rho = 6 * phi / np.pi
    l1 = (1 + 2 * phi) ** 2 / (1 - phi) ** 4
    l2 = -(1 + phi / 2) ** 2 / (1 - phi) ** 4
    x, w = np.polynomial.legendre.leggauss(400)
    r = 0.5 * (x + 1)
    w = 0.5 * w
    cr = -l1 - 6 * phi * l2 * r - 0.5 * phi * l1 * r ** 3
    c = 4 * np.pi * np.array([np.sum(w * r ** 2 * cr * np.sinc(qq * r / np.pi)) for qq in q])
    S = 1 / (1 - rho * c)
    return c, S


class Model:
    def __init__(self, phi, qc=40.0, dq=None):
        if dq is None:
            dq = float(os.environ.get("TMCT_DQ", "0.2"))
        self.phi, self.qc, self.dq = phi, qc, dq
        M = int(round(qc / dq))
        self.M = M
        q = (np.arange(M) + 0.5) * dq
        self.q = q
        c, S = py_cS(q, phi)
        self.c, self.S = c, S
        rho = 6 * phi / np.pi
        self.rho = rho
        Q, K, P = np.meshgrid(q, q, q, indexing="ij")
        mask = (P >= np.abs(Q - K)) & (P <= Q + K)
        ck, cp = c[None, :, None], c[None, None, :]
        Sk, Sp = S[None, :, None], S[None, None, :]
        vc = ((Q**2 + K**2 - P**2) * ck + (Q**2 - K**2 + P**2) * cp) ** 2
        Vc = rho * S[:, None, None] / (32 * np.pi**2 * Q**5) * dq**2 * K * P * Sk * Sp * vc * mask
        vs = (Q**2 + K**2 - P**2) ** 2 * ck**2
        Vs = rho / (16 * np.pi**2 * Q**5) * dq**2 * K * P * Sk * vs * mask
        self.Vc = Vc.reshape(M, M * M)
        self.Vs = Vs.reshape(M, M * M)
        self.w0 = rho / (6 * np.pi**2) * dq * q**4 * c**2 * S
        self.Wc = q**2 / S
        self.Ws = q**2

    def kernels(self, fc, fs):
        mc = self.Vc @ np.outer(fc, fc).ravel()
        ms = self.Vs @ np.outer(fc, fs).ravel()
        m0 = np.dot(self.w0, fc * fs)
        return mc, ms, m0


# ----------------------------------------------------------------------------
# solver
# ----------------------------------------------------------------------------
def solve(model, theory="TMCT", N=256, h0=1e-7, tmax=1e10, tol=1e-12, maxit=5000,
          verbose=False):
    """Return dict with t, fc[t,q], fs[t,q], M2[t], m0[t]."""
    M = model.M
    nc = 2 * M + 1                       # columns: collective | self | msd
    W = np.concatenate([model.Wc, model.Ws, [1.0]])
    a = np.zeros(nc)
    if theory == "MCT":
        a[: 2 * M] = 1.0

    def y2f(y):
        if theory == "MCT":
            return 1.0 - y[: 2 * M]
        return np.exp(-y[: 2 * M])

    def mem(y):
        f = y2f(y)
        mc, ms, m0 = model.kernels(f[:M], f[M:])
        return np.concatenate([mc, ms, [m0]])

    Y = np.zeros((N + 1, nc))
    Mm = np.zeros((N + 1, nc))
    dM = np.zeros((N + 1, nc))           # dM[j], j >= 1
    h = h0
    half = N // 2

    # initial block: short-time Taylor expansion y = W t^2/2
    for i in range(half + 1):
        t = i * h
        Y[i] = W * t * t / 2
        Mm[i] = mem(Y[i])
    for i in range(1, half + 1):
        dM[i] = 0.5 * (Mm[i - 1] + Mm[i])

    out_t, out_y, out_m = [], [], []
    for i in range(half + 1):
        out_t.append(i * h); out_y.append(Y[i].copy()); out_m.append(Mm[i].copy())

    istart = half + 1
    while True:
        for i in range(istart, N + 1):
            ih = i // 2
            dy = np.diff(Y[: i], axis=0)          # dy[k-1] = y_k - y_{k-1}, k=1..i-1
            # first sum, j = 2..ih : (y_j - y_{j-1}) dM_{i-j+1}
            R = np.zeros(nc)
            if ih >= 2:
                j = np.arange(2, ih + 1)
                R += np.einsum("jn,jn->n", dy[j - 1], dM[i - j + 1])
            # second sum, j = 2..i-ih : (y_{i-j+1} - y_{i-j}) dM_j
            if i - ih >= 2:
                j = np.arange(2, i - ih + 1)
                R += np.einsum("jn,jn->n", dy[i - j], dM[j])
            y10 = Y[1] - Y[0]
            known = R + 0.5 * y10 * Mm[i - 1] - Y[i - 1] * dM[1]
            inert = (5 * Y[i - 1] - 4 * Y[i - 2] + Y[i - 3]) / h**2
            denom = 2 / h**2 + W * (a + dM[1])

            yi = 2 * Y[i - 1] - Y[i - 2]
            if theory == "MCT":
                yi[: 2 * M] = np.clip(yi[: 2 * M], 0.0, 1.0)
            for it in range(maxit):
                mi = mem(yi)
                ynew = (W * (1.0 - known - 0.5 * y10 * mi) + inert) / denom
                err = np.max(np.abs(ynew - yi) / (1.0 + np.abs(ynew)))
                yi = ynew
                if err < tol:
                    break
            Y[i] = yi
            Mm[i] = mem(yi)
            dM[i] = 0.5 * (Mm[i - 1] + Mm[i])
            out_t.append(i * h); out_y.append(Y[i].copy()); out_m.append(Mm[i].copy())

        if verbose:
            i7 = int(np.argmin(np.abs(model.q - 7.4)))
            print(f"  t={N*h:.3e}  fc(q={model.q[i7]:.1f})={y2f(Y[N])[i7]:.5f}  it={it}", flush=True)
        if N * h >= tmax:
            break
        # decimation
        Y[: half + 1] = Y[0 : N + 1 : 2]
        Mm[: half + 1] = Mm[0 : N + 1 : 2]
        dMn = np.zeros_like(dM)
        dMn[1 : half + 1] = 0.5 * (dM[1 : N : 2] + dM[2 : N + 1 : 2])
        dM = dMn
        h *= 2
        istart = half + 1

    t = np.array(out_t)
    yy = np.array(out_y)
    mm = np.array(out_m)
    f = np.array([y2f(r) for r in yy])
    return dict(t=t, q=model.q, fc=f[:, :M], fs=f[:, M:], M2=6 * yy[:, -1],
                m0=mm[:, -1], phi=model.phi, qc=model.qc, theory=theory)


def diffusion(res):
    """D_s = v_th^2 / int_0^inf m0(t) dt  (v_th = 1)."""
    t, m0 = res["t"], res["m0"]
    o = np.argsort(t)
    t, m0 = t[o], m0[o]
    return 1.0 / np.trapezoid(m0, t)


if __name__ == "__main__":
    import sys, time
    phi = float(sys.argv[1]); theory = sys.argv[2]
    qc = float(sys.argv[3]) if len(sys.argv) > 3 else 40.0
    t0 = time.time()
    m = Model(phi, qc)
    r = solve(m, theory, verbose=True)
    print(f"{theory} phi={phi} qc={qc}: Ds={diffusion(r):.4e}  "
          f"M2/6t={r['M2'][-1]/6/r['t'][-1]:.4e}  ({time.time()-t0:.0f}s)")
    np.savez_compressed(f"res_{theory}_phi{phi:.4f}_qc{int(qc)}.npz", **r)
