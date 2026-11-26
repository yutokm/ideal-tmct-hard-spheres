"""Robust determination of phi_c: iterate the long-time equation from f = 1 until it
either converges (glass) or collapses (liquid); no fixed iteration cap decides."""
import sys
import numpy as np
from dynamics import Model


def classify(phi, qc, theory, tol=1e-13):
    m = Model(phi, qc)
    V = m.Vc
    f = np.ones(m.M)
    n = 0
    while True:
        F = V @ np.outer(f, f).ravel()
        fn = F / (1 + F) if theory == "MCT" else np.exp(-1 / np.maximum(F, 1e-300))
        n += 1
        if fn.max() < 1e-4:
            return False, fn, n
        if np.max(np.abs(fn - f)) < tol:
            return True, fn, n
        f = fn


def critical(theory, qc, lo, hi, eps=1e-9):
    while hi - lo > eps:
        mid = 0.5 * (lo + hi)
        glass, f, n = classify(mid, qc, theory)
        if glass:
            hi, fhi = mid, f
        else:
            lo = mid
        print(f"   {theory} qc={qc} phi={mid:.10f} {'glass' if glass else 'liquid'} ({n} it)",
              flush=True)
    return lo, hi, fhi


if __name__ == "__main__":
    theory, qc, lo, hi = sys.argv[1], float(sys.argv[2]), float(sys.argv[3]), float(sys.argv[4])
    lo, hi, f = critical(theory, qc, lo, hi)
    print(f"RESULT {theory} qc={qc:.0f} phi_c in [{lo:.10f}, {hi:.10f}]", flush=True)
    q = Model(hi, qc).q
    np.savetxt(f"fc_{theory}_qc{int(qc)}.dat", np.c_[q, f],
               header=f"{theory} qc={qc} phi_c={hi:.10f} (glass side, bracket {hi-lo:.1e})\nq*sigma  f_c(q)")
