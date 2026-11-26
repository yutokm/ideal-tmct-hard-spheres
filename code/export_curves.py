"""Reduce the full time-dependent results (*.npz written by dynamics.py, critN.py and
vsdecay.py) to the columns used in the figures: t, M2, m0, and f_c, f_s at the grid points
closest to q sigma = 4.1, 7.4 and 10.6.  usage: python3 export_curves.py IN.npz [...] -o OUTDIR"""
import sys, os
import numpy as np
args = sys.argv[1:]; out = args[args.index("-o") + 1]; files = args[:args.index("-o")]
os.makedirs(out, exist_ok=True)
for fn in files:
    r = np.load(fn); q = r["q"]
    idx = sorted({int(np.argmin(np.abs(q - v))) for v in (4.1, 7.4, 10.6)})
    keep = {k: r[k] for k in r.files if k not in ("fc", "fs", "q")}
    np.savez_compressed(os.path.join(out, os.path.basename(fn)), q=q[idx],
                        fc=r["fc"][:, idx], fs=r["fs"][:, idx], **keep)
    print(fn, "->", q[idx])
