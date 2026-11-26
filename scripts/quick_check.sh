#!/bin/bash
# Quick check (about 5 minutes on one core): critical point and exponent parameter at
# q_c sigma = 28 for both theories, and D_s of ideal TMCT at phi = 0.58.
# Expected:  TMCT phi_c=0.5824352 lambda=0.8550 / MCT phi_c=0.5165025 lambda=0.7069 /
#            TMCT phi=0.58 Ds=1.8273e-07
set -e
ROOT=$(cd "$(dirname "$0")/.." && pwd)
W=${1:-$ROOT/output_quick}; mkdir -p "$W"; cd "$W"
export PYTHONPATH="$ROOT/code" TMCT_DQ=0.2 OMP_NUM_THREADS=1
python3 "$ROOT/code/lam_dq.py" TMCT 0.2 28
python3 "$ROOT/code/lam_dq.py" MCT 0.2 28
python3 "$ROOT/code/dynamics.py" 0.58 TMCT 28 | tail -1
