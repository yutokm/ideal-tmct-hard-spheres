#!/bin/bash
# Recompute all numerical results of the paper (ideal MCT and ideal TMCT, PY hard spheres,
# gamma_alpha = 0, grid spacing dq sigma = 0.2).
# usage (from the repository root):  bash scripts/run_all.sh [WORKDIR]
# Results are written to WORKDIR (default: ./output); this takes several hours on one core.
set -e
ROOT=$(cd "$(dirname "$0")/.." && pwd)
W=${1:-$ROOT/output}; mkdir -p "$W/logs"; cd "$W"
export PYTHONPATH="$ROOT/code" TMCT_DQ=0.2 OMP_NUM_THREADS=1
py() { python3 "$ROOT/code/$1" "${@:2}"; }
# phi_c from lam_dq.dat (theory, dq, qc) or from the header of fc_*.dat (theory, qc)
pc()  { awk -v t="$1" -v d="dq=$2" -v q="$3" '$1==t && $2==d {s=$0; sub(/.*qc= */,"",s); split(s,a," ");
        if (a[1]+0==q+0) {sub(/.*phi_c=/,""); split($0,b," "); v=b[1]}} END {print v}' lam_dq.dat; }
pcf() { head -1 "fc_$1_qc$2.dat" | sed 's/.*phi_c=\([0-9.]*\).*/\1/'; }

echo "[1] phi_c and lambda versus cutoff (fig_cutoff, table of critical points)"
py lam_dq.py TMCT 0.2 16 20 21 22 22.6 23.2 24 24.4 24.8 25.2 25.4 25.6 26 26.4 27 27.4 28 32 36 40 48 > logs/lam_T.log
py lam_dq.py MCT  0.2 16 20 23.2 24 25.4 28 32 36 40 48 > logs/lam_M.log

echo "[2] critical nonergodicity parameters (fig_fq)"
for th in TMCT MCT; do for qc in 28 40; do
  py fc_dq.py $th $qc "$(pc $th 0.2 $qc)" >> logs/fc.log
done; done
PT=$(pcf TMCT 28); PM=$(pcf MCT 28)

echo "[3] grid-spacing checks (table of grid-spacing checks)"
for th in TMCT MCT; do for dq in 0.4 0.1; do py lam_dq.py $th $dq 28 >> logs/lam_dq_grid.log; done; done
py ds_dq.py TMCT 0.4:"$(pc TMCT 0.4 28)" 0.2:$PT 0.1:"$(pc TMCT 0.1 28)" > logs/ds_dq.log
py lam_test.py TMCT 28 0.575 0.60 drop > logs/drop_lowest.log
py lam_test.py MCT  28 0.50 0.53 drop >> logs/drop_lowest.log

echo "[4] lambda: split and static analysis (table of lambda determinations)"
py lam_split.py 28 $PT > logs/split.log
py lam_static2.py TMCT 28 $PT > logs/static_T.log
py lam_static2.py MCT  28 $PM > logs/static_M.log

echo "[5] beta-relaxation tests with N = 1024 (fig_beta, table of lambda determinations)"
for th in TMCT MCT; do
  py critN.py $th 1024 > logs/critN_$th.log
  py vsdecay.py $th 28 1e-5 1024 > logs/vsN_$th.log
done

echo "[6] correlators and MSD (fig_fqt, fig_msd)"
for th in TMCT MCT; do for phi in 0.40 0.50 0.55 0.58; do
  py dynamics.py $phi $th 28 > logs/run_${phi}_$th.log
done; done
py dynamics.py 0.59 TMCT 28 > logs/run_0.59_TMCT.log

echo "[7] self-diffusion (fig_ds, fig_local_gamma, table of D_s versus q_c, Appendix B)"
P254T=$(pc TMCT 0.2 25.4); P254M=$(pc MCT 0.2 25.4)
py ds_scan.py TMCT 28 $PT > logs/dsscan_T28.log
py ds_scan.py MCT  28 $PM > logs/dsscan_M28.log
py ds_scan.py TMCT 25.4 $P254T > logs/dsscan_T254.log
py ds_scan.py MCT  25.4 $P254M > logs/dsscan_M254.log
for qc in 28 25.4; do
  py ds_low.py TMCT $qc 0.05 0.10 0.15 0.20 0.25 0.30 0.35 0.45 0.52 0.56 > logs/dslow_T$qc.log
  py ds_low.py MCT  $qc 0.20 0.25 0.30 0.35 0.45 > logs/dslow_M$qc.log
done
py ds_qcdep.py TMCT 28:$PT 32:"$(pc TMCT 0.2 32)" 36:"$(pc TMCT 0.2 36)" 40:"$(pcf TMCT 40)" \
   48:"$(pc TMCT 0.2 48)" 60:"$(pc TMCT 0.2 48)" > logs/qcdep_T.log
py ds_qcdep.py MCT 28:$PM 32:"$(pc MCT 0.2 32)" 36:"$(pc MCT 0.2 36)" 40:"$(pcf MCT 40)" \
   48:"$(pc MCT 0.2 48)" > logs/qcdep_M.log
py logslope.py > logs/logslope.log

echo "[8] alpha-relaxation times (fig_tau)"
py tau_scan.py TMCT 28 $PT > logs/tau_T.log
py tau_scan.py MCT  28 $PM > logs/tau_M.log

echo "[9] figures"
mkdir -p curves
py export_curves.py res_*_qc28.npz crit_*_qc28_N1024.npz vs_*_N1024.npz -o curves > logs/export.log
cp "$ROOT/data/md2003_sigma_vth.dat" .
DATA="$W" FIGDIR="$W/figures" py figs_qstar.py
echo "done: results in $W"
