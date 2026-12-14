#!/bin/sh
# Portable small smoke test, deliberately uses an illustrative curve, not production.
# Run only in a clean extracted copy of the review bundle.
set -eu
cd "$(dirname "$0")"
python run_checks.py
mkdir -p code/session13 output/c_smoke
if [ -e code/session13/initial_curve.csv ]; then
  echo 'Refusing to overwrite an existing curve. Use a fresh copy.' >&2; exit 1
fi
trap 'rm -f code/session13/initial_curve.csv' EXIT HUP INT TERM
printf 'years,zero_cc_decimal\n1,0.03\n20,0.03\n' > code/session13/initial_curve.csv
if [ -e output/c_smoke/model.bin ]; then echo 'Use a fresh output directory.' >&2; exit 1; fi
python code/session57/c_solver/export_model.py --T 1 --phase 0 --steps 2 --calendar 1 --nx 9 --dx 0.15 --Kcir 12 --L 24 --output output/c_smoke/model.bin --probe-reference output/c_smoke/probe_reference.bin
${CC:-cc} -O2 -std=c11 -fopenmp code/session57/c_solver/solver.c ${FFTW_LIBS:--lfftw3} -lm -o output/c_smoke/solver
output/c_smoke/solver output/c_smoke/model.bin output/c_smoke/root.csv --threads 1
output/c_smoke/solver output/c_smoke/model.bin output/c_smoke/probe.bin --threads 1 --probe
python check_c_smoke.py
