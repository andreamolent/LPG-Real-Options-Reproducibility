# Version 111 pre-release technical verification — 15 December 2026

Baseline: exact unpacked version 110 archive, verified against its SHA-256 manifest. The model, production inputs, archived values, manuscript 108 and supplement 108 are unchanged. No new long-horizon production solver run, new Monte Carlo validation or likelihood optimisation.

## New executions

| Test | Result |
| --- | --- |
| Standalone C/FFTW smoke test | PASS, GCC 14.2.0, libfftw3-double3 3.3.10-2+b1, OpenMP, one thread |
| C/Python energy probe | Maximum absolute error 1.3322676295501878e-15, 1,134 entries (81 + 1,053) |
| Root grid | 81 distinct (i,j) pairs; all finite; gap and max(immediate,wait) identities exact in saved CSV |
| MASE and exhaustive tree checks (as part of C smoke script) | PASS: 1,107 weekly, 354 monthly, 575 comparisons, 4,113 policies |
| Figure replay | PASS: four archived PNGs pixel-identical, regenerated four PDFs; no PDF byte identity claimed |
| Initial-curve replay | PASS: 21 snapshot/history nodes match; max zero-rate error 4.999126113069963e-14 against rounded archive; max discount-factor error 4.1799896877137144e-13; solver zero-rate error 4.85722573273506e-17 |

Python 3.13.5, NumPy 2.3.5, pandas 2.2.3, SciPy 1.17.0, Numba 0.65.1, Matplotlib 3.10.8, Pillow 12.3.0, openpyxl 3.1.5. The C linker uses `FFTW_LIBS=-l:libfftw3.so.3` because the versioned runtime library exists but the development symlink is absent. With development files the default `-lfftw3` remains appropriate. The C test is a one-year illustrative problem with a flat 3% initial curve; no market curve was used. The C implementation is not the complete MATLAB/MEX production run. The figure comparison uses archived observations, not recomputed policy surfaces. Raw Bloomberg market quotes are not reproduced in this report.

## Commands

In a clean extracted copy, install `reproducibility/requirements.txt` and `reproducibility/requirements-optional.txt`. For the C test, enter `reproducibility` and use `FFTW_LIBS='-l:libfftw3.so.3' sh run_c_smoke.sh` on the tested Linux runtime-only system, or `sh run_c_smoke.sh` with developer libraries. Use a fresh copy each run; the script refuses to overwrite an existing curve/model. For figure replay from the repository root, use `python production_evidence/figures_replay/verify_figures111.py`. Requires LaTeX, Latin Modern, type1cm/type1ec, amsmath, dvipng and compatible fonts/versions. For the curve check use `python data/Bloomberg/derived/check_curve_snapshot111.py`; this reads cached values and writes no market data. Historical 109 tests are reported separately in TEST_REPORT.md.

The repository's earlier .gitignore excluded two archived logs included in SHA256SUMS.txt. Version 111 explicitly preserves those two logs, so a clean Git clone can verify the manifest. Generated models, binaries and temporary outputs are excluded. The software and data licence scopes are documented separately. Full production surfaces are on Ruche; the public replication scope is deliberately limited.
