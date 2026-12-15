# LPG Real Options — reproducibility package (version 1.0.0)

**Research article:** Real options with endogenous technical expiry: a hybrid numerical approach to LPG conversion.

**Author:** Andrea Molent, Department of Economics and Statistics, University of Udine, Italy.

**Scientific baseline:** Version 108 scientific results; editorial revision 113 updates data availability, provenance and archive citation only.

**Release:** 1.0.0. The source workbook and derived market inputs are included with attribution. Version-specific archival DOI: [10.5281/zenodo.25231613](https://doi.org/10.5281/zenodo.25231613).

| Directory | Contents |
| --- | --- |
| `manuscript/` | Editorial revision 113 LaTeX and PDFs (stable internal filenames), original figures |
| `reproducibility/` | Fuel-price and HICP inputs, source code, reference results and tests |
| `data/Bloomberg/raw/` | Original workbook, verified against the archived SHA-256 |
| `data/Bloomberg/derived/` | Actual production curve, rate calibration code and outputs |
| `production_evidence/` | Selected production drivers, validation routines, plotting and table inputs |
| `verification/` | Test reports, reference results and provenance checks (109--113) |

## Quick start

Use a fresh Python virtual environment (Python 3.13 tested). From `reproducibility/`:

```sh
python -m pip install -r requirements.txt
python run_checks.py --hybrid
python check_three_bridge.py . output/three_bridge109.csv
python test_fetch_hicp.py
python prepare_empirical.py data/HICP_Eurostat_2026-12-01/hicp_normalized.csv --out output/empirical109
python check_likelihood.py output/empirical109 --out output/likelihood109.csv
```

No data download is needed. The empirical likelihood check uses archived fitted parameter vectors; it does not re-optimise. The hybrid benchmark uses an illustrative flat 3% curve, not the market curve used in the paper.

The optional `sh run_c_smoke.sh` needs a C compiler, OpenMP and FFTW. Run it in a fresh extracted copy with no production curve. Version 111 passed with GCC 14.2 and FFTW 3.3.10; on Linux with only the runtime library installed, use `FFTW_LIBS="-l:libfftw3.so.3" sh run_c_smoke.sh`. See `verification/TEST_REPORT111.md`.

The quick start remains an independent illustrative benchmark. It does not substitute a flat-rate curve for the actual market inputs in the article. The production scripts may require path/dependency adjustments and the full policy surfaces and production operator binaries are not included. No new production run or interest-rate fit was performed in the preparation of this release. Version 111 independently replays the 21-node curve construction from cached workbook values, verifies the C smoke test, and regenerates all four figures pixel-for-pixel. See `verification/TEST_REPORT111.md`. See `production_evidence/README.md` and `verification/TEST_REPORT.md` for limits of the previous verification.

## Data attribution and software licence

- MASE: Italian Ministry of Environment and Energy Security (IODL 2.0, with attribution).
- Eurostat: HICP, Italy, all items, monthly, 2025=100; https://doi.org/10.2908/prc_hicp_minr.
- Bloomberg: data accessed through the University of Udine institutional subscription. See `data/Bloomberg/PROVENANCE.md` and `data/Bloomberg/raw/README.md`.

The licence for original research code is GPL-3.0-or-later; it does not cover third-party datasets or software. See `SOFTWARE_LICENCE.md`, `LICENSES/GPL-3.0.txt` and `reproducibility/DATA_RIGHTS.md`. No general licence is granted to the entire archive.

## Release and citation

The companion GitHub repository is https://github.com/andreamolent/LPG-Real-Options-Reproducibility. Archive citation: Molent, A. (2026). *Real options with endogenous technical expiry: a hybrid numerical approach to LPG conversion — Reproducibility package* (version 1.0.0). Zenodo. https://doi.org/10.5281/zenodo.25231613. Cite the deposited version rather than a moving branch. See `CITATION.cff` and `RELEASE_CHECKLIST.md`. The historical development archive is not part of this package.
