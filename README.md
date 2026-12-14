# LPG Real Options — replication package (110 preparation)

**Research article:** Real options with endogenous technical expiry: a hybrid numerical approach to LPG conversion.

**Author:** Andrea Molent, Department of Economics and Statistics, University of Udine, Italy.

**Scientific baseline:** Version 108. Manuscript, supplement, figures, model and numerical results are unchanged.

**Status: PRIVATE REVIEW.** This is a clean staging package for a future public repository, not a release or a Zenodo deposit. It includes the newly recovered market-data workbook. Do not make it public until the applicable data redistribution terms, source ownership and privacy review are complete.

| Directory | Contents |
| --- | --- |
| `manuscript/` | Version 108 LaTeX, PDFs and figures |
| `reproducibility/` | Fuel-price and HICP inputs, source code, reference results and tests |
| `data/Bloomberg/raw/` | Original workbook, verified against the archived SHA-256 |
| `data/Bloomberg/derived/` | Actual production curve, rate calibration code and outputs |
| `production_evidence/` | Selected production drivers, validation routines, plotting and table inputs |
| `verification/` | Previous version 109 test results and workbook recovery check |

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

The optional `sh run_c_smoke.sh` needs a C compiler, OpenMP and FFTW development/linker files. Run it in a fresh extracted copy with no production curve. It passed in the earlier preparation environment but could not be linked in the Version 109 environment; see `verification/TEST_REPORT.md`.

The quick start remains an independent illustrative benchmark. It does not substitute a flat-rate curve for the actual market inputs in the article. The production scripts may require path/dependency adjustments and the full policy surfaces and production operator binaries are not included. No new production run or interest-rate fit was performed in this preparation. See `production_evidence/README.md` and `verification/TEST_REPORT.md` for limits of the previous verification.

## Data attribution and software licence

- MASE: Italian Ministry of Environment and Energy Security (IODL 2.0, with attribution).
- Eurostat: HICP, Italy, all items, monthly, 2025=100; https://doi.org/10.2908/prc_hicp_minr.
- Bloomberg: data accessed through the University of Udine institutional subscription. See `data/Bloomberg/PROVENANCE.md` and `data/Bloomberg/raw/README.md`.

The chosen licence for original research code is GPL-3.0-or-later, subject to ownership and final release review; it does not cover third-party datasets or software. See `SOFTWARE_LICENCE.md`, `LICENSES/GPL-3.0.txt` and `reproducibility/DATA_RIGHTS.md`. No general licence is granted to the entire archive.

## Public release and citation

Create a separate repository from an approved snapshot with a fresh Git history, not a fork or a visibility change of the complete private archive. Retain the current private repository independently. Archive the approved release on Zenodo and cite the exact DOI once it exists. No DOI has been reserved.
