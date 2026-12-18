# LPG Real Options — reproducibility package (version 1.1.0)

**Research article:** Real options with endogenous technical expiry: a hybrid numerical approach to LPG conversion.

**Author:** Andrea Molent, Department of Economics and Statistics, University of Udine, Italy.

**Scientific baseline:** Version 108 results, with the subsequent documented manuscript revisions, including the recovered matched K=12 pilot, and an independent reduced example. Version 1.1.0 updates the manuscript, archives the recovered evidence and adds a machine-checked Lean 4 companion. It is not a new production valuation or calibration.

**Release:** 1.1.0. Version-specific archival DOI: [10.5281/zenodo.25382188](https://doi.org/10.5281/zenodo.25382188) (registered on publication). The previous release 1.0.0 remains separately archived at [10.5281/zenodo.25231613](https://doi.org/10.5281/zenodo.25231613).

| Directory | Contents |
| --- | --- |
| `manuscript/` | Current article and supplement, LaTeX and PDFs (stable internal filenames), original figures |
| `reproducibility/` | Fuel-price and HICP inputs, source code, reference results and tests |
| `data/Bloomberg/raw/` | Original workbook, verified against the archived SHA-256 |
| `data/Bloomberg/derived/` | Actual production curve, rate calibration code and outputs |
| `production_evidence/` | Selected production drivers, validation routines, plotting and table inputs |
| `verification/` | Historical test reports, provenance checks, release notes and exact manuscript sources used in the Lean scope review |
| `evidence/matched_k12/` | Original archived K=12 fits, eight pilot valuation outputs and verification script |
| `examples/calibrated_hybrid/` | Standalone calibrated Python example, inputs and reference checks |
| `formalization/` | Lean 4 sources, pinned manifest, theorem mapping and original audit reports |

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

## Additional checks in version 1.1.0

The calibrated example is a reduced independent reconstruction using the actual calibrated F0 inputs and curve, not the production solver. From `examples/calibrated_hybrid/`, install its own requirements and run `python verify.py`. See its README for interpretation and limitations.

From `evidence/matched_k12/`, run `python verify_k12.py` with NumPy installed. This verifies original file hashes, input annualisation, BIC arithmetic and the 16 rounded cells of Table 10 against archived outputs; it does not rerun the valuation or calibration.

The Lean companion contains 50 verified theorem declarations, including auxiliary lemmas, in six modules. GitHub Actions runs #2 and #3 (commits `a071a6e` and `54a0f01`) succeeded with Lean and Mathlib 4.19.0; the latter repeated the audit with pinned dependencies. No reported theorem depends on `sorryAx` or other unexpected axioms. See `formalization/README.md`, `formalization/THEOREM_MAPPING.md`, `formalization/SCIENTIFIC_REVIEW.md` and the archived audit logs. The formalization concerns selected finite-state statements; it does not establish optimality for all adapted policies, stochastic consistency/convergence, correctness of the production solver or centring of production simulation penalties.

## Data attribution and software licence

- MASE: Italian Ministry of Environment and Energy Security (IODL 2.0, with attribution).
- Eurostat: HICP, Italy, all items, monthly, 2025=100; https://doi.org/10.2908/prc_hicp_minr.
- Bloomberg: data accessed through the University of Udine institutional subscription. See `data/Bloomberg/PROVENANCE.md` and `data/Bloomberg/raw/README.md`.

The licence for original research code, including original Lean sources and verification scripts, is GPL-3.0-or-later; it does not cover third-party datasets or software. See `SOFTWARE_LICENCE.md`, `LICENSES/GPL-3.0.txt` and `reproducibility/DATA_RIGHTS.md`. No general licence is granted to the entire archive.

## Release and citation

The companion GitHub repository is https://github.com/andreamolent/LPG-Real-Options-Reproducibility. Archive citation: Molent, A. (2026). *Real options with endogenous technical expiry: a hybrid numerical approach to LPG conversion — Reproducibility package* (version 1.1.0). Zenodo. https://doi.org/10.5281/zenodo.25382188. Cite the deposited version rather than a moving branch. See `CITATION.cff` and `RELEASE_CHECKLIST.md`. The full historical development archive is not part of this package; the selected K=12 recovery dossier is included.
