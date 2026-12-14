# Production addendum 109 — REVIEW ONLY

This separate staging package contains selected archived production sources, table and figure inputs, numerical comparators, and Bloomberg-derived rate inputs. It is not a public release. The author reported that institutional use and sharing are permitted; public redistribution terms have not been independently established. Source: Bloomberg, data accessed through the University of Udine institutional subscription.

`data/Bloomberg/derived/` includes the 21-node curve (4 December 2026), solver-format curve, calibration outputs and scripts. The original workbook `GPL_download_Bloomberg_revisionato(1).xlsx` has now been recovered and is stored in `data/Bloomberg/raw/`; its hash matches the original calibration input. Recorded SHA-256: `0a8acd873092318418a0fe2794fcc30e4c29d5993495133ddec12cb59c73c676`. Do not replace it or the actual production curve with synthetic input.

`production_evidence/` contains candidate source and selected reference data from the private evidence package 105. Historic launch scripts, private protocols and HICP transcription are intentionally omitted. Exact archived source paths may require adaptation; the production drivers are not certified portable. Full operator binaries and policy surfaces are absent.

Review source rights and data redistribution before moving any content into the clean public release. The proposed licence for original research code is documented separately in SOFTWARE_LICENCE.md; it does not license market data.

## Verification

Run the following from the respective directories after installing the core Python dependencies:
- `economic96`: `python test96.py` — passed 15 synthetic scenario patches.
- `validation93`: `python test93.py` — passed synthetic policy/dual checks, not a new Monte Carlo valuation.
- `tables`: `python check_economic_tables.py /path/to/manuscript108.tex` — passed 19 archived table rows.
- `figures_replay`: `python plot99.py` — requires Matplotlib and the LaTeX fonts/packages listed in the script. Earlier replay produced pixel-identical PNGs; Version 109 replay timed out. Original archived figure files are retained.

The C/FFTW smoke test belongs to the core and uses an illustrative curve. Production inputs must never be substituted in it. Neither the production solver nor the full Monte Carlo validation has been rerun.
