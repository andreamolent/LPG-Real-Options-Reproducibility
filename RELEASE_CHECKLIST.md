# Release verification — version 1.1.0

- Previous version 1.0.0 and DOI 10.5281/zenodo.25231613 remain unchanged.
- Current article and supplement incorporate the recovered K=12 pilot and terminology revisions. The final archive citation and AI disclosure are updated; no mathematical statement, table body or numerical result was changed in this final editorial update.
- Original MASE and Eurostat inputs and exact Bloomberg workbook retained with separate attribution.
- Original research software, including Lean, licensed under GPL-3.0-or-later; no blanket licence over data or manuscript.
- Fixed-input empirical, illustrative C/FFTW, curve and figure replays documented in earlier verification reports; not a full production rerun.
- The standalone calibrated example and K=12 archive verification were rerun in the preparation of this update. The original pilot valuations and likelihood optimisation were not rerun.
- Lean 4.19.0/Mathlib 4.19.0 build and axiom audit: 50 declarations, original successful CI runs #2 and #3; reviewed-source hashes and dependency manifest retained. Scope limitations recorded in `formalization/SCIENTIFIC_REVIEW.md`.
- Version-specific DOI reserved: https://doi.org/10.5281/zenodo.25382188. Registration and public access require publication of the record.

Before tagging/publishing: author reviews the AI-assisted source, scope and disclosure; confirm staged changes, verify the release checksums against the committed Git archive, and ensure the Zenodo upload is the exact archive of the tagged commit. The full production policy surfaces and operator binaries are not included. See `verification/RELEASE110.md` and the earlier `verification/EDITORIAL113.md` for evidence and limits.
