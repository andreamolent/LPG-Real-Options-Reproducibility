# Verification evidence — 18 December 2026

- Source commit: `54a0f01c70cfeb859b90d046101ea808f3f64aa5`
- Branch: `lean-formalization`
- GitHub Actions: Lean formalization #3
- Lean: 4.19.0 (6caaee842e94)
- Mathlib: c44e0c8ee63ca166450922a373c7409c5d26b00b
- Outcome recorded in the supplied artifact: successful build and axiom audit of all 50 declarations.
- Standard axiom dependencies: propext and Quot.sound (50 each), Classical.choice (48). No unexpected axiom dependencies.

These eight files are preserved from the supplied second successful artifact, `lean-audit (1).zip`, SHA-256 `6dd4ea905366f67936e2a35527bce93440d35446734472433ce5f9427764104c`. The manifest, build log, axiom log, audit summary and status are byte-identical to the corresponding files archived from run #2. The environment and dependency logs differ, as expected for a different source commit and dependency initialization. The original Python axiom checker was rerun on both archived axiom logs, with success. No Lean compilation was repeated locally. No proof sources were modified in this documentation review.

This evidence supports repeatability of the build with pinned dependency revisions. It does not establish semantic equivalence with every theorem in the manuscript, verify the production solver, or certify the continuous model. See `../../SCIENTIFIC_REVIEW.md` for the scope review and remaining release checks.
