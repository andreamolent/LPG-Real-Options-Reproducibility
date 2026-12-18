# Verification evidence — 18 December 2026

- Source commit: `a071a6e24a196f39c0c454de29243ad0ab4d4803`
- Branch: `lean-formalization`
- GitHub Actions: Lean formalization #2
- Lean: 4.19.0 (6caaee842e94)
- Mathlib: c44e0c8ee63ca166450922a373c7409c5d26b00b
- Outcome: successful build of six modules and audit of 50 theorems.
- Standard axiom dependencies: propext and Quot.sound (50 each), Classical.choice (48). No unexpected axiom dependencies.

These eight files were recovered from the downloaded `lean-audit.zip` artifact. The archive's SHA-256 is `eb53ecf0d5592cfb036878826104234ccb454b07b53d385b47c88f598859869b`. The theorem names were compared with the candidate source files and the original Python audit checker was rerun on the archived axiom log. No Lean compilation was repeated locally. No Lean sources were changed in this documentation update. The successful run emitted non-fatal linter warnings. The logs do not establish numerical solver verification or a full formalization of the manuscript.
