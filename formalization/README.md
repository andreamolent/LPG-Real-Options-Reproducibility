# Formalization companion — machine-checked Lean 4 results

**Status: BUILD AND AXIOM AUDIT PASSED.** On 18 December 2026, GitHub Actions run #2 reported a successful Lean 4.19.0 build and an axiom audit covering all 50 theorem declarations in six modules, at commit [`a071a6e`](https://github.com/andreamolent/LPG-Real-Options-Reproducibility/commit/a071a6e24a196f39c0c454de29243ad0ab4d4803). Run #3 repeated the successful build and audit at [`54a0f01`](https://github.com/andreamolent/LPG-Real-Options-Reproducibility/commit/54a0f01c70cfeb859b90d046101ea808f3f64aa5), with the same resolved dependency manifest. The archived report identifies only `propext`, `Classical.choice`, and `Quot.sound` as transitive axiom dependencies; no theorem depends on `sorryAx` or other unexpected axioms. The verification concerns the stated Lean propositions, not all mathematical or computational claims in the manuscript. See `THEOREM_MAPPING.md`, `SCIENTIFIC_REVIEW.md`, and `verification/a071a6e/` and `verification/54a0f01/`. Author review of the AI-assisted scripts and their correspondence with the manuscript remains a separate release step.

Companion to Andrea Molent, *Real options with endogenous technical expiry: a hybrid numerical approach to LPG conversion*. This companion is included in version 1.1.0 of the replication archive (DOI: https://doi.org/10.5281/zenodo.25382188); it is not part of version 1.0.0 (DOI: https://doi.org/10.5281/zenodo.25231613). The exact pre-release LaTeX files used for the AI-assisted scientific scope review are preserved under `../verification/lean_paper_baseline/journal/`, with hashes in `SOURCE_SHA256.txt`. The current article differs editorially in its availability statement, archive citation, corresponding-author label and AI disclosure, not in mathematical or numerical results.

## Contents

- `GPL/Core.lean`: real algebra, positive discounted transitions, local loss and action-margin identities.
- `GPL/Bellman.lean`: finite-state Bellman recursion, reachable expiries, no-expiry reduction, global and local expiry-loss results.
- `GPL/ComparativeStatics.lean`: convexity closure and finite-policy exposure envelopes; cost and mileage comparisons.
- `GPL/Cubature.lean`: finite conditional Jensen and constructive two-point moment feasibility.
- `GPL/Stability.lean`: signed linear propagator errors and finite-horizon residual iteration.
- `GPL/Duality.lean`: conditional finite-outcome implication of weak duality.
- `THEOREM_MAPPING.md`: theorem-by-theorem correspondence and omissions, including the exact meaning of the finite specialization.
- `Audit.lean`: transitive axiom dependency reports for every declared theorem.
- `checks/check_math.py`: independent exact-rational checks of selected mathematical statements (not a Lean compiler or proof).
- `checks/verify.sh` and `checks/check_axioms.py`: build and verify the actual Lean axiom report.

## First build

Prerequisites: Git, Python 3, Bash, [Elan](https://github.com/leanprover/elan), network access to GitHub and Mathlib's cache. Lean and Mathlib are set to the compatible released version v4.19.0 (chosen for a stable, known interface, not as the newest release). The matching upstream toolchain was inspected at https://raw.githubusercontent.com/leanprover-community/mathlib4/v4.19.0/lean-toolchain.

From `formalization/`:

```bash
lake exe cache get
bash checks/verify.sh
```

The included `lake-manifest.json` records the exact dependency revisions from the successful build. Do not regenerate it when reproducing this version. `verify.sh` builds all six modules via `GPL.lean`, runs `Audit.lean`, then fails unless all 50 theorem reports are present and each depends only on the usual Lean axioms (`propext`, `Classical.choice`, `Quot.sound`), or none. It rejects `sorryAx` and other unexpected dependencies. Resolve any errors rather than relaxing the audit. Local exact arithmetic checks can be run separately with `python3 checks/check_math.py`.

## CI and release gate

The GitHub workflow `.github/workflows/lean-formalization.yml` installs the pinned Lean toolchain using Elan, retrieves Mathlib, builds the modules and runs the audit. It archives the verification logs and the manifest even if a step fails. Runs #2 and #3 succeeded; their original logs are preserved under `verification/a071a6e/` and `verification/54a0f01/`. The second manifest and axiom report are byte-identical to the first. `verification/REVIEWED_SOURCE_SHA256.txt` identifies the locally reviewed source files (relative to the repository root); compare them with the committed Git blobs before release. The audit refers to the source commit recorded in `environment.log`, not to later commits that merely archive the evidence. If a later build fails, resolve the error without introducing placeholders or relaxing the allowed-axiom set.

The AI-assisted source-to-manuscript scope review is recorded in `SCIENTIFIC_REVIEW.md`; independent author review and approval remain required. Even after a successful build, review `THEOREM_MAPPING.md` against the manuscript: formal verification establishes exactly the typed statements, not all mathematical claims in the article. The continuous model, global stochastic policy optimality, full consistency/convergence results, actual production solver, and simulation penalty centring are excluded. Verify that the license is consistent with the companion repository before publishing. The author should review the AI-assisted scripts and disclose their development in the applicable statements. Do not claim they have been personally reviewed until that is true.

After a successful build, axiom audit, and author review, record the commit, toolchain, resolved manifest and CI log. Then make a versioned release on GitHub and include it in a new Zenodo deposit/version if desired. Before publishing a versioned archive, the author should review the scope and the scripts. The source branch and the two successful audit commits are retained in Git history. The current audit establishes machine checking of the 50 typed statements, not author approval or full-paper formalization.
