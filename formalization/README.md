# Formalization companion — candidate Lean 4 scripts

**Status: UNCHECKED / not certified.** Do not cite this package as a machine-checked proof. This revision expands the initial 11-declaration draft to 50 proposed theorem declarations in six Lean modules. All theorem bodies are provided as proof scripts; no intentional unproved placeholders or new axioms are used. Lean, Lake and Mathlib could not be installed in the authoring environment (GitHub DNS/network access failed). No successful Lean build, axiom audit on a real Lean log, or CI run has been observed. Tactic elaboration failures and corrections remain possible.

Companion to Andrea Molent, *Real options with endogenous technical expiry: a hybrid numerical approach to LPG conversion*. The previous public replication deposit is https://doi.org/10.5281/zenodo.25231613; this new companion is **not part of that version**. No public deposit was modified.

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
MATHLIB_NO_CACHE_ON_UPDATE=1 lake update
lake exe cache get
bash checks/verify.sh
```

The first command resolves dependencies and creates `lake-manifest.json`; it is not included because the dependencies could not actually be resolved locally. Keep the resolved manifest from the first successful build under version control. `verify.sh` builds all six modules via `GPL.lean`, runs `Audit.lean`, then fails unless all 50 theorem reports are present and each depends only on the usual Lean axioms (`propext`, `Classical.choice`, `Quot.sound`), or none. It rejects `sorryAx` and other unexpected dependencies. Resolve any errors rather than relaxing the audit. Local exact arithmetic checks can be run separately with `python3 checks/check_math.py`.

## CI and release gate

Copy the `formalization/` directory and the accompanying `.github/workflows/lean-formalization.yml` to the root of the existing LPG reproducibility repository, preserving the hidden `.github` directory. The workflow uses https://github.com/leanprover/lean-action and is triggered by changes or manual dispatch. The workflow is provided but has not been run. On GitHub, inspect the **Lean formalization** job, download its audit log and resolved manifest, and commit the latter. If the build fails, keep the status unchecked and fix the scripts; do not insert placeholders or add axioms to make the job pass.

Even after a successful build, review `THEOREM_MAPPING.md` against the manuscript: formal verification establishes exactly the typed statements, not all mathematical claims in the article. The continuous model, global stochastic policy optimality, full consistency/convergence results, actual production solver, and simulation penalty centring are excluded. Verify that the license is consistent with the companion repository before publishing. The author should review the AI-assisted scripts and disclose their development in the applicable statements. Do not claim they have been personally reviewed until that is true.

After a successful build, axiom audit, and author review, record the commit, toolchain, resolved manifest and CI log. Then make a versioned release on GitHub and include it in a new Zenodo deposit/version if desired. Until then, a draft branch or private test repository is preferable to a release that suggests formal certification.
