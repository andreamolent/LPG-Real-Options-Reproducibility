#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p checks/ci
rm -f checks/ci/environment.log checks/ci/build.log checks/ci/axioms.log checks/ci/audit.log checks/ci/status.txt
printf 'NOT VERIFIED\n' > checks/ci/status.txt
{
  git rev-parse HEAD || true
  lean --version
  lake --version
} 2>&1 | tee checks/ci/environment.log
lake build 2>&1 | tee checks/ci/build.log
lake env lean Audit.lean 2>&1 | tee checks/ci/axioms.log
python3 checks/check_axioms.py checks/ci/axioms.log 2>&1 | tee checks/ci/audit.log
printf 'BUILD AND AXIOM AUDIT PASSED\n' > checks/ci/status.txt
