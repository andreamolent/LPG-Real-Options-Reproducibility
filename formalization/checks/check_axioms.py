"""Fail closed if a theorem is missing from audit or depends on nonstandard axioms."""
from pathlib import Path
import re
import sys

ROOT = Path(__file__).resolve().parents[1]
allowed = {"propext", "Classical.choice", "Quot.sound"}
expected = {"GPL." + n for f in (ROOT / "GPL").glob("*.lean")
            for n in re.findall(r"^theorem (\w+)", f.read_text(encoding="utf-8"), re.M)}
audit = set(re.findall(r"^#print axioms (\S+)", (ROOT / "Audit.lean").read_text(), re.M))
if expected != audit:
    sys.exit(f"Audit coverage mismatch: {expected ^ audit}")
text = Path(sys.argv[1]).read_text(encoding="utf-8")
found = {}
for name, axioms in re.findall(r"'([^']+)' depends on axioms:\s*\[([^\]]*)\]", text):
    found[name] = {a.strip() for a in axioms.split(",") if a.strip()}
for name in re.findall(r"'([^']+)' does not depend on any axioms", text):
    found[name] = set()
if expected != set(found):
    sys.exit(f"Missing or extra audited declarations: {expected ^ set(found)}")
for name, deps in found.items():
    if deps - allowed:
        sys.exit(f"Unexpected axioms in {name}: {deps - allowed}")
print(f"Axiom audit passed for {len(found)} theorems; only permitted standard axioms used.")
