# Recovered matched K=12 pilot evidence

This selected dossier documents Table 10 of the current article and the associated calibration tables in the supplement. It preserves the original session-26 likelihood outputs and session-55 economic valuation inputs, launchers, eight root surfaces, metadata and logs, with historical supporting sources and a provenance register. The original recovered dossier is byte-preserved under `original_recovery/`; its internal `SHA256SUMS.txt` covers 76 files. `previous_calibration_audit.zip` is a separate historical likelihood check.

From this directory, with Python and NumPy installed, run `python verify_k12.py` to check the original file hashes, the annualised parameters, BIC arithmetic and agreement of all 16 rounded entries of Table 10 with the archived runs. `verification_current.json` records this archive check. It is not a new likelihood fit or solver run. The recovered materials are selected evidence, not the complete historical development archive or a guaranteed standalone production installation.

Part of version 1.1.0 (DOI: https://doi.org/10.5281/zenodo.25382188). Original software is covered by the repository software licence; data retain their own attribution and terms.
