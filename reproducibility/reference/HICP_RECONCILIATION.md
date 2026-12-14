# HICP vintage reconciliation (version 106)

## Source snapshot

- Publisher: Eurostat (ESTAT).
- Dataset: `prc_hicp_minr`, HICP ECOICOP version 2.
- Selection: Italy (`geo=IT`), all items (`coicop18=TOTAL`), monthly (`freq=M`), index 2025=100 (`unit=I25`).
- Dataset metadata update: 1 December 2026, 11:00 CET.
- JSON-stat response: 371 observations, January 1996--November 2026.
- The JSON response was supplied by the author. Its internal source label, dataset identifier, update timestamp, dimensions and values were checked; the preparation environment did not independently fetch the HTTP response.

## Comparison with the archived historical series

The paper's deflator sample is January 1997--October 2026. The normalized Eurostat snapshot contains all 358 required monthly observations. A direct month-by-month numerical comparison with the archived historical transcription used in the original analysis gives:

- matched observations: **358/358**;
- missing months: **0**;
- numerical mismatches: **0**;
- interpolation or imputation: **none**.

The archived transcription itself is not redistributed. The comparison establishes equality of the values used in the paper over the full retained sample; it does not establish that the archived third-party file may be redistributed.

The response also contains November 2026, value 105.9, flagged `e` (estimated). This observation is outside the paper's sample and is not used in the calibration. The retained sample has no status flags.

## Calibration replay

Using the included `hicp_normalized.csv`, `prepare_empirical.py` reconstructs 1,099 weekly and 322 monthly deflated observations and 99 recent return pairs in each phase. `check_likelihood.py` re-evaluates the twelve archived recent K=24 fits at their stored parameter vectors. The maximum absolute BIC difference from the archived values is 2.5011104298755527e-12. This is a fixed-parameter likelihood replay, not a re-optimization or a repetition of all model-selection stages. No parameter or calibration result was changed.

## Files and hashes

- Raw JSON snapshot: `data/HICP_Eurostat_2026-12-01/eurostat_raw.json`
- Normalized sample: `data/HICP_Eurostat_2026-12-01/hicp_normalized.csv`
- Provenance: `data/HICP_Eurostat_2026-12-01/provenance.json`

Raw JSON SHA-256: `edaf86644c3bebd70eecfe5d9f0da8a3d1953931bd51877eb3c949b6f6d05f83`

Normalized CSV SHA-256: `ef9439c1de502308ceba97976295e6b204eb6b042cee108ddec8a0f3aed4773c`

Source DOI: https://doi.org/10.2908/prc_hicp_minr

API selection URL: `https://ec.europa.eu/eurostat/api/dissemination/statistics/1.0/data/prc_hicp_minr?lang=EN&freq=M&unit=I25&coicop18=TOTAL&geo=IT`
