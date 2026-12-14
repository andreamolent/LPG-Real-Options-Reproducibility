# Version 109 verification

Executed in Python 3.13.5, NumPy 2.3.5, pandas 2.2.3, SciPy 1.17.0, Numba 0.65.1 and statsmodels 0.14.6.

| Check | Result |
| --- | --- |
| MASE cleaning | Passed; 1,107 weekly and 354 monthly rows, max difference 4.44e-16 |
| Bellman exhaustive checks | Passed; 12 cases, 575 comparisons, 4,113 policies; max error 1.78e-15 |
| HICP parser | Passed synthetic tests |
| Empirical preparation | Passed; 1,099 weekly, 322 monthly, 99 recent pairs per phase |
| Likelihood replay | Passed; 12 fits; max absolute BIC difference 2.5011104298755527e-12 |
| Illustrative hybrid | Passed; six scenarios; maximum value difference 2.842170943040401e-14 |
| Three-bridge | Passed; 152/152 rows feasible; no fallbacks |
| C smoke test | Model export completed, linker failed because `-lfftw3` was unavailable. Not a new pass. Archived earlier pass is retained. |

The auxiliary review addendum's synthetic economic and primal-dual tests passed; the four economic tables matched 19 rows of manuscript 108. Plot regeneration timed out in this environment, so archived figures were restored. The previous pixel-identical comparison is historical evidence, not a new successful replay.

A Python startup warning from the preparation environment's unrelated spreadsheet runtime was observed, but successful test processes exited 0. No production calculation or new fit was run.
