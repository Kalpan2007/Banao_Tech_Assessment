# What we expect predictions.csv to score

`predictions.csv` holds a calibrated fraud probability for each of the 2,252 test claims (Jul-Sep 2026). There are no test labels, so this is an estimate from the monthly backtest.

## Backtest ranking quality (each month scored by a model trained only on earlier claims)

| Month | Claims | Frauds | PR-AUC (95% range) | ROC-AUC (95% range) |
|---|---|---|---|---|
| Apr 2026 | 705 | 9 | 0.282 (0.014 to 0.625) | 0.719 (0.534 to 0.893) |
| May 2026 | 711 | 14 | 0.013 (0.007 to 0.021) | 0.227 (0.119 to 0.351) |
| Jun 2026 | 720 | 22 | 0.446 (0.238 to 0.674) | 0.826 (0.707 to 0.932) |

Fraud base rate (what a random ranking scores on PR-AUC): about 0.025 after May.

## Labels frozen at 1 Jul: why August and September should score lower

Test claims can only use fraud labels up to 30 Jun 2026. A July claim's label information is 0-1 month old; a September claim's is 2-3 months old. We replayed June with its label information made older:

| Label information age (June claims) | Similar to | PR-AUC | ROC-AUC |
|---|---|---|---|
| fresh (cutoff 1 Jun) | July | 0.446 | 0.826 |
| 30 days older | August | 0.139 | 0.711 |
| 60 days older | September | 0.111 | 0.708 |

The model's strongest signal is "this outlet had confirmed fraud recently". As labels age, outlets that start cheating after June are invisible to it, so the ranking weakens month by month. Caveat: ageing June's labels by 30-60 days moves the cutoff back across the start of the new pattern (May), so this replay may exaggerate the drop; the real Aug-Sep decline depends on whether new outlets start cheating after June.

## Expected frauds in the test set

Sum of calibrated probabilities = **92.4 expected frauds** out of 2,252 (4.1%); by month: Jul 29.6, Aug 31.6, Sep 31.1. For comparison, the May-Jun fraud rate (2.52%) would give about 57. So the saved model expects about 60% more fraud than the recent rate implies: its calibration curve (chosen after looking at June, May left out) may be over-confident on test, or test fraud may really be higher. Treat it as a rough level, not a count. (In the Apr-Jun backtest the models expected fewer frauds than happened, mainly because May's new outlets were invisible to them.)

## What to write as the expected score

A stand-in for the whole test set - June's claims scored three times, with label information 0, 30 and 60 days old, pooled - gives **PR-AUC 0.22** (95% range 0.09-0.38) and **ROC-AUC 0.75** (0.63-0.85).

- **PR-AUC:** expect about **0.22** overall (month by month from about 0.45 for July down to about 0.11 for September), provided fraud keeps coming from outlets already on record. If new outlets start the fraud, as in May, it can fall toward the base rate (~0.03).
- **ROC-AUC:** expect about **0.75**.
- **Why:** June's backtest (the most test-like month) scored PR-AUC 0.446; older labels lower it as shown above; and the whole estimate rests on 22 June frauds.
