# 0020: What is frozen before the judging run of gate G2

Date: 2026-12-23. Status: proposed, waits for the owner's review. **Written before this code scored
any method on days 63 to 90.** Nothing below may change after that run.

One earlier look exists. PRD section 4 reports a quick prototype of R2 on days 63 to 90, before this repo
had a judge: 17.0% WAPE and +3.5% WPE, with `k` = 4 and another pretend stock. So these days were not
completely unseen when R2 became the main method. No setting here was chosen by those numbers.

## The chosen method is R2

Picked on days 43 to 62, realistic hiding, days with no flag in all 24 hours
(`docs/recovery-results.md`):

| Method | WAPE | WPE | Coverage of the 80% interval |
| --- | ---: | ---: | ---: |
| R0 | 38.3% | -38.3% | none |
| R1 | 22.1% | +2.4% | none |
| **R2** | **15.3%** | **-3.1%** | **78.0%** |
| R3 | 15.3% | -6.3% | none |

R2 minus R3 is -0.0 points of WAPE, with an interval of -0.1 to +0.0. The rule set beforehand says that
within 0.5 points R2 is preferred, because it is simpler and gives an interval. R3's bias is also
outside the 5% of the gate.

R3 is better than R2 where hiding does not depend on sales: by 1.0 point of WAPE under random hiding,
and by 1.4 on full-day stockouts. The gate does not use those tables, and they do not change the choice.

## Every frozen setting

The files in `config/` as they are at commit `4b6a4e9`. The values that decide the result:

| Part | Setting | Where |
| --- | --- | --- |
| Chosen method | `r2` | `recovery.yaml`, `chosen_method` |
| The hour before a stockout counts for | R1: 1, R2: 0.75, R3: 0.5 | `last_hour_exposure` |
| Scaling (R1, and the start of R2) | 3 store clusters, pattern lean of 100 days, scale from a share of 0.1, no hours always observed | `recovery.yaml` |
| Smallest groups | pattern 30, series average 1, category median 30 | `minimum_rows` |
| R2: `k` | one for all tiers, estimated from the data, start 4, limits 0.05 to 100, split hours 9, 12, 15 and 18, at least 1,000 days | `r2.trust` |
| R2: interval | 80%, spread from 20 groups of at least 1,000 days | `r2.interval`, `r2.spread` |
| R2: expected demand | 15,000 training series, days from 8, never below 0.01, Poisson loss, 200 rounds | `r2.expected` |
| R3 | Tweedie power 1.2, 40,000 hours of each day, at most 10 million, 200 rounds | `r3` |
| Both LightGBM models | learning rate 0.05, 63 leaves, at least 200 rows in a leaf, 0.8 of the features | `parameters` |
| Weekly blocks | first model on day 22, then one for every 7 days | `r2.expected` |
| Features | all | `features.yaml` |
| Tiers | low up to 0.515, medium up to 0.895349, from days 1 to 62 | `tiers.yaml` |
| Realistic hiding | average of 14 days before, factor with center 0.1 and spread 0.44 | `judge.yaml`, `pretend_stock` |
| Random hiding | missing rate 0.3, window 30 days, blocks of 3 to 7 hours, block chance 0.1 | `random_hours` |
| Full-day hiding | 4% of in-stock days | `full_days` |
| Judging cutoffs | 69, 76, 83 and 90 | `cutoffs` |
| Bootstrap | 2,000 resamples of stores, 95%, at least 10 stores | `gates.yaml` |
| Seeds | every seed in these files | all |

R2 keeps 0.75, although 0.5 had less bias on the tuning days (-0.7%). The rule that picked it was set
before those scores, and choosing by the gate's own number now would be tuning towards the gate.

## The exact rule

> The chosen method beats R0 and R1 on WAPE in the realistic hiding test, with a 95% interval for the
> difference that excludes zero. WPE is within 5% of zero.

How the code reads it (`gates/g2.py`):

- **Days**: 63 to 90, realistic hiding, days with no flag in all 24 hours and at least one hidden hour.
  Rows with discount 0 are included.
- **WAPE**: R2 minus R0, and R2 minus R1. Each difference must be below 0, and so must the upper end of
  its 95% interval, from 2,000 resamples of whole stores.
- **WPE**: the value itself, not its interval, must be from -5% to +5%.
- **Also needed**: the leakage tests and the known-answer tests pass, and all code is committed. They
  run first. If one fails, the judging days are not opened.

Only R2 is judged. If another method scores better on these days, the report says so, and nothing is
switched. Random hiding, full-day stockouts and all groups are reported, and decide nothing.

## My prediction

| Days 63 to 90, R2 | Prediction | Likely range |
| --- | ---: | ---: |
| WAPE | 15.3% | 14.5% to 16.5% |
| WPE | -3.4% | -5.0% to -1.8% |
| R2 minus R1, WAPE | -7 points | -9 to -5 |

These are judgements, not measurements.

- **The WAPE part will almost surely pass.** The gap to R1 was 6.8 points, and its interval was 0.5
  points wide.
- **The WPE part is the risk.** On the tuning days the bias was -3.2%, -2.5% and -3.6% in the three
  weeks: steady, but always too low. On single days it ranged from -0.6% to -7.8%. So 1.6 to 1.9 points
  are left before the gate fails.
- **I put the chance that the gate fails at about 12%**, nearly all of it from a WPE below -5%. Demand
  keeps rising, and expected demand follows it with a delay, so a larger miss is more likely than a
  smaller one.

## Known limits

- **1 to 4 hidden hours**: R2 is 6.5% too low there, and its 80% interval holds only 67.7% of the days.
- **Random and full-day hiding**: R2 is 9.7% and 10.0% too high, and most for quiet products: +23.1% and
  +27.3% in the low tier. Expected demand leans high for them, and little or nothing is seen that could
  correct it.
- **Some categories are far off**: category 5 is 15.5% too low, with a coverage of 53.9%.
- **The scored days are quiet ones.** Only days that were really in stock have a known truth, and those
  lean towards low demand. Nothing here proves how good recovery is on real stockout days.
- **The pretend stock was fitted on the tuning days.** If stock ran out differently in June, the hiding
  is less realistic there. The report shows the gap between the two curves.
- **The prototype was too high (+3.5%) where the tuning days are too low (-3.1%).** Its hiding was
  different, so the two do not compare, but it is a reason not to be too sure of the sign.
- **The tuning days helped to choose R2**, so its scores there are slightly flattering.

## How the command was rehearsed

- On the tuning days, `make rehearse-g2` passed at commit `4b6a4e9`: 64 minutes and 3.41 GB. Its tables
  are the same as in `docs/recovery-results.md`.
- On synthetic data, a pass, a failure (exit code 1), a crash and a hard kill halfway all did what they
  should. A run that stops keeps its line in the log and writes no result.
- One of the four cutoffs at the size of the judging run needed 4.23 GB and 30 minutes. Days 63 to 90 in
  that file were copies of days 35 to 62. **All four together were not measured at that size.** I expect
  about 2 hours and less than 5 GB.

## After the run

No method, setting or threshold changes, whatever the result. A failed gate is written down as it is,
with a diagnosis by tier, by hours hidden and by WPE. The owner decides about one more attempt.
