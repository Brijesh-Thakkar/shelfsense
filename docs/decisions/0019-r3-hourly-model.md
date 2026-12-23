# 0019: R3, a model of the sales in one hour

Date: 2026-12-23. Status: accepted, before R3 was scored. Code: `recovery/hourly.py`. The settings are
in `config/recovery.yaml`, under `r3`.

R3 is the challenger of R2 (PRD section 4). It predicts the sales of one series in one hour of one day,
and uses that to fill the hours that a stockout hid.

## What it learns from

- **Hours seen in full only.** Flagged hours are left out. The hour just before a stockout is left out
  too, because stock ran out during it.
- **A fixed random sample**: 40,000 hours of each day. That is at most 3.6 million hours up to day 90,
  and the settings refuse more than 10 million. Each day has its own random numbers, so a later cutoff
  adds days and changes no sample.
- **The Tweedie loss.** It is smallest at the mean, and it fits sales that are often exactly 0.
- 200 rounds and 63 leaves, the same as the model of expected demand. Nothing else was searched.

## What it knows

| Input | Same as expected demand (0015) |
| --- | --- |
| All date-safe features of the day before | yes |
| Price, activity, kind of day, weather, discount-0 flag of the day itself | yes |
| First-level category | new: products of a category share an hourly pattern |
| Hour of the day | new |

The demand in the features is that of R1, with R1's own exposure. So R3's exposure changes no feature.

**The day's own sales and stock are not inputs.** Decision 0010 holds for R0 to R3: the sales of a day
enter only through `S`. So R3 cannot notice that a day is busier than usual. R2 can, because its
formula compares `S` with what was expected of the same hours. This is the largest handicap of R3.

## How a day is filled

    recovered = sales in unflagged hours
              + predictions of the flagged hours
              + (1 - exposure) x prediction of the hour before a stockout

Recovered demand is never below actual sales, and a day seen in full keeps its sales. Both rules are
applied after every method, in the same place.

- The blocks of days are those of expected demand: a new model every 7 days, trained only on earlier
  days. Days 1 to 21 come before the first model, and get the answer of R1.
- **R3 gives no interval and no draws.** Coverage is "none" in every table.

## Its two choices

Both are made on days 43 to 62, with the rule of R1 and R2: the lowest WAPE, and of all within 0.1
points of it, the one with the WPE closest to 0. Every option is in `docs/recovery-choices-r3.md`.

- **Exposure** of the hour before a stockout: 0.5, 0.75 or 1. It is used after the model, so no model
  is trained again for it.
- **Tweedie power**: 1.2, 1.5 or 1.8.

**Picked: exposure 0.5 and power 1.2.** Both are the lowest value that was allowed, so a lower one might
be better still. REC-3 allows no lower exposure, and no other power was tried after this result.

## Known limit

Hours in stock are not typical hours. Busy days run out, so the evening hours that R3 learns from come
from quieter days than the evenings it has to fill. That pulls R3 downwards.

No model is saved or loaded, and there are no SHAP values (decision 0018).
