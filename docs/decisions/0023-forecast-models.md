# 0023: M1 and B2, and what is equal between them

Date: 2026-12-24. Status: accepted, before any forecast was scored. Settings: `config/forecast.yaml`.

## One question, one difference

B2 shows what recovery is worth. So M1 and B2 share the code, the rows, the random horizons, the 15,000
training series, the features, the settings and the seeds. They differ in one thing, the demand:

| | M1 | B2 |
| --- | --- | --- |
| Demand in the features | mean of R2 | raw sales |
| Target | a random draw of R2 | raw sales |

- **A draw, not the mean.** A mean hides how uncertain a stockout day is, and the ranges would come out
  too narrow (REC-4). Each row gets one of the three draws of R2, picked with a fixed seed.
- On a day with no flag in all 24 hours every draw is the sales, so both have the same target there.
- **R2 runs once per cutoff**, on days up to that cutoff. One run for all cutoffs would leak through
  the hourly pattern. A test makes that mistake on purpose and catches it.

## The models

- One LightGBM model per quantile, with the pinball loss. Each horizon is forecast directly, with days
  ahead as a feature, and no prediction is fed back (FC-1).
- One training row per series and target day, with a random horizon (FC-2).
- They learn from 15,000 of the 50,000 series and predict for all.
- The quantiles are sorted, and nothing is below 0 (FC-4).
- Models live in memory only. No model file is written or read, and no SHAP value is asked for (0018).

## Choices on the tuning days

Both rules were fixed before the first score. They use days 42 to 62 with no flag in all 24 hours.

1. **Settings.** 31, 63 or 127 leaves, all else equal. The lowest pinball loss wins, averaged over M1
   and B2. If M1 alone decided, B2 would be a weaker opponent.
2. **Point forecast**, for each model alone: the median, or the plain average of the seven quantiles. The
   lowest WAPE wins. Of all within 0.5 points of it, the one with the WPE closest to 0 wins.

## Limits

- The plain average of the seven quantiles is not exactly the mean of the forecast. The outer quantiles
  count as much as the inner ones, so for skewed demand it is probably a little above the mean.
- The errors of `mu` in R2 are the same in many days of one series, and the draws do not show that
  (0017). So the ranges of M1 may still be too narrow for series with many stockouts.
