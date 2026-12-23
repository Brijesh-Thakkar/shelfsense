# 0015: The expected demand of a day (mu)

Date: 2026-12-23. Status: accepted, before R2 was scored. The settings are in `config/recovery.yaml`,
under `r2.expected`.

## This is not a forecast

A forecast for day `d` is made before `d`. Recovery of day `d` happens after it. So the two may know
different things about `d`:

| About day `d` | Forecast | Expected demand |
| --- | --- | --- |
| Everything up to `d` - 1 | yes | yes |
| Price, activity, non-working day | as planned | yes |
| Whether the recorded discount was 0 | **no** (0008) | yes, the day is over |
| Weather of `d` | **no** (trap 2) | yes, the day is over |
| Sales and stock of `d` | no | **no** |

Sales and stock of `d` are left out for another reason than time. The formula of R2 already uses them,
as `S` and `P`. If `mu` had seen them too, the same evidence would count twice.

The features are those of `build_features` with horizon 1, so `as_of` is `d` - 1, plus the day's own
discount-0 flag and weather. They are built from the cut history, with recovered demand as the demand
column. Nothing here may be used by a forecast.

## The model

- LightGBM, 200 rounds, 63 leaves, with fixed settings. Nothing was searched.
- **Poisson loss.** It is smallest at the mean. An absolute error would give a median, which is too
  low for skewed demand. It also never predicts below 0, and fits a spread that grows with the mean.
- It learns from 15,000 of the 50,000 series, always the same ones, and predicts for all of them.
- If a model is ever saved, it must be in LightGBM's text format. Nothing is saved now.

## Causal in blocks

A new model is trained every 7 days, on target days before the block, and predicts that block. The
blocks start on fixed days, so a later cutoff adds blocks and moves none.

- **Days 22 and later** use the model. Its first training days are 8 to 21, because the lags need seven
  days before them.
- **Days 2 to 21** use the average recovered demand of the series' earlier days. Days where too little
  was seen to scale are left out. Without any usable day it is the median of the category.
- **Day 1**, and any day with neither, has no expected demand. R2 then gives the answer of R1.

## Two passes

1. The model learns from R1's demand. Each day weighs as much as the share of it that was seen,
   because `S / P` is noisy when `P` is small, and a day that was out all day says nothing.
2. The model learns from the demand that R2 found with the first pass. Now every day counts once:
   these values already lean on `mu` where little was seen.

It stops there.

## What the sample costs

Measured once, after the choices were frozen, with realistic hiding on days 43 to 62 and the frozen
settings. Nothing was chosen by it.

| Series that the model learns from | WAPE | WPE | Coverage |
| --- | ---: | ---: | ---: |
| 15,000 | 15.3% | -3.1% | 78.0% |
| 50,000, all of them | 15.3% | -3.2% | 78.0% |
