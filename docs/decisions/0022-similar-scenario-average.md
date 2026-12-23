# 0022: B1 is a changed port of Similar Scenario Average

Date: 2026-12-24. Status: accepted, before any forecast was scored. Code: `forecast/similar_days.py`.

## Credit

Similar Scenario Average is from [frn-50k-baseline](https://github.com/Dingdong-Inc/frn-50k-baseline)
by Dingdong-Inc, commit `8af694a09a5a427d1d50648d348c022565a781f2`, licensed under Apache-2.0. Our
version is changed, as listed here. The official file is not in this repo and was never run.

## What it does

A forecast is a weighted average of all earlier days of the series. A day weighs more when it is
recent, of the same kind as the target day (weekday or free day), and had the same price. Its sales are
first scaled by how much the target kind usually sells against the kind of that day, as a median over
all series.

## What is different from the official code

| Official code | Here | Why |
| --- | --- | --- |
| Loads the `eval` split and forecasts days 91 to 97 | Forecasts days inside days 1 to 90 only | The test week is scored once per release |
| Uses the real rain of the target day, twice | No rain at all | Nobody knows it when ordering (PRD section 3, trap 2). The version with rain belongs to the FC-8 table only |
| 90 days of history and 97 in total are fixed in the code | Any cutoff `c` | We forecast from several cutoffs |
| Distance in time `18 - time_idx / 5`, which is `(90 - time_idx) / 5` | `(c - time_idx) / 5` | The same formula for any cutoff |
| Assumes that every kind of day is in the history | A kind without history gets a ratio of 1 | At an early cutoff the forecast would be empty |
| Raw discount, where a 0 is a recording mistake | Cleaned: a 0 becomes the last valid discount before it, or the full price. Above 1 becomes 1 | Decision 0008. The plan never shows a 0 |
| Weights as `exp(w) / sum(exp(w))` | The highest `w` is taken off first | Same weights, with smaller numbers |
| Can use recovered demand | Raw sales only | It is a baseline without recovery, like B2 |
| Gives one number | Also seven quantiles, see below | The pinball loss needs them |
| Scores days in stock from 6 to 21, as a WAPE per day | Scored like all other models | Decisions 0012 and 0024 |

All constants are the official ones, and so is the treatment of 2 to 4 May 2024 as working days. They
are in `config/forecast.yaml`. A test compares the port with the official formula, without rain,
written as plain loops.

## Quantiles for B0 and B1

Both give one number. We make the same forecasts on each of the 28 days before the cutoff, from day 14
on, and take the quantiles of truth minus forecast by demand tier and days ahead. The seven quantiles of
the forecast are its number plus those errors, sorted and not below 0.

- An error counts only when its day is not after the cutoff, and has no flag in all 24 hours. On other
  days the error is unknown.
- A tier and horizon with fewer than 100 errors uses those of all tiers.
- The number itself stays as it is, and is what WAPE and WPE use. So the quantiles correct a constant
  bias of the baseline, and WPE still shows it.
