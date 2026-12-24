# 0026: How the weights are proven on synthetic data

Date: 2026-12-24. Status: accepted, **before `make explain-scoring` ran for the first time**. Settings:
`config/explain.yaml`. Result: `docs/why-in-stock-scores-mislead.md`.

## What is compared

- Three fake datasets of the size `small`, with the seeds 20240328, 11 and 12. On each, all seven
  cutoffs, so days 42 to 90. The data is fake, so none of these are judging days.
- B0, B1, B2 and M1 as they are used on real data, without calibration, with the `medium` settings.
- **A perfect forecast**: the quantiles of 500 random days from the generator's own expected demand. It
  knows how demand is made, and not what the luck of the day will be.
- Each is scored on true demand for all days, on in-stock days, and on weighted in-stock days. The
  weights are those of decision 0025, by the same code as the demand check.

## When the weights are good enough

On every seed: the weighted pinball loss puts B1, B2 and M1 in the same order as true demand does, and the
weighted WPE of the perfect forecast is within 5% of 0. If not, the work stops there.

"With the mean" is the plain average of the seven quantiles, as for M1 and B2 in the demand check. It is
not exactly the mean of demand, so even against true demand the perfect forecast need not be at 0.

## The harder world

Stock is also multiplied by the square root of the random busyness of the day. So the shop half knows
which days will be busy. This breaks the assumption on purpose, and shows how far the weights can be off.
It is published as a limit, and is no reason to stop.

## Limit

Decision 0004 says that synthetic numbers are no findings. That still holds: these numbers judge a way
of scoring, and no model.
