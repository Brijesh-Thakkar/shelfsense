# 0025: A second check beside gate G3

Date: 2026-12-24. Status: accepted by the owner. Rules: `config/gates.yaml`.

## When this was added, said plainly

- **The demand check was added after G3's rule looked failed on the tuning days.** M1 was 11.4% too high
  on in-stock days, against a limit of +5%, and worse than B2 on pinball loss
  (`docs/forecast-results.md`).
- It was added **before any forecast was scored on days 63 to 90**, and before any weighted score was
  computed on real data.
- **Passing it does not mean that G3 passed.** G3 stays word for word as it was. If it fails, it is
  published as failed.
- PRD section 14 allows two serious attempts. The first was M1 without calibration on the tuning days.
  The second is the calibrated M1 of this step. There is no third one.

## Why a second check

Customers want more on busy days, and busy days run out more. So the days that stay in stock are the
quiet ones. A forecast that is right about demand looks too high on them. A forecast that learned from
raw sales looks better than it is.

That is a claim about how the score works, so it is tested where true demand is known, with
`make explain-scoring`. If the weights below do not repair the score there, the demand check is not used.

## The weights

Inverse probability of censoring weighting: an in-stock day counts 1 / P(stock would have lasted for a
demand this high). A busy day that stayed in stock then also speaks for the busy days that did not.

1. **Scale.** Sales are divided by the average of the medians of B2 and M1 for that day, at least 0.05.
   Both are taken before calibration. Using both favours neither.
2. **Stock level.** A Kaplan-Meier estimate per demand tier, in units of the scale. A day with a flag shows
   its stock level, which is its sales. A day without one only shows that stock was higher.
3. **Cap.** No weight is above 20. Days with a flag count 0.
4. **Check of the weights.** Their average over all days, with 0 for flagged days, should be close to 1.
   It is reported next to every use.

## The assumption

**Apart from the scale, stock does not follow the surprises in demand.** If a shop orders more because it
knows of a busy day that the models do not, the weights are off. Two things make it an approximation
even without that:

- A second delivery during the day. Sales then are not the stock level of the morning.
- Night flags. A day with a flag only at night counts as run out, though little demand was lost.

The interval comes from resampling stores with the weights held fixed. So it leaves out how uncertain
the weights themselves are.
