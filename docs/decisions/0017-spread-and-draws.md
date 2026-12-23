# 0017: The spread of demand, the draws and the 80% interval

Date: 2026-12-23. Status: accepted, before R2 was scored. Code: `recovery/spread.py` and
`recovery/draws.py`.

## Matching the variance to the data

Sales are scaled and not whole numbers, so the variance cannot simply be equal to the mean. It is
fitted, on the same in-stock days that teach `k`:

    variance of a day's sales around mu = scale × mu ^ power

The days are put in 20 groups of equal size by `mu`. The two numbers are a straight line through the
logarithms of the average `mu` and the average squared error of each group. `docs/recovery-choices.md`
shows real against modelled variance.

This variance has two parts, in the terms of decision 0016. One is chance within the day, `φ × mu`.
The other is days being different, `φ × mu / k`. So

    φ = scale × mu ^ (power - 1) × k / (k + 1)

`φ` may differ from day to day. The formula of R2 does not contain it, so the mean does not change.

## The distribution of a day

1. The rate `λ` of the day is unknown. After seeing `S`, it follows a gamma distribution with mean
   `(k × mu + S) / (k + P)` and variance `φ × mean / (k + P)`.
2. Given `λ`, the missing sales are chance: a Poisson number of steps of size `φ`, with mean
   `λ × (1 - P)`.

Together the number of steps is negative binomial, which has a known formula. So the interval is exact
and needs no simulation. The steps also give the chance that nothing at all was missed, which is real:
the item can run out after its last customer.

- **The 80% interval** goes from the 10% to the 90% point.
- **A draw** is the point at a random level between 0% and 100%. There is one per seed, and the three
  seeds are in `config/recovery.yaml`. Each date has its own random numbers, so later days change none.
- Both start at the sales that were seen, and never go below the actual sales of the day. A day seen
  in full returns its sales in every draw.

## Limits

- `mu`, `k` and the hourly pattern are treated as exact. Their own errors are only inside the interval
  as far as they already spread the in-stock days around `mu`.
- The days of one series are drawn independently. If `mu` is wrong for a series, it is wrong for many
  days in a row, and the draws do not show that.
