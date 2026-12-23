# 0016: How strongly to trust expected demand (k)

Date: 2026-12-23. Status: accepted, before R2 was scored. Code: `recovery/trust.py`.

## What k means

R2 says that each day has its own demand rate, `λ`, spread around the expected demand `mu`:

    average of λ = mu            spread of λ (variance) = φ × mu / k
    sales in a share p of the day, given λ:   average = p × λ,   variance = φ × p × λ

`φ` is the size of the noise. It is 1 for whole items sold one by one, and other values make this a
quasi-Poisson model. A large `k` means that days stay close to `mu`. Then a few hours of sales should
not change our mind much. `k` counts in days: with `k` = 1, `mu` is worth as much as one full day of
sales.

## The estimator, in plain words

Split a fully in-stock day in two, for example at noon. Compare each part with what was expected of
it.

- If the whole day is busy, **both** parts are above what was expected.
- If it is only noise, the parts have nothing to do with each other.

So the product of the two surprises, averaged over many days, measures the real difference between
days. What is left of the spread is noise. `k` is the noise divided by the real difference.

## The formula

For a day split at an hour, with `p` the usual share before it, `A` and `B` the sales before and
after, `a = A - p × mu` and `b = B - (1 - p) × mu`. The model above gives these averages:

    a × b / mu                              ->  p (1 - p) × φ / k
    ((1 - p) × a² - p × a × b) / mu         ->  p (1 - p) × φ

    k = sum of the second line / sum of the first line

Both lines are summed over the split hours 9, 12, 15 and 18 and over all teaching days. Dividing by
`mu` makes busy products count about as much as quiet ones. Nothing about `φ` has to be known.

This is empirical Bayes: the days themselves tell how far they spread around `mu`, and errors of the
`mu` model count as spread too. So a worse model gets a smaller `k`.

## Details

- **Teaching days** have no flag in all 24 hours, are up to `cutoff`, and got `mu` from the model.
- **Tiers** use the frozen cuts of `config/tiers.yaml`. The level of a series comes from days up to
  `cutoff` only. The cuts themselves were set on days 1 to 62.
- A tier with under 1,000 days uses the `k` of all days. Below 1,000 days in total, `k` is 4, the value
  of the prototype in the PRD. `k` is kept between 0.05 and 100.
- **The first pass always uses one k for all.** So the choice between one `k` and one per tier changes
  the last step only, and `mu` is the same for both.

## Limit

In-stock days are quieter than others (PRD section 3, trap 3), and very busy days are missing from
them. So the real spread between days is probably larger, and the best `k` a little smaller.
