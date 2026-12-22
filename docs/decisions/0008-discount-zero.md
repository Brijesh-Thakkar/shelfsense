# 0008: A discount of 0 is history, never a plan

Date: 2026-12-23. Status: accepted. This is stricter than DATA-6, on purpose.

## The problem

DATA-6 lets a forecast use the planned discount, on the assumption that promotions are planned in
advance. For a discount of 0 the evidence does not support that (see "Discount 0 rows" in
`docs/data-profile.md`). These rows hold 5.17% of all sales, so if the 0 was recorded after the
sale, a feature that saw it for a future day would leak a lot.

## The rule

- **History**, days up to `as_of`: 0 becomes missing, plus a flag. Features may use whether `as_of`
  had a 0, and how many recent days did.
- **Plan**, `as_of` + 1 to `as_of` + 7: the plan never reveals a 0. It is replaced by the last valid
  discount in the history, or by 1.0 if there is none. There is no flag, no missing value and no
  other sign that a value was replaced.
- Training rows and live forecasts go through the same `View`, so both follow this rule.

The leakage tests check it: a target day with discount 0 must give exactly the same features as one
with the last valid discount.

## Limits

- If the 0 on `as_of` was itself recorded late, the files cannot show it. The history features would
  then know a little more than we would have known that evening.
- The model is told a normal price on days that turn out to have a 0. It can still learn from the
  history flags that such a series sells differently.
- Other planned discounts are still trusted, as the PRD assumes.
