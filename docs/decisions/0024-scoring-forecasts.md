# 0024: How forecasts are scored

Date: 2026-12-24. Status: accepted, before any forecast was scored.

## Days

- **Tuning**: cutoffs 41, 48 and 55, which forecast days 42 to 62. All choices are made here.
- **Judging**: cutoffs 62, 69, 76 and 83, which forecast days 63 to 90. The code refuses them without a
  confirmation, a written reason and frozen choices. Each run adds a line to `docs/judging-log.md`.
- The rows are cut after the last forecast day before anything else happens. No code here can open
  the test week.

## Truth

As in decision 0012, the main tables use days with no flag in all 24 hours. These days are quieter than
others, so a model that is right about demand looks a little high on them.

On other days the truth is partly unknown. Coverage is then a range (FC-6). Sales above the range are a
sure miss. Everything else is unknown, because demand may be higher than the sales: a miss for the
low end and a hit for the high end. On such days alone the low end is always 0%.

## Scores

WAPE, WPE, the pinball loss averaged over the seven quantiles, and the coverage and width of the range
from the 10% to the 90% quantile. By days ahead, tier, price and cutoff. Every one is a sum divided by a
sum, so the store bootstrap of the recovery judge works for all of them, with the same settings.

Price has three groups: full price, price off, and days whose discount was recorded as 0. The last ones
are recording mistakes (0008), and mixing them in would hide how the model handles real promotions.

## Tiers as known on the cutoff

`config/tiers.yaml` was made from days 1 to 62. Using those tiers here would leak: B0 and B1 take their
errors by tier, and a series that happened to sell little on days 42 to 62 would be called low because of
the days that are scored. That alone makes a forecast look too high in the low tier and too low in the
high one.

So the cut points stay frozen, and the level of a series uses days 1 to 62 **up to the cutoff only**. From
cutoff 62 on this is exactly the frozen tier.
