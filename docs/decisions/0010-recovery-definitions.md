# 0010: What demand recovery measures, and what it may use

Date: 2026-12-23. Status: accepted. It covers every recovery method, R0 to R3.

## Definitions

- `cutoff` is the last day a recovery run may use. Everything is fitted on days up to and including
  it.
- `S` is the sales in the observed hours of a day.
- `P` is the share of a usual day's demand that those hours hold, from 0 to 1.
- An hour is **unobserved** when its flag is 1, in all 24 hours. Its few sales are not part of `S`.
- An hour is **before a stockout** when it is unflagged and the next hour of the same day is flagged.
  Stock ran out during it. Its sales are part of `S`, but it counts in `P` with the exposure setting
  only (REC-3).
- Recovered demand is never below the actual sales of the day, including the sales in flagged hours.

## What a recovered day may use

For a day `d` up to `cutoff`, expected demand may use only days **before** `d`, plus what is known
about `d` itself: price, activity, non-working day and weather. The sales of `d` enter only through
`S`.

The hourly pattern is not expected demand. It is fitted once, on all days up to `cutoff`, so it can
use days between `d` and `cutoff`. That is safe for a forecast made on `cutoff`, which knows them.

## Smaller choices

- Each day stands alone. Hour 23 is never "before a stockout", even when hour 0 of the next day is
  flagged. Otherwise a day would change when the next one arrives, which breaks REC-2.
- The exposure of the hour before a stockout is a setting: 0.5, 0.75 or 1. It is **not chosen yet**.
  The value in `config/recovery.yaml` is only a start, and the tuning days will decide.
- The flags of the night hours (0 to 5, 22 and 23) are trusted like the others.
- The history is cut in one place, before any method sees it. The lower limit of actual sales is
  also applied in one place, after every method, so no method can forget it.
