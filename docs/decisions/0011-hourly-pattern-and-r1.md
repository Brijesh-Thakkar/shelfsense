# 0011: The hourly pattern and R1

Date: 2026-12-23. Status: accepted. Every number below was set before looking at any result, and is
in `config/recovery.yaml`.

## Which days teach the pattern

Days up to `cutoff` with no flag in hours 6 to 21 and with at least one sale. A day that ran out
hides its evening, so it would bend the pattern towards the morning.

Each day is first turned into shares, and then every day counts once. If sales were added up instead,
the 8 products that sell about 20 a day would set the pattern of their whole category.

## Groups

First-level category, working or non-working day, and store cluster. The store clusters are three
groups with the same number of stores, by total recorded sales up to `cutoff`.

## The shrinkage rule

    share of a group = (n × average of its own days + m × share of its parent) / (n + m)

`n` is the number of days in the group and `m` is `pattern_lean_days`, 100. So a group with 100 days
counts half for itself. The levels are: all days, then category, then category and kind of day, then
that and store cluster. A group with no days copies its parent. The result is an average of shares
at every step, so it is never negative and always adds up to 1.

## R1

Recovered demand is `S / P`, and never below actual sales. When `P` is below
`smallest_share_to_scale`, 0.1, one sale would count for more than ten, so R1 does not divide. It
takes the first of these that exists:

1. The average of the series' earlier days that R1 could divide or saw in full. Days that were
   themselves filled in are left out, because they hold nothing new.
2. The median of those days over the whole category, when there are at least 30. A median, because a
   few products sell far more than the rest.
3. Actual sales. This happens at the very start of the data, where no earlier day exists. The day
   stays too low, and the summary counts it.

The `basis` column says which one was used for each day.

## Night hours: measured, not chosen

Flagged night hours still sell 32% to 63% of what unflagged ones do, so their flags may be less
reliable. `make recover-nights CUTOFF=62`, with an exposure of 0.75, compares R1 as it is (A) with R1
when hours 0 to 5 always count as observed (B):

| Days 1 to 62 | A | B |
| --- | ---: | ---: |
| Average recovered demand | 1.3115 | 1.2999 |
| Days seen in full | 38.6% | 52.8% |

30.5% of days differ by more than 0.01, by 0.031 on average over all days. This says how much the
question matters, and not which answer is right. The flags stay trusted.

## Limits

- Fully in-stock days are not typical days: busy days run out more (PRD section 3, trap 3). If busy
  days also have another shape, the pattern misses it.
- An in-stock day may still have flags at night: 29% of the days that teach the pattern do, up to day
  62. Sales in those hours are partly hidden, so the night shares are probably a little too low.
