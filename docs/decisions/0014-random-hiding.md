# 0014: Random hiding, and why the published numbers are not comparable

Date: 2026-12-23. Status: accepted, before any score was computed.

## What the official code does

Read from [frn-50k-baseline](https://github.com/Dingdong-Inc/frn-50k-baseline) at commit `8af694a`,
in `latent_demand_recovery/exp/`. The [paper](https://arxiv.org/abs/2505.16319) calls the test "MNAR",
missing not at random, but the masks in the code never look at sales:

- Only days with no flag in hours 6 to 21 are masked, and only in those hours.
- With a chance of 0.3, a day loses either every hour from a random one until closing, or every hour
  from opening to a random one. 6 to 16 hours are lost.
- With a chance of 0.03 per day, from the ninth day of a window on, a block of whole days is lost: 2
  to 6 days in a row. All of them must be in stock.
- The masks are made in windows of 30 days, over all 90 days.
- WAPE and WPE are computed on the daily totals of the masked days, as here.

`judge/random_hours.py` makes the same masks.

## What differs

| | Official | Here | Matters? |
| --- | --- | --- | --- |
| Days scored | all 90 | tuning days 43 to 62 | **yes**: demand rises by about 50% over the 90 days |
| Days a method may use | the 30-day window, later days included | only days up to a weekly cutoff | **yes**: their models see both sides of a gap |
| Missing rate | the paper does not state it; 0.3 is the example in the README | 0.3 | **yes, if they used another** |
| Days with a night flag | scored | not in the headline, but in the second table | a little |
| The hour before a hidden hour | seen in full | counts for 0.75, as for a real stockout (REC-3) | a little, for R1 |
| Random numbers | one run, seed 1024 | one run, our own seed | a little |

**So the published 27.62% WAPE and 1.43% WPE are not comparable with the scores here.** They may be
quoted next to them only with that sentence.

## Why it is only a second table

A real stockout hides the evening of a busy day. Random masks hide busy and quiet days alike, and
often the morning only. A method that is badly biased in real life can look unbiased here.
