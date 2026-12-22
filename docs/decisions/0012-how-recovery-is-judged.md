# 0012: How demand recovery is judged

Date: 2026-12-23. Status: accepted, before any score was computed.

## Which days have a known truth

The truth is the day's total sales, so nothing may be hidden in it already.

- **Every headline table, and gate G2, uses days with no flag in all 24 hours.** On a day with a
  night flag, some night sales may be missing. A method that adds them correctly would be marked
  wrong.
- The same scores with "no flag in hours 6 to 21" are a second table. It only shows how much this
  choice matters, and nothing is chosen by it.

Both tables come from the same run: days in stock from 6 to 21 are hidden, and the headline scores
the part of them with no night flag. So the tables differ by the days scored, and by nothing else.

## What is hidden, and what a method receives

- There are three protocols, each with its own copy of the data: pretend run-outs (the realistic
  test), hours hidden at random, and whole days hidden.
- Hidden sales are removed from the rows. The flags, `sale_amount` and `stock_hour6_22_cnt` change
  with them, so a hidden row is an ordinary raw row that passes the rules in `dataset/rules.py`.
- A method is run by the normal `recover()`, which reads those rows. The truth stays in the judge.
- Many days of one series are hidden in the same copy, so a method's own past has gaps too.

## Causality

Recovery runs at weekly cutoffs, as decision 0010 defines it: days 49, 56 and 62 for tuning, and
days 69, 76, 83 and 90 for judging. A day is scored from the run whose week it falls in. One run per
day would cost seven times as much, and would only change the hourly pattern a little.

## Which days are scored

- Only days with at least one hour that the judge flagged. A day whose pretend stock never ran out
  hides nothing. It is left out and counted.
- A pretend run-out in hour 23 leaves no flag. The day looks fully in stock, so every method must
  return its sales (REC-1). Such days are left out and counted too.

## Limit

Days in stock all day lean towards low demand, because busy days run out more (PRD section 3, trap
3). So every score here describes quieter days than the ones recovery is needed for. The report
shows how large this lean is.
