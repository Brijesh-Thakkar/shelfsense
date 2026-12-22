# 0007: What `as_of` and `horizon` mean

Date: 2026-12-23. Status: accepted.

## Definitions

- `as_of` is the last day whose data is known. The forecast is made after closing on that day.
- `horizon` is 1 to 7. The target day is `as_of` + `horizon`.
- The history is every column, for days up to and including `as_of`.
- The plan is the discount, the activity flag and the non-working day, for `as_of` + 1 to
  `as_of` + 7. It rests on the PRD's assumption that promotions are planned in advance. One value is
  not trusted: see 0008.
- Weather is never part of the plan. Actual weather for a future day is not known when we order.

## How the code holds to it

A feature function never receives the table. It receives a `View` made for one `as_of`. The view
owns copies of the days it may show and keeps no reference to the rest, so later days are not hidden
from the function: they are not there. This is how each function "takes an `as_of` date" (DATA-6).

Many dates are built by making one view per date in a loop. There is no second, faster formula that
could disagree with the safe one.

## A small simplification

Orders go in at 22:00, but the files hold whole days, so hours 22 and 23 of `as_of` count as known.
In real use those two hours would still be in the future. They hold few sales: hours 0 to 5, 22 and
23 together hold 4.8% (`docs/data-profile.md`).

## Limits

- A function that ignores the view and reads the files itself could still cheat. The leakage tests
  exist to catch that.
- The files do not say when a value was recorded. We assume that everything about a day was known at
  the end of it.
