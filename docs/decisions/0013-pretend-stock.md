# 0013: The pretend stock

Date: 2026-12-23. Status: accepted, before any score was computed.

## Base level

    base = average of the product in other stores × size of this store

- The average covers the 14 days before the day, and leaves this store out.
- The size of this store is what its **other** products sold in those days, divided by what the same
  products sold on average in other stores. So a store with many products is not called large only
  because of its choice of products.
- The sales of the series itself never enter, not even through the store's total. R2 will lean on a
  series' own past, and a test built on the same numbers would favour it.
- It uses recorded sales, stockouts included. That is too low as a level of demand, and the random
  factor makes up for it.
- A product sold in one store only has no base level, and neither has a store without another
  shared product. Those days are left out and counted.

Only the judge may use this. A test checks that no recovery module mentions it.

## Random factor

Log-normal, with `center` 0.10 and `spread` 0.44, in `config/judge.yaml`. `make fit-judge` finds
them again. They were fitted on days 43 to 62 only, and are frozen.

Two numbers were fitted to two facts, so that neither is matched at the cost of the other:

1. **When stock runs out**: the first flagged hour, over days in stock at hour 6 and first flagged in
   hours 7 to 21, as in DATA-4. The mismatch is the largest gap between the two cumulative curves.
2. **How often it runs out**: the share of the days in stock at hour 6 that are such days.

The chosen pair has the smallest worst mismatch. Matching only the hours would give a slightly closer
curve, but it would hide under 10% of the days, against 37% in real life. The largest gap allowed is
5 percentage points.

## Limits

- Real run-outs were fitted on all days, and pretend ones happen only on days that were in stock.
  Those days are quieter, so the pretend stock is a little lower than real stock must have been.
- There is no restocking. In real life 8% of partly stocked days are back in stock at closing.
- The random factors of two days are independent. Real shops may order too little for days in a row.
