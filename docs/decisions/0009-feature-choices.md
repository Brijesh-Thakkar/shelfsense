# 0009: How the features are built

Date: 2026-12-23. Status: accepted. The full list is in `config/features.yaml`.

## When history is too short

- A lag is missing (NaN) when that day is before the first day of the data.
- A window is missing until all of its days exist. A 28-day mean of 9 days would be a different
  quantity under the same name.
- A trend is missing when either window is missing, or when nothing was sold in the long one.
- The recent discount level skips days with a discount of 0. It is missing when no valid day is left.
- The plan, the calendar and the stock of `as_of` itself never depend on the length of history.

LightGBM accepts missing values, so nothing is filled with a made-up number. Training rows start at
the first `as_of` with `min_history_days` of history, 7 by default. From there the same weekday of
the week before exists for every horizon.

## Group levels use medians, not averages

FC-3 asks for category, store and city level averages. We take each series' recent average, and then
the **median** over the series of the group. 8 products with discount 0 sell about 20 a day, against
about 1 for most series, so a plain mean would mostly say whether a group holds one of them.

- The group levels use history only, so they can differ on every `as_of`. A single average over the
  whole training set would leak, even though it is "training data only".
- The group of a series is read on `as_of`, like any other column.
- All series in the table count, also those without a request. So a live forecast needs the history
  of all series, not only of the served stores.
- A store with one product has a store level equal to that product's own level.

## Stockout features use hours 6 to 21

They come from `stock_hour6_22_cnt`, which `make validate-data` proves equal to the flags of those 16
hours. Night hours hold few sales but many flags. A full-day stockout has all 16 hours flagged.

## Other choices

- The demand column is a parameter. Raw sales are the default, and M2 passes recovered demand.
- The recent discount level covers 7 days, so the change says whether the price moves now.
- Weather is the latest known day and a 7-day average. Nothing about the target day is used.
- Features are 32-bit floats. Averages are summed with 64 bits first.
