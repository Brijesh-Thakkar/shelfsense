# 0004: Synthetic data

Date: 2026-12-22. Status: accepted.

## Choice

A seeded generator in `shelfsense_pipeline.synthetic` makes fake sales files with the real columns,
types and quirks. True demand goes to a separate file. Settings are in `config/synthetic.yaml`.

## Use it for

- Unit tests and CI, without the real download.
- Known-answer tests: recovery and forecasts must land close to the true demand (TEST-3).
- The local demo with `docker compose up` (ARC-6).

## Do not use it for

- **Results.** No number from it may appear as a finding. Its stockout rates were tuned by hand to
  look like the real ones, so they prove nothing.
- **World B** (PRD section 7). That is built separately in M4 and fitted to real data.
- Choosing models, features, thresholds or gates.

## Simplifications

- Each day starts with fresh stock. Nothing carries over, and stockouts do not cluster across days.
- Weather and `activity_flag` do not change demand.
- Demand in hour 23 is always 0, so every stockout leaves a flag.
- A delivery waits one hour after an item runs out, for the same reason.
