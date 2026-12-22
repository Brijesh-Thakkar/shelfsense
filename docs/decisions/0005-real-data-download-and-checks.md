# 0005: Real data download and checks

Date: 2026-12-23. Status: accepted.

## Choice

- `make data` fetches the two files with the Python standard library, at the commit in
  `data/manifest.json`. A file is kept only if its size and SHA-256 match.
- `open_split` is the only way to read them. It checks the SHA-256 again each time.
- The validation rules are Polars expressions, with their limits in `config/data.yaml`.

## Why not the `datasets` library

- We need two Parquet files at fixed addresses. A library would add its own dependencies, cache and
  settings to trust and update.
- A commit hash fixes what we ask for. The SHA-256 proves what we received, whoever served it.
- Our code only reads bytes and compares them, so nothing from the dataset repo can run (DATA-1).
- We control every redirect: only HTTPS, and only Hugging Face hosts.

## Why not Pandera

DATA-2 allows an equivalent.

- `schema.py` already holds the columns and types. A Pandera model would define them twice.
- Most rules compare columns, look inside hourly lists or span many rows, so they would be custom
  Polars code anyway.
- All row rules are counted in one streaming pass, which keeps memory low.

The cost: we maintain the rules ourselves, so each kind of rule has a test with a broken example.

## The type of `hours_stock_status`

The dataset page says int32. Both files at the pinned revision hold int64, and `make validate-data`
stopped on it. The files with the checked SHA-256 are the source of truth, so `schema.py` now says
int64. No other type differed.

## Limits

- The hash proves that the files did not change, not that the numbers in them are true.
- A new dataset revision needs a new manifest, checked by hand.
- A rule cannot run on a column with the wrong type. The report names each skipped rule, and a run
  with a skipped rule fails.
