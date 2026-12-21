# 0001: Python version and workspace

Date: 2026-12-22. Status: accepted.

## Choice

- Python 3.15, pinned in `.python-version` and `requires-python`.
- One uv workspace with one `uv.lock` and two packages: `shelfsense_pipeline` and `shelfsense_api`.

## Why

- 3.15 is the newest stable Python. On 2026-12-22, polars, lightgbm, scipy, pandera, fastapi and
  psycopg (with psycopg-binary) installed on Linux x86-64 from wheels alone, and imported.
- The API host has 512 MB of memory, so the API must never install LightGBM or other training
  libraries. Separate packages let a deploy install only the API's dependencies.
- One lock file keeps shared libraries on the same version in both packages.

## Rejected

- **Python 3.14:** also has the wheels, but would need an upgrade sooner.
- **Python 3.16:** still an alpha release.
- **One package with optional extras:** one wrong install flag would put training libraries in the
  API.
- **Two separate projects:** two lock files could drift apart.
