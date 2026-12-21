RUN := uv run --locked --all-packages

.PHONY: check fix test

# Every local check. Stops at the first failure.
check:
	uv lock --check
	$(RUN) ruff check
	$(RUN) ruff format --check
	$(RUN) mypy
	$(RUN) pytest

# Repair what Ruff can repair safely.
fix:
	$(RUN) ruff check --fix
	$(RUN) ruff format

test:
	$(RUN) pytest
