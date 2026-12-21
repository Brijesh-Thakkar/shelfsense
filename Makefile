RUN := uv run --locked --all-packages
NODE_DEPS := node_modules/.package-lock.json

.PHONY: check check-python check-node fix test

# Every local check. Stops at the first failure. `make -j4 check` runs independent parts together.
check: check-python check-node

check-python:
	uv lock --check
	$(RUN) ruff check
	$(RUN) ruff format --check
	$(RUN) mypy
	$(RUN) pytest

.PHONY: web-types web-test web-build
check-node: web-types web-test web-build

# Reinstall only when the lock file or a manifest is newer than the last install.
$(NODE_DEPS): package-lock.json package.json web/package.json .npmrc .nvmrc
	npm ci
	@touch $@

web-types: $(NODE_DEPS)
	npm run -w web types

web-test: $(NODE_DEPS)
	npm run -w web test

web-build: $(NODE_DEPS)
	npm run -w web build

# Repair what Ruff can repair safely.
fix:
	$(RUN) ruff check --fix
	$(RUN) ruff format

test: web-test
	$(RUN) pytest
