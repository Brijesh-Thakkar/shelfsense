RUN := uv run --locked --all-packages
NODE_DEPS := node_modules/.package-lock.json
WORKER_TYPES := edge/worker-configuration.d.ts

# Keep Wrangler inside this folder, and stop it sending usage data.
export WRANGLER_SEND_METRICS := false
export WRANGLER_LOG_PATH := $(CURDIR)/.cache/wrangler/logs
export WRANGLER_REGISTRY_PATH := $(CURDIR)/.cache/wrangler/registry
export CLOUDFLARE_CF_FETCH_ENABLED := false

.PHONY: check check-python check-node fix test

# Every local check. Stops at the first failure. `make -j4 check` runs independent parts together.
check: check-python check-node

check-python:
	uv lock --check
	$(RUN) ruff check
	$(RUN) ruff format --check
	$(RUN) mypy
	$(RUN) pytest

.PHONY: lint-node root-types root-test web-types web-test web-build \
	edge-types edge-test edge-build
check-node: lint-node root-types root-test web-types web-test web-build \
	edge-types edge-test edge-build

# Reinstall only when the lock file or a manifest is newer than the last install.
$(NODE_DEPS): package-lock.json package.json web/package.json edge/package.json .npmrc .nvmrc
	npm ci
	@touch $@

$(WORKER_TYPES): edge/wrangler.jsonc $(NODE_DEPS)
	npm run -w edge generate

lint-node: $(NODE_DEPS) $(WORKER_TYPES)
	npm run lint

root-types: $(NODE_DEPS)
	npm run types

root-test: $(NODE_DEPS)
	npm test

web-types: $(NODE_DEPS)
	npm run -w web types

web-test: $(NODE_DEPS)
	npm run -w web test

web-build: $(NODE_DEPS)
	npm run -w web build

edge-types: $(NODE_DEPS) $(WORKER_TYPES)
	npm run -w edge types

# The Worker serves web/dist, so test and build it against a fresh web build.
edge-test: $(NODE_DEPS) web-build
	npm run -w edge test

edge-build: $(NODE_DEPS) web-build
	npm run -w edge build

# Repair what Ruff can repair safely.
fix:
	$(RUN) ruff check --fix
	$(RUN) ruff format

test: root-test web-test edge-test
	$(RUN) pytest
