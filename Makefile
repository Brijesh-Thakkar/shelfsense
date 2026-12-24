RUN := uv run --locked --all-packages
NODE_DEPS := node_modules/.package-lock.json
WORKER_TYPES := edge/worker-configuration.d.ts

# Keep Wrangler inside this folder, and stop it sending usage data.
export WRANGLER_SEND_METRICS := false
export WRANGLER_LOG_PATH := $(CURDIR)/.cache/wrangler/logs
export WRANGLER_REGISTRY_PATH := $(CURDIR)/.cache/wrangler/registry
export CLOUDFLARE_CF_FETCH_ENABLED := false

.PHONY: check check-python check-node lint-python fix test

# Every local check. Stops at the first failure. `make -j4 check` runs independent parts together.
check: check-python check-node

check-python: lint-python
	uv lock --check
	$(RUN) mypy
	$(RUN) pytest
	$(RUN) coverage report --include='*/recovery/*,*/judge/*,*/forecast/*' --fail-under=90

lint-python:
	$(RUN) ruff check
	$(RUN) ruff format --check

.PHONY: lint-node lint-node-fast root-types root-test web-types web-test web-build \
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

# For the pre-commit hook: rechecks only files whose content changed. `make check` rechecks all.
lint-node-fast: $(NODE_DEPS) $(WORKER_TYPES)
	npm run lint -- --cache --cache-strategy content --cache-location .cache/eslint/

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

# Secret scan of the whole history. A shallow clone would hide old commits, so refuse one.
.PHONY: scan-secrets
scan-secrets:
	@test "$$(git rev-parse --is-shallow-repository)" = false || \
		{ echo "Shallow clone: fetch the full history first." >&2; exit 1; }
	scripts/install-gitleaks.sh
	.cache/bin/gitleaks git --redact --verbose --no-banner

# Scanners. CI runs these same targets. Each keeps its files in .cache, never in the home folder.
SCAN := uv run --locked --project scripts/scanners
export SEMGREP_SEND_METRICS := off
export SEMGREP_ENABLE_VERSION_CHECK := 0
export SEMGREP_SETTINGS_FILE := $(CURDIR)/.cache/semgrep/settings.yml
export SEMGREP_LOG_FILE := $(CURDIR)/.cache/semgrep/semgrep.log

# Prints every finding, then fails on high ones.
.PHONY: scan-code
scan-code:
	@mkdir -p .cache/semgrep
	$(SCAN) semgrep scan --quiet --sarif-output=.cache/semgrep/report.sarif \
		--config p/default --config p/python --config p/typescript --config p/react \
		--config p/github-actions .
	python3 scripts/sarif_gate.py .cache/semgrep/report.sarif

# pip-audit has no severity filter, so it fails on any known vulnerability that is not accepted in
# .trivyignore.yaml. A bad or expired entry there stops the audit. The accepted findings are in our
# own packages, so the audit of the scanners gets none.
PIP_AUDIT := $(SCAN) pip-audit --cache-dir .cache/pip-audit --progress-spinner off \
	--disable-pip --require-hashes
.PHONY: audit-python
audit-python:
	@mkdir -p .cache/pip-audit
	uv run --quiet --locked --only-group dev python scripts/accepted_findings.py \
		.trivyignore.yaml > .cache/pip-audit/accepted.txt
	uv export --quiet --locked --all-packages --all-groups --no-emit-workspace \
		--output-file .cache/pip-audit/shelfsense.txt
	uv export --quiet --locked --project scripts/scanners --no-emit-project \
		--output-file .cache/pip-audit/scanners.txt
	$(PIP_AUDIT) $$(cat .cache/pip-audit/accepted.txt) -r .cache/pip-audit/shelfsense.txt
	$(PIP_AUDIT) -r .cache/pip-audit/scanners.txt

.PHONY: audit-node
audit-node:
	npm audit --package-lock-only --audit-level=high

# Known vulnerabilities in the lock files, and unsafe settings in config files. It scans a copy of
# the files Git tracks, so it sees the same thing here as in CI. The container image scan arrives
# with the API Dockerfile in M7.
# .trivyignore.yaml holds the accepted findings. Trivy reads a YAML list only when it is named.
.PHONY: scan-files
scan-files:
	scripts/install-trivy.sh
	rm -rf .cache/trivy-input
	git checkout-index --all --prefix=.cache/trivy-input/
	.cache/bin/trivy filesystem --cache-dir .cache/trivy --quiet --disable-telemetry \
		--skip-version-check --scanners vuln,misconfig --include-dev-deps \
		--ignorefile .trivyignore.yaml \
		--severity HIGH,CRITICAL --exit-code 1 .cache/trivy-input

# Fails on any finding. With GH_TOKEN set it also checks the actions against GitHub's advisories.
.PHONY: scan-workflows
scan-workflows:
	$(SCAN) zizmor --no-progress .github

# Every scanner that can run on this machine. Skips the others with a message.
.PHONY: security
security:
	@MAKE="$(MAKE)" scripts/security.sh

# Repair what Ruff can repair safely.
fix:
	$(RUN) ruff check --fix
	$(RUN) ruff format

# The real data, about 115 MB, checked against data/manifest.json. CI never runs these.
.PHONY: data
data:
	$(RUN) python -m shelfsense_pipeline.dataset download

.PHONY: validate-data
validate-data:
	$(RUN) python -m shelfsense_pipeline.dataset validate

# Measure the real training data and write docs/data-profile.md. It never reads the test week.
.PHONY: profile
profile:
	$(RUN) python -m shelfsense_pipeline.profile profile

# The cut points of the demand tiers. It runs once, and refuses to replace config/tiers.yaml.
.PHONY: tiers
tiers:
	$(RUN) python -m shelfsense_pipeline.profile tiers

# Every feature with its description, and the total.
.PHONY: list-features
list-features:
	$(RUN) python -m shelfsense_pipeline.features list

# Time and peak memory of building every training row from the real data. It saves nothing.
.PHONY: measure-features
measure-features:
	$(RUN) python -m shelfsense_pipeline.features measure

# Recover demand up to a cutoff day, for example `make recover METHOD=r1 CUTOFF=62`. It prints a
# summary, and saves the table only with OUT=some/file.parquet.
METHOD ?= r1
CUTOFF ?= 62
.PHONY: recover
recover:
	$(RUN) python -m shelfsense_pipeline.recovery recover --method $(METHOD) --cutoff $(CUTOFF) \
		$(if $(OUT),--out $(OUT))

# The usual share of a day's demand in each hour, for the three largest categories.
.PHONY: recover-pattern
recover-pattern:
	$(RUN) python -m shelfsense_pipeline.recovery pattern --cutoff $(CUTOFF)

# How much R1 changes when hours 0 to 5 always count as observed. A report, never used to choose.
.PHONY: recover-nights
recover-nights:
	$(RUN) python -m shelfsense_pipeline.recovery nights --cutoff $(CUTOFF)

# Compare the judge's pretend run-outs with the real ones, on the tuning days, and fit them again.
# It changes no setting, and fails when they are too far apart.
.PHONY: fit-judge
fit-judge:
	$(RUN) python -m shelfsense_pipeline.judge fit

# Try every choice of R1 and R2 on the tuning days, and write docs/recovery-choices.md. Commit first.
# It changes no setting: write the picked values in config/recovery.yaml by hand.
.PHONY: choose-recovery
choose-recovery:
	$(RUN) python -m shelfsense_pipeline.judge choose

# Try every choice of R3 on the tuning days, and write docs/recovery-choices-r3.md. Commit first.
# It changes no setting either.
.PHONY: choose-r3
choose-r3:
	$(RUN) python -m shelfsense_pipeline.judge choose-r3

# Score every recovery method on days whose truth is known, and write docs/recovery-results.md.
# Commit first. DAYS=judging also needs CONFIRM=yes REASON="why", and adds a line to
# docs/judging-log.md. Choices are made on the tuning days only.
DAYS ?= tuning
.PHONY: judge-recovery
judge-recovery:
	$(RUN) python -m shelfsense_pipeline.judge recovery --days "$(DAYS)" --confirm "$(CONFIRM)" \
		--reason "$(REASON)"

# Gate G1, on the real data. It writes docs/gates/G1.md and fails if any check fails. Commit first.
.PHONY: gate-g1
gate-g1:
	$(RUN) python -m shelfsense_pipeline.gates g1

# Gate G2, on the judging days, for the method named in config/recovery.yaml. It writes
# docs/gates/G2.md and docs/recovery-results-judging.md, adds a line to docs/judging-log.md, and fails
# if any check fails. Commit first, and run it once. A second run needs REASON="why".
# Two Polars threads keep the peak memory under 5 GB.
.PHONY: gate-g2
gate-g2:
	POLARS_MAX_THREADS=2 $(RUN) python -m shelfsense_pipeline.gates g2 --reason "$(REASON)"

# The same steps on the tuning days. It writes to .cache/rehearsal only.
.PHONY: rehearse-g2
rehearse-g2:
	POLARS_MAX_THREADS=2 $(RUN) python -m shelfsense_pipeline.gates g2 --days tuning

# Make and score the forecasts of B0, B1, B2 and M1 on the tuning days, and write
# docs/forecast-results.md. Commit first. Finished parts are kept in .cache/forecast, so a run that
# stopped goes on where it was. The judging days are refused without a written reason.
.PHONY: forecast-tuning
forecast-tuning:
	POLARS_MAX_THREADS=4 $(RUN) python -m shelfsense_pipeline.forecast --days tuning

# Show on synthetic data that in-stock scores mislead, and that weights repair them. It writes
# docs/why-in-stock-scores-mislead.md, and fails when the weights are not good enough.
.PHONY: explain-scoring
explain-scoring:
	POLARS_MAX_THREADS=4 $(RUN) python -m shelfsense_pipeline.forecast.explain

# Fake data with known true demand, for tests and the local demo. Never a source of results.
.PHONY: synthetic
synthetic:
	$(RUN) python -m shelfsense_pipeline.synthetic --size small --out .cache/synthetic

test: root-test web-test edge-test
	$(RUN) pytest
