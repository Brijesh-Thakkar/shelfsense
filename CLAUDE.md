# ShelfSense

ShelfSense recovers the demand hidden by stockouts in quick-commerce stores, forecasts it as a
range, turns the range into daily order quantities for each store, and tests in simulation whether
those orders are better. It must run end to end on free hosting. `docs/PRD.md` is the source of
truth: if this file and the PRD disagree, stop and ask.

docs/release-1.md says what release 1 leaves out. Where it differs from the PRD, it wins.

## Repo layout

Folders appear when their milestone starts. Do not create empty placeholders or stub modules.

```text
pipeline/  data, recovery, forecasting, policy, simulator, experiment, jobs
api/       FastAPI app, migrations
web/       React app
edge/      Cloudflare Worker
config/    economics, features, gates, served stores
tests/     cross-part and security tests
scripts/   installers for pinned tools, security scanners
docs/      PRD, data profile, model card, threat model, runbooks, decisions
.github/   workflows, Dependabot
```

## Hard limits

- Work only inside this folder. Never create, edit, move or delete anything outside it, including
  shell files, global git config and `~/.claude`.
- Install nothing globally: no `sudo`, `brew`, `npm -g` or `uv tool install`.
- If something seems to need a change outside this folder, stop and tell the owner. Do not work
  around it.
- Do not edit `docs/PRD.md`, `.git/config` or `.claude/settings.local.json`.
- Do not push, create a GitHub repo or open a pull request. The owner does that by hand.

## Commits

- One branch and pull request per step. Branch names are `mNN/step-name`.
- Commit after every smallest working change, straight away. One idea per commit. If the message
  needs "and", split it.
- A test goes in the same commit as the code it tests.
- Before each commit run the checks that exist so far. Never commit something broken.
- Stage files by name. Never use `git add .` or `git add -A`. Never amend, squash, rebase or force.
- Message format: `type(scope): what changed`. Types: feat, fix, test, docs, build, ci, chore,
  refactor.

## Code rules

- Python uses Ruff and strict type checking. TypeScript uses strict mode and ESLint.
- All random seeds, thresholds and assumptions live in `config/`, never in code.
- Each important choice gets a short decision record in `docs/decisions/`.
- Look up current official docs before writing config for Cloudflare, Render, Neon or GitHub
  Actions.
- Install the latest stable release of a library, then lock it. Never state a version from memory.
- `pipeline/` and `api/` stay separate: the API must never install LightGBM or other training
  libraries.

## Rules that protect the results

- Never invent a number. Write "not measured yet" until code has produced it.
- Never loosen a gate after seeing a result.
- Days 91 to 97 are the test week. Score it once per release and log it in `docs/test-set-log.md`.
- No function may use data later than its `as_of` date.
- `hours_stock_status` 1 means OUT of stock.
- Never commit raw data.
- Never use pickle or joblib.
- Never put a secret in a file, a prompt or a log.

## Commands

- `make check`: every local check (lock files, lint, format, types, tests, builds) for Python, web
  and edge. Run before each commit. `make -j4 check` is faster.
- `make fix`: apply Ruff's safe fixes and formatting.
- `make security`: every security scanner that can run locally. It says which ones it skipped.
- `scripts/install-gitleaks.sh`: run once per clone. The pre-commit hook needs it.
- `make test`: all tests, with branch coverage for Python.
- `make data`: download the real dataset into `data/raw` and check it. Does nothing when it is there.
- `make validate-data`: check the contents of the real files. It fails if any rule is broken or skipped.
- `make profile`: measure the real training data and write `docs/data-profile.md`. Never edit that file
  by hand. It is not written when a published fact fails.
- `make list-features`: every feature with its description, and the total.
- `make measure-features`: build every training row from the real data, and show the time and peak
  memory. It saves nothing.
- `make recover METHOD=r1 CUTOFF=62`: recover demand on days 1 to 62 with one method, and print a
  summary. It saves nothing unless you add `OUT=some/file.parquet`.
- `make recover-pattern CUTOFF=62`: the hourly pattern of the three largest categories.
- `make recover-nights CUTOFF=62`: how much R1 changes when hours 0 to 5 always count as observed. It
  is a report. Never choose by it.
- `make fit-judge`: compare the pretend run-outs of the recovery judge with the real ones. It changes
  no setting.
- `make choose-recovery`: try every choice of R1 and R2 on days 43 to 62 and write
  `docs/recovery-choices.md`. About 17 minutes and 5.7 GB. Commit first. The picks are frozen.
- `make judge-recovery DAYS=tuning`: score every recovery method on days 43 to 62 and write
  `docs/recovery-results.md`. Commit first. Never edit that file by hand. `DAYS=judging` needs
  `CONFIRM=yes REASON="why"` and is logged in `docs/judging-log.md`: only run it when the owner asks.
- `make choose-r3`: try every choice of R3 on days 43 to 62 and write `docs/recovery-choices-r3.md`.
  About 19 minutes and 4.9 GB. Commit first. The picks are frozen.
- `make gate-g1`: run gate G1 on the real data and write `docs/gates/G1.md`. It fails if any check
  fails or if work is not committed, so commit first. Never edit that file by hand.
- `make rehearse-g2`: run every step of gate G2 on the tuning days. It writes to `.cache/rehearsal`
  only. Commit first.
- `make gate-g2`: judge the method named in `config/recovery.yaml` on days 63 to 90, once. It writes
  `docs/gates/G2.md` and adds a line to `docs/judging-log.md`. Only run it when the owner asks. A
  second run needs `REASON="why"`.
- `make forecast-tuning`: forecast days 42 to 62 with B0, B1, B2 and M1 and write
  `docs/forecast-results.md`. Commit first. Never edit that file by hand. A run that stopped goes on
  where it was. Judging days need `--confirm yes --reason "why"`: only run them when the owner asks.
- `make explain-scoring`: show on synthetic data that in-stock scores mislead and weights repair them.
  It writes `docs/why-in-stock-scores-mislead.md`, and fails when the weights are not good enough.
- `make synthetic`: build the fake dataset in `.cache/synthetic`. Never report its numbers.

## Sandbox notes

- `uv` may be missing from the sandbox PATH. A private copy is in `.cache/uv-bootstrap/bin/uv`,
  which git ignores. Call it with
  `PATH="$PWD/.cache/uv-bootstrap/bin:$PATH" make check`.
- Node must match `.nvmrc`. A private copy is in `.cache/node/bin`, which git ignores. Add it to
  PATH the same way, and set `npm_config_cache="$PWD/.cache/npm"`.
- `make security` needs about 2.5 GB of free disk, mostly for Trivy's database in `.cache/trivy`.
- The sandbox creates placeholder files (`.bashrc`, `.vscode` and so on) that show as untracked.
  Never stage or delete them.
- `make check` must pass before EVERY commit, including Makefile commits. Chain them with `&&` so a
  failure stops the commit.
