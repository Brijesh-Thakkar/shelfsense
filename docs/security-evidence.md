# Security evidence

One row for each SEC rule in [the PRD](PRD.md), section 11. A rule with several parts has one row for
each part. "Done" means that the control exists today, in this repo or its GitHub settings, not that
it was tried on a deployed site. "Accepted" is a known finding with a decision record and a review
date. Everything else is "not started".

| Rule | Part | Status | Test or scan | Link |
| --- | --- | --- | --- | --- |
| SEC-1 | Sign-in with GitHub, no passwords | not started | - | - |
| SEC-2 | Roles by numeric GitHub ID | not started | - | - |
| SEC-3 | Session IDs and expiry | not started | - | - |
| SEC-4 | Cookie settings | not started | - | - |
| SEC-5 | Origin check and CSRF token | not started | - | - |
| SEC-6 | Routes deny by default | not started | - | - |
| SEC-7 | Ownership check on every object | not started | - | - |
| SEC-8 | Postgres row-level security | not started | - | - |
| SEC-9 | Recent sign-in and audit for admin actions | not started | - | - |
| SEC-10 | Strict input models | not started | - | - |
| SEC-11 | Parameterised SQL | not started | - | - |
| SEC-12 | Lint rules ban unsafe HTML and `eval` | done | ESLint, proved by a test | [lint-bans.test.ts](../tests/lint-bans.test.ts) |
| SEC-12 | CSV exports are made safe | not started | - | - |
| SEC-13 | No fetching of user-supplied addresses | not started | - | - |
| SEC-14 | Two layers of rate limits | not started | - | - |
| SEC-15 | Limits on size, time and count | not started | - | - |
| SEC-16 | Fall back to snapshots at a limit | not started | - | - |
| SEC-17 | Signed requests from the Worker | not started | - | - |
| SEC-18 | Headers on every page and Worker response today | done | Worker test | [worker.test.ts](../edge/test/worker.test.ts) |
| SEC-18 | Headers on API responses | not started | - | - |
| SEC-19 | No CORS, no stored session responses, API docs off | not started | - | - |
| SEC-20 | `.env.example` holds only fake values | done | Gitleaks | [.env.example](../.env.example) |
| SEC-20 | The app refuses missing, short or example secrets | not started | - | - |
| SEC-21 | Separate database roles | not started | - | - |
| SEC-22 | Gitleaks runs before each commit | done | Hook test | [test_pre_commit_hook.py](../tests/test_pre_commit_hook.py) |
| SEC-22 | Gitleaks scans the full history in CI | done | `Secret scan` job | [ci.yml](../.github/workflows/ci.yml) |
| SEC-22 | GitHub secret scanning with push protection | done | GitHub setting, switched on by the owner | - |
| SEC-22 | Runbook for rotating secrets | not started | - | - |
| SEC-23 | Lock files with hashes for Python and Node | done | `uv lock --check` and `npm ci` in CI | [ci.yml](../.github/workflows/ci.yml) |
| SEC-23 | Package install scripts are blocked | done | Config test | [test_npm_config.py](../tests/test_npm_config.py) |
| SEC-23 | Normal updates wait 7 days | done | Dependabot `cooldown` | [dependabot.yml](../.github/dependabot.yml) |
| SEC-23 | Security updates are proposed at once | done | GitHub setting, switched on by the owner | - |
| SEC-24 | Pinned actions, read-only token, no `pull_request_target`, no expressions in scripts | done | Workflow test and zizmor | [test_workflows.py](../tests/test_workflows.py) |
| SEC-25 | Pull request jobs use no secrets | done | Workflow test | [test_workflows.py](../tests/test_workflows.py) |
| SEC-25 | Protected `production` environment | not started | - | - |
| SEC-26 | Hardened API container | not started | - | - |
| SEC-27 | CodeQL, Semgrep, pip-audit, npm audit, Trivy and zizmor on pull requests and weekly | done | Security workflow | [security.yml](../.github/workflows/security.yml) |
| SEC-27 | One accepted finding, CVE-2026-92786 in LightGBM, review by 2027-01-20 | accepted | [Dates and reasons](../tests/test_accepted_findings.py), [not reachable](../tests/test_lightgbm_guard.py) | [0018](decisions/0018-accepted-lightgbm-flaw.md) |
| SEC-27 | Trivy scan of the container image (M7) | not started | - | - |
| SEC-27 | SBOM for each release (M10) | not started | - | - |
| SEC-28 | Structured logs without personal data | not started | - | - |
| SEC-29 | Append-only audit log | not started | - | - |
| SEC-30 | Safe errors | not started | - | - |
| SEC-31 | `SECURITY.md` with a private contact | done | - | [SECURITY.md](../SECURITY.md) |
| SEC-31 | This table | done | - | [security-evidence.md](security-evidence.md) |
| SEC-31 | One-page threat model | not started | - | - |

These parts are settings that only the owner can switch on in GitHub: push protection (SEC-22),
Dependabot security updates (SEC-23) and the `production` environment (SEC-25).
