# 0003: Security scanners in CI

Date: 2026-12-22. Status: accepted.

## Choice

- CI jobs call the same `make` targets as a laptop, so the two cannot drift apart.
- Only four actions are used, all pinned to a commit: checkout, setup-node, setup-uv and CodeQL.
- Gitleaks and Trivy are downloaded directly, at an exact version with a checked SHA-256.
- pip-audit, Semgrep and zizmor live in `scripts/scanners`, with their own lock file.
- CI jobs share no package cache.

## Why

- Attackers moved the version tags of `aquasecurity/trivy-action` to malware in March 2026
  (GHSA-69fq-xp46-6x23). A checked download needs one less party to trust.
- One lock file would force Semgrep's pinned packages on the API and the pipeline.
- A cache shared between runs is one more thing that could be poisoned.

## What blocks a pull request

- CodeQL, Semgrep, npm audit and Trivy: high and critical findings. CodeQL and Semgrep also print
  smaller ones.
- pip-audit and zizmor: any finding. pip-audit has no severity filter, and workflows are few enough
  to keep clean.

## Limits

- Semgrep's rules are downloaded fresh on each run, so a new rule can fail an unchanged pull request.
- Dependabot does not update the versions of Gitleaks, Trivy or uv. Update those by hand.
- `scripts/scanners` overrides two versions that Semgrep pins, because they have known
  vulnerabilities.
