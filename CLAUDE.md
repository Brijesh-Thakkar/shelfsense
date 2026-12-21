# ShelfSense

ShelfSense recovers the demand hidden by stockouts in quick-commerce stores, forecasts it as a
range, turns the range into daily order quantities for each store, and tests in simulation whether
those orders are better. It must run end to end on free hosting. `docs/PRD.md` is the source of
truth: if this file and the PRD disagree, stop and ask.

## Repo layout

Folders appear when their milestone starts. Do not create empty placeholders or stub modules.

```text
pipeline/  data, recovery, forecasting, policy, simulator, experiment, jobs
api/       FastAPI app, migrations
web/       React app
edge/      Cloudflare Worker
config/    economics, features, gates, served stores
tests/     cross-part and security tests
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
