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
