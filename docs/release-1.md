# What release 1 holds

ShelfSense is built in two releases. **Nothing in the PRD is cancelled.** Release 2 is planned right
after release 1. Where this page differs from `docs/PRD.md`, this page wins. The reasons are in
`docs/decisions/0021-two-releases.md`.

## Release 1

- Demand recovery, the forecast and its calibration.
- The simulator and the ordering policies.
- A static website with a replay of days 63 to 90.
- The docs.

**The site must say that it replays 2024 data and is not live.**

## Release 2

| Left for release 2 | In the PRD |
| --- | --- |
| API | section 10 |
| Database | section 10 |
| Sign-in | section 11 |
| Sandbox | sections 10 and 11 |
| Overrides | section 10 |
| Admin pages | section 10 |
| The daily live job | section 10, the replay clock |
| Model registry | section 10, ML-1 to ML-4 |
| Rollback | ML-5 |
| Drift alerts | ML-6 |
| SHAP values | FC-9, see `docs/decisions/0018-accepted-lightgbm-flaw.md` |
| Chronos-2 | section 5, model M2 |
| World C | section 7 |
| Newest-first picking | section 7 |
| Gate G8 | section 14 |

## Never cut

These stay in release 1 in full: the leakage tests, the hiding test, calibration, the simulator
checks, all security scanners, and gates G2 to G5.

## What release 1 must leave ready

Release 2 must be able to add the API without a rewrite. So the site's JSON files keep a shape close
to the read routes in PRD section 10:

| JSON file for | Route that replaces it |
| --- | --- |
| The headline results, the replay date and the age of the data | `GET /overview` |
| The stores | `GET /stores` |
| The orders of one store on one day | `GET /stores/{id}/orders?date=` |
| The history, recovered demand and range of one series | `GET /series/{id}/forecast` |
| The experiment and the coverage history | `GET /experiments`, `GET /monitoring` |

The page that reads a file should not need to know whether a file or the API answered.
