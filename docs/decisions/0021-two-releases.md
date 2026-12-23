# 0021: Build the PRD in two releases

Date: 2026-12-23. Status: accepted by the owner. The full lists are in `docs/release-1.md`.

## The choice

Release 1 holds the science and a static website: recovery, forecast, calibration, simulator,
policies, a replay of days 63 to 90, and the docs. Release 2 adds everything that needs a server, and
follows right after. Nothing is cancelled.

## Why

- **The results come first.** The backend only serves results. Without them it has nothing to show.
- **There is far less to attack.** Until release 2 there is no login, no database and no secret.

## What this changes in the PRD

- The order of section 14: the web pages of M9 come before M7 and M8, and only as a static site.
- "If time runs short" lists what to cut for good. Chronos-2 and World C are on that list, and here
  they only move to release 2.
- FC-9 is a MUST for release. It moves to release 2, where decision 0018 must be reviewed first.
- Gate G8 needs the daily job, so it moves with it.

## What does not change

The leakage tests, the hiding test, calibration, the simulator checks, all scanners and gates G2 to
G5 stay as they are. No gate gets easier.

## The cost

- The site cannot answer a question that was not worked out beforehand.
- The site's JSON files are a promise to release 2. If their shape drifts away from the routes in PRD
  section 10, adding the API becomes a rewrite.
- The site replays 2024 data and is not live, and it must say so.
