# PRD: Quick-commerce demand and inventory engine

Written 21 December 2026

**Working name: ShelfSense.** A production-grade system that recovers the demand hidden by stockouts, forecasts it as a range, turns the range into daily order quantities for each store, and proves in simulation whether the orders are better. It must run end to end on free hosting.

## 1. Instructions for the Claude reading this

You are receiving this document in a web chat. Your job is to turn it into a sequence of prompts that the owner will paste into Claude Code, one at a time, to build and deploy the whole system.

- **One prompt per milestone step in section 14, in that order.** Split a step if it would change more than about 15 files.
- **Make each prompt self-contained.** Claude Code will not see this chat. Give it the goal, the files to touch, the requirement IDs with their full text, the tests to write, the commands that prove it works, and what not to do.
- **First prompt:** save this document as `docs/PRD.md` and write a short `CLAUDE.md` with the repo rules (section 13), so later prompts can refer to both.
- **Tests come with the code**, never in a later prompt. Every prompt ends with “run the checks and show me the output”.
- **Do not invent numbers.** Model results, savings and latency come only from code that ran. Until then write “not measured yet”.
- **Look up current docs** before writing config for Cloudflare, Render, Neon or GitHub Actions. Do not quote library versions from memory: install the latest stable release, then lock it.
- **Stop at each gate.** If a gate in section 14 fails, write a prompt to diagnose it. Never loosen a gate after seeing the result.
- **Tell the owner what to do by hand** (create accounts, paste secrets, click deploy) in a separate numbered list. Secrets never go into a prompt or a chat.

“MUST” is required for release. “SHOULD” is expected, and may be dropped with a written reason. “STRETCH” comes after release.

### The owner

A student in India preparing for data science and AI internships and placements. They know statistics and classical machine learning from books and are newer to building and deploying software. Explain each step’s purpose in one or two lines so they can defend every choice in an interview.

## 2. Problem and goals

Quick-commerce stores sell fresh goods that expire in days. When an item runs out, recorded sales fall to zero while customers still want it. A model trained on those sales learns that demand is low, orders less, and causes more stockouts. Ordering too much creates waste instead.

| # | Goal | How we know |
| --- | --- | --- |
| 1 | Recover demand hidden by stockouts, hour by hour | Error on days where we hide known sales on purpose |
| 2 | Forecast 7 days ahead as calibrated ranges | An 80% range contains the truth about 80% of the time |
| 3 | Convert ranges into order quantities for perishable stock | Lower total simulated cost than a well-tuned simple policy |
| 4 | Show the gain is real, not luck | A store-level experiment with correct error rates |
| 5 | Run it like production | Daily pipeline, gated releases, drift alerts, rollback, public demo |
| 6 | Ship with no known exploitable weakness | Every release check in section 11 passes |

**Headline result to produce:** percentage reduction in total simulated cost (waste + lost sales + holding) against the tuned baseline, with a 95% confidence interval, split into the part from demand recovery and the part from the ordering policy.

### Users

- **Visitor** (recruiter or interviewer): opens the link and understands the result in under a minute, with no login.
- **Store planner:** sees today’s suggested orders, the reason for each, and can override one.
- **Admin** (the owner): watches pipeline health, model versions and alerts, and can roll back.

### Out of scope

Real store integrations, payments, customer data, delivery routing, price optimisation, a mobile app, and any large language model feature.

### What must be said honestly in the product

- The data comes from a Chinese grocery company, Dingdong, not from Blinkit or Zepto. Do not use those brands in the product.
- Sales are scaled by a secret constant, so results are **percentages, never rupees**.
- The dataset has no prices, costs, stock quantities or shelf lives. Those are stated assumptions, tested across a range.
- The “live” system replays 2024 data one day at a time. The interface must say so.

## 3. Data

The only dataset is [FreshRetailNet-50K](https://huggingface.co/datasets/Dingdong-Inc/FreshRetailNet-50K), licensed **CC BY 4.0**. Commercial and non-commercial use is allowed with credit. Put the credit and paper citation in the README and the site footer.

| Fact | Value | Source |
| --- | --- | --- |
| Series | 50,000 store-product pairs, 898 stores, 18 cities | Dataset page |
| Rows | 4.5M in `train` (90 days), 350k in `eval` (7 days), about 115 MB Parquet | Dataset page |
| Dates | `train` 2024-03-28 to 2024-06-25, `eval` 2024-06-26 to 2024-07-02 | Dataset page, [official code](https://github.com/Dingdong-Inc/frn-50k-baseline) |
| Products | 865 (the paper says 863) | Counted in the files |
| Hours | 24 hourly values a day; stock analysis uses 06:00 to 22:00 (16 hours) | Official code |
| Daily rows with at least one stockout hour | 44.27% in training | [Azar 2026](https://www.mdpi.com/2411-5134/11/5/89) |

**Columns:** `city_id`, `store_id`, `management_group_id`, `first_category_id`, `second_category_id`, `third_category_id`, `product_id`, `dt`, `sale_amount`, `hours_sale` (24 floats), `stock_hour6_22_cnt`, `hours_stock_status` (24 ints), `discount` (1.0 = no discount), `holiday_flag`, `activity_flag`, `precpt`, `avg_temperature`, `avg_humidity`, `avg_wind_level`. Names and types were checked against the files.

### What the files show

These were measured on the real files on 2026-12-21, at revision `c374e85975c82816c495acfa904cc55ab14a47d3`. The build must reproduce them in M1.

| Check on `train` | Result |
| --- | --- |
| Missing values, duplicate rows, gaps in days | None |
| Daily sales equal the sum of hourly sales | Always |
| Hours out of stock, 06:00 to 22:00 | 19.9% |
| Days with any stockout hour, and out of stock all day | 44.3% and 4.0% |
| Partly stocked days that are still out of stock at closing | 91.9% |
| Hours with a sale, when flagged and not flagged | 2.9% and 37.9% |
| Products per store | 56 on average, from 1 to 164 |
| Sales that are multiples of 0.1 | 97.9% |
| Product-weeks with no stockout, per validation fold | 10% to 13% |
| Average daily sales, first week and last week | 0.79 and 1.20 |

### Traps that will silently ruin the project

1. **The stock flag is the reverse of what the paper says.** The paper defines 1 as “in stock”. The official code treats `hours_stock_status == 1` as **out of stock** and blanks those hours. `stock_hour6_22_cnt` counts out-of-stock hours, so 0 means fully in stock. The files agree with the code: flagged hours have almost no sales. So 1 means out of stock.
2. **Actual weather for a future day is not known when you order.** The official forecasting code feeds it to the model as if it were. Our main model must not. We allow it only in a separate run labelled “benchmark protocol”.
3. **Fully in-stock days are not typical days.** Busy days sell out more, so scoring only in-stock days favours low demand. Report the bias, do not hide it.
4. **Filling gaps with later days leaks the future.** Recovery used for a forecast made on day *t* may use data only up to day *t*.
5. **Ninety-seven days cannot show yearly seasons.** Do not claim it.
6. **Category and product names are anonymous numbers.** Do not invent “Tomato” or “Milk”. Show “Product 412, category 7”.
7. **`holiday_flag` marks weekends too.** It is 1 on 34% of training days. Name it “non-working day” in the code.
8. **Demand is rising.** Average sales grow about 50% from the first week to the last. Long averages will forecast too low, so give the model recent levels and trend.
9. **A few discounts are invalid.** About 0.4% are 0, and a handful are above 1. Treat 0 as missing with a flag, and cap at 1.

### Data requirements

- **DATA-1 (MUST)** Use the revision above. Download by a pinned Hugging Face commit hash, not `main`. Store the SHA-256 of each file in `data/manifest.json` and refuse to run on a mismatch. Never load remote code.
- Expected SHA-256 values for DATA-1: `train.parquet` is `6706832db892bbae4969c19d87e07975d2543d2ba7d7d4756360654785de5a3d` and `eval.parquet` is `1b118840664280c6b88bffc84c80ee1f54c05d911e354b7599e5da10995e960e`.
- **DATA-2 (MUST)** Validate with a typed schema (Pandera or equivalent): types, ranges, unique `(store_id, product_id, dt)`, no missing days, 24 values in each hourly array, `sale_amount` against the sum of `hours_sale`, and `stock_hour6_22_cnt` against the flags. Log any exceptions with counts.
- **DATA-3 (MUST)** Reproduce the flag check: compare mean hourly sales where the flag is 1 and 0, at the same hour of day. Flag 1 must be far lower in every hour. Save the table in `docs/data-profile.md`. Encode the result once as a named constant, with a test.
- **DATA-4 (MUST)** Reproduce the run-out check. The first flagged hour has a sale only 7% of the time, while the hour before it has one 94% of the time. So the item runs out during the last unflagged hour. REC-3 depends on this.
- **DATA-5 (MUST)** Write a data profile: stockout rate by hour, city and category; share of full-day stockouts; zero-sales share; smallest sales step; demand tiers; price-off patterns.
- **DATA-6 (MUST)** Every feature function takes an `as_of` date and returns nothing later than it. Planned discount, activity and holiday for future days are allowed, on the stated assumption that promotions are planned in advance.
- **DATA-7 (MUST)** Never commit raw data to the repo.

### Time splits

Day 1 is 2024-03-28.

| Use | Days |
| --- | --- |
| Rolling validation, 4 folds: train on everything before, validate on 7 days | 63-69, 70-76, 77-83, 84-90 |
| Final test, the official `eval` split | 91-97 |

These folds match Azar 2026, so results can be compared. All choices use the validation folds. The test week is scored **once per release**, and each use is recorded in `docs/test-set-log.md`.

## 4. Demand recovery

For every store, product and day, estimate what would have sold if stock had not run out, with uncertainty.

| Method | What it is | Status |
| --- | --- | --- |
| R0 | Raw sales, no recovery | Baseline |
| R1 | Scale in-stock sales up by the usual share of the day those hours represent | Baseline |
| R2 | Gamma-Poisson shrinkage (below) | **Main method** |
| R3 | LightGBM on in-stock hours, Tweedie loss, causal features | Challenger |
| R4 | TimesNet from the official code, trained on a free Kaggle GPU | STRETCH |

**R2 in detail.** Learn the usual share of a day’s demand in each hour, pooled by category, weekend or weekday, and store cluster. For one product-day, let `S` be sales in observed hours, `P` the share of the day those hours normally hold (0 to 1), `mu` the expected full-day demand from past data and known features, and `k` how strongly to trust `mu`. Then:

```latex
\hat{\lambda} = \frac{k\mu + S}{k + P}, \qquad \hat{D} = S + \hat{\lambda}\,(1 - P)
```

When stock lasted all day, `P = 1` and the answer is the actual sales. When it was out all day, `P = 0` and the answer is `mu`. In between it blends the two. Estimate `k` from data by empirical Bayes. For the expected demand, start from R1, train a small LightGBM mean model on earlier days, recompute recovered demand, and repeat once. Sales are scaled and not whole numbers, so treat this as a quasi-Poisson model and match the variance to the data.

**Early evidence that R2 works.** A quick prototype on the real data hid sales on 432,788 fully in-stock days (days 63 to 90), using only past data to fill them in. It is a feasibility check, not a result to quote: its pretend stock came from the same average that R2 uses.

| Method | Realistic hiding: WAPE / WPE | Random hiding: WAPE / WPE |
| --- | --- | --- |
| R0 raw sales | 35.9% / -35.9% | 46.7% / -46.7% |
| R1 simple scaling | 35.1% / +25.6% | 36.2% / -2.1% |
| R2 with `k` = 4 | 17.0% / +3.5% | 21.9% / +7.1% |

Simple scaling looks unbiased under random hiding and badly biased under realistic hiding. That is why REC-5 matters.

- **REC-1 (MUST)** Never replace an observed in-stock hour with a model value. Recovered demand is never below actual sales.
- **REC-2 (MUST)** Recovery is causal (DATA-6): fitting on data up to day *t* gives the same result whether or not later days exist. Test this by corrupting future rows.
- **REC-3 (MUST)** The last unflagged hour before a stockout is only partly observed, because stock ran out during it. Keep its sales, and choose how much of that hour to count as exposure (0.5, 0.75 or 1) on the tuning days. Report all three. Keep the few sales found in flagged hours, but count those hours as unobserved.
- **REC-4 (MUST)** Produce random draws as well as a mean, so uncertainty reaches the forecast. Training uses one draw per censored row, repeated over three seeds.
- **REC-5 (MUST)** Judge recovery where the truth is known. Take fully in-stock days, give each a pretend stock level, and hide every hour after cumulative sales reach it. Match the pretend stockouts to the real pattern of stockout hours. This makes busy days sell out more, as in real life. Hiding hours at random is easier and MUST be reported only as a second table. Set the pretend stock from a simple average that no recovery method uses, so the test does not favour R2.
- **REC-6 (MUST)** Report WAPE, WPE and 80% interval coverage by demand tier, hours hidden and category, plus full-day stockouts on their own.

Published reference: TimesNet reaches 27.62% WAPE and 1.43% WPE in [the dataset paper](https://arxiv.org/abs/2505.16319), using random hiding. Compare only under that same protocol.

The theory behind learning from capped sales is in [Huh et al. 2011](https://ideas.repec.org/a/inm/oropre/v59y2011i4p929-941.html).

## 5. Forecasting

Predict daily demand 1 to 7 days ahead as seven quantiles: 0.05, 0.10, 0.25, 0.50, 0.75, 0.90, 0.95.

| Model | What it is | Status |
| --- | --- | --- |
| B0 | Same weekday last week | Baseline |
| B1 | Similar Scenario Average, ported from the official code | Baseline |
| B2 | LightGBM quantiles on raw sales | Baseline, isolates the value of recovery |
| M1 | LightGBM quantiles on recovered demand | **Main model** |
| M2 | [Chronos-2](https://huggingface.co/amazon/chronos-2) without training (Apache 2.0, about 120M parameters, runs on CPU) | Challenger, on a fixed 2,000-series sample |
| M3 | [Censored quantile network](https://ar5iv.labs.arxiv.org/abs/2205.13496), trained on capped sales directly | STRETCH |

LightGBM is the main choice because [M5 competition entries](https://pmc.ncbi.nlm.nih.gov/articles/PMC9232271) built on it did well on similar retail data, and it trains without a GPU.

- **FC-1 (MUST)** Forecast each horizon directly, with days-ahead as a feature. Do not feed predictions back in. Azar 2026 blames that recursion for its 80% intervals covering only 70.3%.
- **FC-2 (MUST)** One training row per series and target day, with a randomly chosen horizon from 1 to 7 and features cut off at that horizon. This keeps the table near 4.5M rows instead of 31M.
- **FC-3 (MUST)** Features: lags and rolling statistics of recovered demand; recent stockout hours; planned discount, activity and holiday; weekday; weather up to the forecast date only; category, store and city level averages built from training data only. Cap at 60 features.
- **FC-4 (MUST)** Sort quantiles so they never cross, and clip at zero.
- **FC-5 (MUST)** Calibrate with [conformalized quantile regression](https://arxiv.org/abs/1905.03222v1) on rolling validation errors, separately by demand tier and horizon. During the daily replay, adjust with [adaptive conformal inference](https://arxiv.org/abs/2106.00170v3), using each error only once its true day has passed. Time series break the textbook guarantee, so call this “empirical coverage”.
- **FC-6 (MUST)** On stockout days the truth is partly unknown. Report coverage as a range: count unknown cases as misses for the low end and as hits for the high end. A sale above the upper limit is a definite miss.
- **FC-7 (MUST)** Report WAPE, WPE, pinball loss, coverage and interval width by horizon, tier and price-off status. Confidence intervals come from a bootstrap that resamples whole stores.
- **FC-8 (MUST)** Add a separate “benchmark protocol” table matching the official code: one forecast from day 90, in-stock days only, daily WAPE averaged over 7 days, actual future weather allowed. Published overall figures (WAPE / WPE): raw sales with TFT 31.75% / -7.37%, TimesNet recovery with TFT 29.02% / 2.58%.
- **FC-9 (MUST)** Save the top five SHAP contributions for each served forecast, using LightGBM’s built-in method.

## 6. Ordering policy

### Assumptions, stored in `config/economics.yaml`

Per unit, selling price = 1.00: purchase cost 0.40, holding 0.10 a day, waste 0.30 on top of purchase cost, lost-sale penalty 0.50 on top of lost margin. These match Azar 2026 for comparison.

For an item that lasts one day this gives a critical ratio (the service level that balances the two costs) of 1.10 / (1.10 + 0.80) = 0.579.

The data has no shelf lives. Assign 1, 2, 3, 5 or 7 days to each third-level category with a fixed seed. Label it synthetic everywhere it appears.

### Daily sequence

1. 06:00: the order placed last night arrives.
2. 06:00 to 22:00: customers buy, oldest stock first. Unmet demand is lost.
3. 22:00: stock at the end of its life is thrown away, then the next order is placed.

Lead time is 1 night by default and 2 as a sensitivity test.

| Policy | Rule |
| --- | --- |
| P0 | Order up to a 7-day average of raw sales times a safety factor, **tuned on validation data** so it is a fair opponent |
| P1 | Order up to the critical-ratio quantile of the B2 forecast (raw sales) |
| P2 | Same rule with the M1 forecast (recovered demand) |
| P3 | For each candidate quantity, simulate the days until that stock would expire over many demand paths and choose the lowest expected cost. **Main policy** |

- **INV-1 (MUST)** Order quantity = max(0, target minus stock on hand minus stock on order), rounded to steps of 0.1 (the usual step in the sales data) and capped at store capacity. Pack size and capacity are synthetic settings. Exclude stock that expires before the order arrives. The critical ratio of 0.579 is exact only for one-day items, because longer-lived leftovers can still sell. For longer lives, P1 and P2 each tune their quantile per shelf life on validation data, with equal effort.
- **INV-2 (MUST)** Never add daily quantiles to get a multi-day quantile. Build joint demand paths that keep the day-to-day correlation of past errors, then add along each path.
- **INV-3 (MUST)** P3 compares candidates on the same random paths, so differences are not noise.
- **INV-4 (MUST)** Save each decision with its forecast version, policy version, inputs and expected cost, so any order can be reproduced exactly.
- **INV-5 (SHOULD)** When the warehouse has less than stores ask for, give each unit to the store with the highest expected benefit.
- **INV-6 (STRETCH)** Learn order quantities directly from features, as in [Ban and Rudin 2019](https://ideas.repec.org/a/inm/oropre/v67y2019i1p90-108.html).

When unmet demand is lost instead of waiting, the best order is harder to work out ([Bijvank and Vis 2011](https://ideas.repec.org/a/eee/ejores/v215y2011i1p1-13.html)), which is why P3 uses simulation.

## 7. Simulator

The simulator scores policies. It must not share the forecast model’s view of the world, or the model grades its own homework.

| World | Demand comes from | Strength | Weakness |
| --- | --- | --- | --- |
| A | Real sales, only from product-weeks with no stockout | Real data | Only 10% to 13% of product-weeks qualify, and they lean toward quiet weeks |
| B | A random generator fitted to data, with a different model family and different stores from R2 and M1 | True demand is known | Depends on the generator |
| C | World B with shocks: sudden 30% jump, 30% drop, a surprise promotion, a late delivery | Tests robustness | Invented events |

**Headline number: World B, always printed beside World A.** If they disagree in direction, say so and make no savings claim.

- **SIM-1 (MUST)** Stock is tracked by age. Every unit received is sold, wasted or still on hand, checked at every step.
- **SIM-2 (MUST)** On a tiny problem (2-day life, demand 0 to 5) solve for the true best policy by dynamic programming. The simulator’s cost for that policy must agree within Monte Carlo error, and P3’s gap to the best must be reported.
- **SIM-3 (MUST)** The same seed gives the same result. All policies face the same demand.
- **SIM-4 (MUST)** Report the four combinations of {raw, recovered demand} and {P2 rule, P3 rule} to split the gain between recovery and policy.
- **SIM-5 (MUST)** Repeat over critical ratios 0.4 to 0.9, shelf lives 1 to 7, lead times 1 and 2, and oldest-first against newest-first picking. Show where the system **loses** to P0.
- **SIM-6 (MUST)** Report total cost, waste rate, fill rate and share of days with a stockout. Use at least 100 stores, and confidence intervals that resample whole stores. In World A, start all policies from the same opening stock.
- **SIM-7 (MUST)** World B runs the whole loop. Generate 97 days of true demand, let a simple past policy create stockouts, and give the pipeline only the resulting capped sales and stock flags. Recovery, forecasts and orders are then rebuilt from that history. The pipeline never sees true demand; only the scorer does.

## 8. Experiment module

This simulates how a company would test the new policy before rolling it out.

- **EXP-1 (MUST)** Randomise whole stores, stratified by city and sales volume. Analyse at store level, because rows inside a store are not independent.
- **EXP-2 (MUST)** Discard a warm-up period as long as the longest shelf life, since old stock carries over.
- **EXP-3 (MUST)** Reduce noise with [CUPED](https://exp-platform.com/cuped/), using each store’s cost before the test. Report the variance reduction measured.
- **EXP-4 (MUST)** Run 1,000 experiments with no real difference. At a 5% threshold, the false alarm rate must fall between 3.6% and 6.4%.
- **EXP-5 (MUST)** Give a power curve: stores and days needed to detect a 1%, 2% and 5% cost change.
- **EXP-6 (MUST)** Check that the split between groups matches the plan before reading any result.
- **EXP-7 (SHOULD)** Compare with a daily [switchback design](https://arxiv.org/abs/2009.00148v4) and show the bias that leftover stock causes.

## 9. How this goes beyond published work

The dataset paper stops at forecasting. [Azar 2026](https://www.mdpi.com/2411-5134/11/5/89) adds single-day ordering rules, uses daily stockout counts instead of hours, and scores profit on capped sales. This project adds hour-level causal recovery, calibrated ranges, ageing stock, an independent simulator with known demand, a proper experiment and a live system. Describe these as engineering and evaluation contributions, not as a new state of the art.

## 10. Architecture and free hosting

Heavy computing happens in scheduled jobs. The public site only reads prepared results, which keeps it fast, cheap and hard to attack.

```text
Browser (React app, no secrets)
   |
   v
Cloudflare Worker  <-- daily snapshot --  GitHub Actions  <-- pinned download --  Hugging Face dataset
(only public address,                     (daily replay,
 signs API calls)                          weekly retrain)
   |                                         |           ^
   | /api/*, signed                          | writes    | saves and verifies models
   v                                         v           v
API on Render (FastAPI)  -- reads, writes --> Neon      GitHub Releases
                                              Postgres
```

The browser calls the Worker. The Worker serves the app and daily snapshot files, and forwards `/api/*` to the API with a signature. The API reads and writes Postgres. GitHub Actions downloads the dataset, trains, writes results to Postgres, saves models to Releases and publishes a new snapshot to the Worker.

### Why these hosts

Limits checked on 2026-12-21. **Check each again before you build.**

| Part | Host | Free limit that shaped the design |
| --- | --- | --- |
| Site and entry point | [Cloudflare Workers](https://developers.cloudflare.com/workers/platform/limits/index.md) | 100,000 requests a day, 10 ms CPU per request, files up to 25 MiB |
| API | [Render](https://render.com/docs/free) free web service | [512 MB RAM and 5 GB bandwidth](https://render.com/pricing.md); sleeps after 15 idle minutes, takes about a minute to wake |
| Database | [Neon](https://neon.com/faqs/free-plan-limits-and-quotas) free Postgres | 1 GB storage, 100 compute-hours a month, sleeps after 5 idle minutes |
| Training and daily jobs | [GitHub Actions](https://docs.github.com/en/billing/concepts/product-billing/github-actions) in a public repo | Free on standard runners |
| Model files | GitHub Releases | Tied to the repo, versioned |

Rejected options:

- **Hugging Face Spaces:** Docker Spaces now [need a paid plan](https://huggingface.co/docs/hub/main/spaces-overview.md). Older tutorials say otherwise.
- **Render’s free Postgres:** it expires after 30 days.
- **Google Cloud Run:** good free limits, but it needs a card on file. Keep it as a documented alternative.
- **Next.js:** a server framework is not needed here, and its [2026 security fixes](https://vercel.com/changelog/next-js-may-2026-security-release) show the upkeep it brings. A static React app has far less to attack.

### Architecture requirements

- **ARC-1 (MUST)** The home page and every read-only page work from snapshot files while the API and database are asleep. Pages that need the API show “Waking the server, about a minute” and retry.
- **ARC-2 (MUST)** The API never loads a model or trains. A quick test put a bare FastAPI process with NumPy and a Postgres driver at 77 MB, so 512 MB is enough. CI fails if memory passes 350 MB under load.
- **ARC-3 (MUST)** `/healthz` does not touch the database. A health check that queries it would keep Neon awake and use up the monthly hours. `/readyz` does query it, and only the deploy job calls it.
- **ARC-4 (MUST)** Do not run a keep-alive pinger. Render’s 750 free hours a month are shared by staging and production, so suspend staging when it is not in use.
- **ARC-5 (MUST)** Train on all 50,000 series. Serve 60 stores, about 3,300 series, chosen once by a seeded stratified sample. Alert when the database passes 600 MB.
- **ARC-6 (MUST)** `docker compose up` runs the whole system locally with a small synthetic dataset and no cloud account.
- **ARC-7 (MUST)** All hosting config is in the repo (`render.yaml`, `wrangler.jsonc`, SQL migrations).

### Stack

- **Pipeline:** Python, Polars, LightGBM, NumPy, SciPy, Pandera, managed with `uv`.
- **API:** FastAPI, Pydantic in strict mode, psycopg 3 with parameterised SQL, Alembic.
- **Web:** React, TypeScript in strict mode, Vite, TanStack Query, and a chart library that works without `unsafe-eval`.
- **Edge:** a small TypeScript Worker.

### The replay clock

The dataset is fixed, so the live system replays it. Each daily run moves the business date forward by one day, from day 62 to day 97, then starts a new season. A run:

1. Reveals that day’s sales and scores yesterday’s forecasts.
2. Updates demand recovery and the calibration adjustment.
3. Forecasts the next 7 days, but never past day 97.
4. Computes orders under P0 and P3 and advances simulated stock for both.
5. Checks quality and drift, then writes results and publishes a snapshot.

- **PIPE-1 (MUST)** Every step can be rerun safely. A unique key on `(season, business_date, step)` stops double processing, and results become visible in one transaction.
- **PIPE-2 (MUST)** Models used on a replay day are trained only on data up to that day. Retrain on days 62, 69, 76, 83 and 90.
- **PIPE-3 (MUST)** If a run fails, the last good snapshot stays live and the site shows its age.
- **PIPE-4 (MUST)** Schedule away from the start of the hour. GitHub says scheduled jobs [can be delayed or dropped](https://docs.github.com/en/actions/reference/workflows-and-actions/events-that-trigger-workflows), and turns them off after 60 days without repo activity. Allow manual runs and catch up one missed day per run.
- **PIPE-5 (MUST)** Weekly retraining finishes within 3 hours on a 4-core runner. In a test on 4 cores with 4.5M synthetic rows and 60 features, 50 rounds of one quantile took 36 seconds and used 1.7 GB. Seven quantiles at 500 rounds would take about 45 minutes.
- **PIPE-6 (MUST)** Real training may be slower than that synthetic test, so time it at the first full run in M3 and record it.
- **PIPE-7 (MUST)** Publishing a snapshot redeploys the last released site version with new data files, never unreleased code.
- **PIPE-8 (MUST)** On stockout days the live replay has to use recovered demand as the truth, so its running costs partly depend on our own model. Label them “illustrative” and never quote them as the headline. The headline comes only from section 7.

### Model lifecycle

- **ML-1 (MUST)** Each model bundle holds LightGBM text files, a JSON config, the feature list, metrics, data hash and commit. **No pickle or joblib files**, because loading one can run hidden code.
- **ML-2 (MUST)** Publish the bundle as a GitHub Release with an [artifact attestation](https://docs.github.com/en/actions/concepts/security/artifact-attestations). Before use, the daily job verifies the attestation and SHA-256, and stops if either fails.
- **ML-3 (MUST)** A `model_versions` table records each model as candidate, shadow, champion or retired. Exactly one is champion, enforced by the database.
- **ML-4 (MUST)** A candidate runs in shadow for 7 replay days, then replaces the champion only if its pinball loss is no worse, its coverage passes gate G3, and its simulated cost is no higher. Days 91 to 97 are the test week, so they never decide a promotion: the day-90 model stays in shadow until the season restarts.
- **ML-5 (MUST)** Rollback is one admin action that points back to the previous champion. It is tested in CI.
- **ML-6 (MUST)** Drift checks each day: population stability index per feature, 7-day WPE, 7-day coverage, stockout rate and missing data. A breach on two days running opens one GitHub issue and updates it, without duplicates.
- **ML-7 (SHOULD)** Track experiments with MLflow in local file mode, and attach the run summary to the release.

### Database tables

`stores`, `products`, `series`, `daily_facts` (sales, recovered demand, stockout hours), `forecasts` (seven quantiles plus calibration version), `explanations`, `orders`, `sim_state` (stock by age), `sim_costs`, `overrides`, `experiments`, `model_versions`, `pipeline_runs`, `drift_metrics`, `alerts`, `users`, `sessions`, `audit_log`.

Use foreign keys, check constraints (quantities at least 0, quantiles in order) and indexes that match the queries. Keep the current and previous season, and delete older ones.

### API

All routes sit under `/api/v1`. Errors use one format (RFC 9457) with a request ID and no internal details.

| Method and path | Who | Purpose |
| --- | --- | --- |
| GET `/overview` | Anyone | Headline results, replay date, data age |
| GET `/stores`, `/stores/{id}/orders?date=` | Anyone | Suggested orders, paged, 100 at most |
| GET `/series/{id}/forecast` | Anyone | History, recovered demand, range, reasons |
| POST `/what-if` | Anyone | Recompute one product’s order for given costs, shelf life and stock |
| GET `/experiments`, `/monitoring` | Anyone | Experiment results, drift and coverage history |
| POST `/sandbox` | Anyone | Start a private 2-hour planner session |
| POST and DELETE `/overrides` | Planner, sandbox | Change an order, with a reason |
| GET `/auth/login`, `/auth/callback`, POST `/auth/logout` | Anyone | GitHub sign-in |
| POST `/admin/models/{id}/promote`, `/admin/rollback` | Admin | Change the champion |
| GET `/admin/audit` | Admin | Read the audit log |

With the server awake, the 95th percentile response time is at most 400 ms for reads and 1 second for what-if, at 5 requests a second. Measure with k6 and publish the result.

### Dashboard pages

1. **Overview:** the headline number with its interval, a short plain explanation, and World A beside World B.
2. **Store:** today’s orders sorted by expected cost at risk, with filters and overrides.
3. **Product:** sales, stockout hours shaded, recovered demand, forecast range, the order and its top reasons.
4. **What-if:** sliders for costs, shelf life and stock. The order updates.
5. **Experiment:** result, power curve and the no-difference check.
6. **Monitoring:** coverage over time, drift, model versions and pipeline runs.
7. **Method and limits:** how it works, the assumptions, and where it loses.

Every page works on a phone, by keyboard and with a screen reader (WCAG 2.2 AA), and has loading, empty, error and stale states.

## 11. Security

Nobody can promise software with zero vulnerabilities. The standard here is stronger than a promise because it can be checked: every control below has a test, scanners block releases, and nothing ships with an open critical or high finding. The checklist covers the [OWASP Top 10:2025](https://top10.owasp.org/2025/0x00_2025-Introduction/) and the OWASP API Security Top 10 (2023).

### What we protect, and from whom

| Threat | Example | Main defence |
| --- | --- | --- |
| Stolen credentials | A token committed to the public repo | SEC-20 to SEC-22 |
| Acting as someone else | Editing another visitor’s sandbox | SEC-1 to SEC-9 |
| Injection | SQL or script hidden in an override reason | SEC-10 to SEC-13 |
| Exhausting free limits | A bot hammering the what-if endpoint | SEC-14 to SEC-16 |
| Going around the front door | Calling the Render address directly | SEC-17 |
| Poisoned supply chain | A hijacked package or GitHub Action | SEC-23 to SEC-27 |
| Tampered model or data | A swapped model file | DATA-1, ML-1, ML-2 |

### Sign-in and access

- **SEC-1 (MUST)** No passwords. Planners and the admin sign in with GitHub OAuth, using the authorization code flow with PKCE and a single-use `state`. Request no scopes. Discard GitHub’s token after reading the numeric user ID and login name.
- **SEC-2 (MUST)** Roles are assigned by numeric GitHub ID in the database, never by username. New accounts are viewers.
- **SEC-3 (MUST)** Session IDs are 256-bit random values. Store only their SHA-256 hash. Planner sessions end after 30 idle minutes or 8 hours, sandboxes after 2 hours. Issue a new ID at sign-in and delete it on the server at logout.
- **SEC-4 (MUST)** Cookies use the `__Host-` prefix with `HttpOnly`, `Secure`, `SameSite=Lax` and `Path=/`. Never keep tokens in browser storage.
- **SEC-5 (MUST)** Every request that changes data needs a matching `Origin` header and a CSRF token tied to the session.
- **SEC-6 (MUST)** Routes deny by default. A test lists every route and fails if one has no declared access rule.
- **SEC-7 (MUST)** Check ownership on every object. A sandbox sees and edits only its own overrides. Return 404, not 403, for other people’s objects.
- **SEC-8 (MUST)** Postgres row-level security backs up SEC-7. Set the session with `set_config(..., true)` inside each transaction, because Neon’s pooler [does not keep session settings](https://neon.com/docs/connect/connection-pooling.md). The API’s database role MUST NOT own the tables or be able to bypass row security.
- **SEC-9 (MUST)** Admin actions need a sign-in from the last 15 minutes and are written to the audit log.

### Input and output

- **SEC-10 (MUST)** Strict Pydantic models with unknown fields rejected, bounds on every number, no NaN or infinity, and enums where possible. Override reasons are a fixed list plus at most 200 characters of text.
- **SEC-11 (MUST)** SQL is always parameterised. Sort and filter columns come from a fixed list.
- **SEC-12 (MUST)** User text is shown as text only. Lint rules ban `dangerouslySetInnerHTML`, `eval` and `innerHTML`. CSV exports neutralise cells that start with `=`, `+`, `-`, `@`, tab or carriage return.
- **SEC-13 (MUST)** The server never fetches an address supplied by a user. Redirects after sign-in accept only a fixed list of internal paths.

### Abuse and limits

- **SEC-14 (MUST)** Two layers of rate limits. The Worker uses [Cloudflare’s rate limiter](https://developers.cloudflare.com/workers/runtime-apis/bindings/rate-limit/), which is approximate and counted per location. The API enforces exact limits: 60 reads, 10 what-ifs and 5 sign-in attempts a minute per client, and 3 sandboxes an hour.
- **SEC-15 (MUST)** Request bodies are at most 16 KB, pages at most 100 rows, database statements at most 3 seconds, requests at most 10 seconds, and what-if work has fixed upper bounds. Allow 500 live sandboxes and 50 overrides in each. Expired ones are deleted.
- **SEC-16 (MUST)** When a limit is hit, the site falls back to snapshots instead of failing. No payment card is attached to any host, so abuse cannot create a bill.

### Network and browser

- **SEC-17 (MUST)** The Worker signs each forwarded request with HMAC-SHA256 over method, path, query, body hash, client IP, timestamp and a random nonce. The API compares in constant time, and rejects a missing or bad signature, one older than 60 seconds, or a reused nonce. It trusts the client IP only from the signed value. The Worker removes any such headers sent by the browser. `/healthz` is the only exception.
- **SEC-18 (MUST)** Security headers on every response: Content-Security-Policy starting at `default-src 'none'` with only `'self'` sources, no inline scripts and `frame-ancestors 'none'`; HSTS; `nosniff`; `Referrer-Policy: no-referrer`; a restrictive Permissions-Policy. Load no third-party scripts, fonts or analytics.
- **SEC-19 (MUST)** Send no CORS headers, since the site and API share one address. API responses tied to a session use `Cache-Control: no-store`. Turn off the API docs page in production, and publish `openapi.json` in the repo instead.

### Secrets

- **SEC-20 (MUST)** Secrets live only in each host’s secret store. The repo has `.env.example` with fake values. The app refuses to start if a secret is missing, short or a known example.
- **SEC-21 (MUST)** Separate database roles: `migrator`, `pipeline`, `api`. Each has only the rights it needs. The API cannot change forecasts, model versions or past audit entries. Connections require TLS with certificate checks.
- **SEC-22 (MUST)** GitHub secret scanning with push protection is on, and Gitleaks runs before commits and in CI. `docs/runbooks/rotate-secrets.md` gives the steps and is rehearsed once.

### Supply chain

- **SEC-23 (MUST)** Lock files with hashes for Python and Node. CI installs only from them. Dependabot waits 7 days before proposing normal updates, but proposes security fixes at once.
- **SEC-24 (MUST)** Pin every GitHub Action to a full commit hash, and give `GITHUB_TOKEN` read-only rights by default, as [GitHub advises](https://docs.github.com/en/actions/reference/security/secure-use). Do not use `pull_request_target`. Never place untrusted text directly inside a `run` script.
- **SEC-25 (MUST)** Pull request jobs receive no secrets. Deploy and pipeline secrets belong to a protected `production` environment limited to the main branch.
- **SEC-26 (MUST)** The API container uses a slim base image pinned by digest, runs as a non-root user, contains no build tools and writes only to `/tmp`.
- **SEC-27 (MUST)** CI scans run on every pull request and weekly: CodeQL and Semgrep (code), pip-audit and npm audit (packages), Trivy (container and config), zizmor (workflows). Produce an SBOM for each release.

### Logs and response

- **SEC-28 (MUST)** Structured JSON logs with a request ID. Never log cookies, tokens, signatures or full IP addresses. Store IPs only as a keyed hash, for 7 days at most.
- **SEC-29 (MUST)** The audit log is append-only and covers sign-ins, role changes, overrides, promotions, rollbacks and refused admin actions.
- **SEC-30 (MUST)** Unexpected errors return a generic message and a request ID, and never leave half-finished changes. If a security check itself fails, refuse the request.
- **SEC-31 (MUST)** Add `SECURITY.md` with a reporting contact, a one-page threat model in `docs/threat-model.md`, and `docs/security-evidence.md`, which links each SEC item to its test or scan.

### Security release gate

Before each release: no open critical or high findings, all SEC tests pass, OWASP ZAP runs against the deployed site, and these attacks are tried and fail:

1. Read or edit another sandbox’s override.
2. Call an admin route as a visitor, a sandbox and a planner.
3. Call Render directly, replay a signed request, and forge the client IP.
4. Send SQL and script payloads in every text field.
5. Send a change from another website.
6. Load a model bundle with one changed byte.

A finding may be accepted only when no fix exists and the code cannot reach it. Record the reason and a review date within 30 days.

## 12. Testing

- **TEST-1 (MUST)** Unit and property tests (Hypothesis) for recovery, quantile order, order rules, stock ageing and cost sums. At least 90% branch coverage on that code, 80% overall.
- **TEST-2 (MUST)** Leakage tests: scramble all data after the forecast date and confirm that features, recovered demand and forecasts do not change. Add one deliberately leaky feature and confirm the test catches it.
- **TEST-3 (MUST)** Known-answer tests: when synthetic data has known demand and enough rows, recovery and forecasts must land close to it.
- **TEST-4 (MUST)** Database tests run on real Postgres in a container, including row security under the real `api` role. Migrations are tested forwards and backwards.
- **TEST-5 (MUST)** API contract tests generated from the OpenAPI file with Schemathesis, plus one test for each SEC item.
- **TEST-6 (MUST)** Browser tests with Playwright: read-only pages with the API down, sandbox override, what-if, sign-in with a fake provider, phone layout, and axe accessibility checks.
- **TEST-7 (MUST)** Pipeline tests: run the same day twice, crash after each step and resume, reject a corrupt bundle, roll back.
- **TEST-8 (MUST)** Pull request checks finish in 10 minutes using the small synthetic dataset. Full training runs only on schedule or by hand.

## 13. Repository rules

```text
shelfsense/
  pipeline/     data, recovery, forecasting, policy, simulator, experiment, jobs
  api/          FastAPI app, migrations
  web/          React app
  edge/         Cloudflare Worker
  config/       economics, features, gates, served stores
  tests/        cross-part and security tests
  docs/         PRD, data profile, model card, threat model, runbooks, decisions
  .github/      workflows, Dependabot
```

- Public repo, Apache-2.0 for the code, with the dataset credited separately under CC BY 4.0.
- One branch and pull request per step. The main branch is protected and needs green checks.
- Python uses Ruff and strict type checking. TypeScript uses strict mode and ESLint.
- All random seeds, thresholds and assumptions live in `config/`, not in code.
- Each important choice gets a short decision record in `docs/decisions/`.
- `make check` runs every local check. `make reproduce` rebuilds the results tables from raw data.

## 14. Build order and gates

| Milestone | Steps, roughly one prompt each | Gate |
| --- | --- | --- |
| M0 Foundation | Repo, `CLAUDE.md`, tooling. CI with all scanners. Synthetic data generator. | Checks are green on an empty app |
| M1 Data | Pinned download and schema. Flag proof and data profile. Date-safe feature layer. | **G1** |
| M2 Recovery | R0 and R1. R2. Realistic hiding test. R3. | **G2** |
| M3 Forecast | B0 to B2 and scoring. M1. Calibration. Chronos-2. Benchmark table. | **G3** |
| M4 Simulator | Stock ageing and costs. Small exact solution. Worlds A, B and C. | **G4** |
| M5 Policy | P0 tuned, P1, P2. Joint paths and P3. Four-way split and sensitivity. | **G5** |
| M6 Experiment | Store randomisation and CUPED. False alarm and power runs. | EXP-1 to EXP-6 pass |
| M7 Backend | Migrations, roles and row security. Read routes. Sign-in and sandbox. Overrides, what-if, admin. | SEC tests pass |
| M8 Pipeline | Replay job. Registry and signing. Shadow, promotion and rollback. Drift alerts. | TEST-7 passes |
| M9 Web and edge | Worker with signing and limits. Overview, Store and Product pages. Other pages. | TEST-6 passes |
| M10 Launch | Staging deploy. Load and security tests. Production. Docs and demo. | **G6, G7, G8** |

Start M7 with a thin slice: one real forecast going from the pipeline to a deployed page. This finds hosting problems early.

### Gates

- **G1 Data:** all DATA checks pass, and the stock flag direction is proven and tested.
- **G2 Recovery:** the chosen method beats R0 and R1 on WAPE in the realistic hiding test, with a 95% interval for the difference that excludes zero. WPE is within 5% of zero.
- **G3 Forecast:** the chosen model beats B1 and B2 on pinball loss in the same way. The 80% range covers 77% to 83% of in-stock days overall, and 70% to 90% in every tier and horizon group with at least 1,000 rows. WPE is between -3% and +5% on in-stock days. The upper side is looser because those days lean toward low demand, so a correct model looks slightly high on them.
- **G4 Simulator:** SIM-1, SIM-2 and SIM-3 pass.
- **G5 Policy:** P3 costs less than tuned P0 in World B, with a 95% interval that excludes zero, and points the same way in World A. In World B the 80% range covers true demand 75% to 85% of the time.
- **G6 Platform:** latency, memory, accessibility and ARC-1 targets are met on the deployed system.
- **G7 Security:** the release gate in section 11 passes.
- **G8 Operations:** seven daily runs in a row succeed without help, a rollback is rehearsed, and a fresh clone reproduces the results.

**If a science gate (G2, G3 or G5) still fails after two serious attempts,** ship the best method, even if it is a baseline, and publish the failed result on the Method page. That is a valid and respectable outcome. Never change the gate, and never tune on the test week.

### If time runs short, cut in this order

All STRETCH items, then Chronos-2, R3, World C, the switchback comparison and the Experiment page. Never cut the leakage tests, realistic hiding test, calibration, simulator checks or security.

## 15. Accounts and secrets the owner sets up by hand

| Account | Needed for | Secrets created |
| --- | --- | --- |
| GitHub | Repo, jobs, releases, sign-in app | OAuth client ID and secret, one pair each for staging and production |
| Neon | Database, with a separate project for staging | One connection string per database role |
| Render | API | Database string, HMAC key, session and IP hashing keys |
| Cloudflare | Worker | API token limited to editing Workers, HMAC key |

Use two-factor sign-in on all four, and attach no payment card. Sign in with GitHub on the others where possible.

## 16. Finished means

- [ ] A public link opens to the result in under 3 seconds, even with the API asleep
- [ ] All gates pass, or a failed science gate is published openly
- [ ] README: the problem, architecture picture, results with intervals, how to run it, limits and data credit
- [ ] Model card, data profile, threat model, security evidence and runbooks (deploy, rollback, rotate secrets, failed pipeline)
- [ ] A 3-minute demo script: hidden demand on one product, the order it changes, the proof, the weak spots
- [ ] Resume lines that use only measured numbers and say “simulated”

### Questions the owner should be able to answer

1. Why is zero sales not zero demand, and how did you test your correction without knowing the truth?
2. Why hide stock by cumulative sales, and not at random?
3. Why does a good range matter more than a good average when ordering?
4. How do you know the simulator is not flattering your own model?
5. Why randomise stores and not products?
6. What breaks if the shelf-life assumption is wrong?
7. How does the system stop a tampered model or a forged request?

## 17. Known risks

| Risk | Response |
| --- | --- |
| Hidden demand can never be fully verified | Test on hidden known sales, show uncertainty, use known-demand World B |
| Costs and shelf lives are assumed | Sensitivity grid, and what-if sliders on the site |
| A free host changes its limits | Standard Docker and Postgres, config in the repo, Cloud Run notes as a fallback |
| Only 97 days of data | Make no seasonal claims, and state the limit on the site |
| Low-volume products are noisy | Report by tier, and fall back to the simple policy where P3 does not win on validation |

## 18. Sources

**Data and direct prior work:** [FreshRetailNet-50K dataset](https://huggingface.co/datasets/Dingdong-Inc/FreshRetailNet-50K), [paper](https://arxiv.org/abs/2505.16319) and [official code](https://github.com/Dingdong-Inc/frn-50k-baseline) (Apache-2.0). [Azar 2026, leakage-free pipeline on the same data](https://www.mdpi.com/2411-5134/11/5/89).

**Capped demand:** [Huh et al. 2011](https://ideas.repec.org/a/inm/oropre/v59y2011i4p929-941.html), [Pearce et al. 2022](https://ar5iv.labs.arxiv.org/abs/2205.13496), [Hüttel et al. 2021](https://arxiv.org/abs/2104.01214).

**Forecast ranges:** [Romano et al. 2019](https://arxiv.org/abs/1905.03222v1), [Gibbs and Candès 2021](https://arxiv.org/abs/2106.00170v3), [M5 special issue](https://pmc.ncbi.nlm.nih.gov/articles/PMC9232271), [Chronos-2](https://huggingface.co/amazon/chronos-2).

**Inventory:** [Ban and Rudin 2019](https://ideas.repec.org/a/inm/oropre/v67y2019i1p90-108.html), [Bijvank and Vis 2011](https://ideas.repec.org/a/eee/ejores/v215y2011i1p1-13.html), [Bu et al. on perishable stock](https://ira.lib.polyu.edu.hk/bitstream/10397/94980/1/Bu_Asymptotic_Optimality_Base-Stock.pdf).

**Experiments:** [CUPED, Deng et al. 2013](https://exp-platform.com/cuped/), [Bojinov et al. on switchbacks](https://arxiv.org/abs/2009.00148v4).

Hosting and security sources are linked where they are used.
