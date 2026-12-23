# 0018: Accept CVE-2026-92786 in LightGBM for now

Date: 2026-12-23. Status: accepted by the owner. **Review by 2027-01-20.**

## The flaw

[CVE-2026-92786](https://github.com/advisories/GHSA-fhjh-xqqj-cjf5), high. It is in every version of
LightGBM up to 4.7.0, which is the newest. When LightGBM reads a model from text, it does not check
the numbers that link the nodes of a tree. A crafted text can then make it write outside its memory
when it computes SHAP values (`pred_contrib`).

The [public report](https://github.com/lightgbm-org/LightGBM/issues/7357) describes a second fault
with the same cause: a crafted text can make an ordinary `predict` read outside its memory. So a
model from someone else is dangerous even without SHAP.

## Why our code cannot reach it

- We train models and use them in the same process. We never load one from a file or from a text that
  comes from elsewhere, and we never ask for SHAP values.
- The code that reads model text does run. `lightgbm.train()` turns its own finished model into text
  and reads it back in memory (`engine.py`, unless `keep_training_booster` is set). That text was
  written by LightGBM itself a moment before, so nobody else can change it.
- The API never installs LightGBM (`tests/test_api_dependencies.py`).

`tests/test_lightgbm_guard.py` fails when our code loads a model or asks for SHAP values. It reads
the code and does not run it, so a name that is built while the program runs would escape it.

## How it is accepted

- `.trivyignore.yaml` is the only list. Trivy accepts the finding for the `lightgbm` package only.
- `make audit-python` reads the same list. pip-audit can only ignore an ID, not a package, but this
  ID belongs to LightGBM alone. The audit of the scanners' own packages does not get it.
- `make audit-python` fails when an entry has expired, has no date or reason, or has a date more than
  30 days ahead. From 2027-01-20, 00:00 UTC, it and Trivy both fail again.

## What ends it

Whichever comes first:

- **A fixed release.** Update LightGBM and delete the entry. A
  [fix](https://github.com/lightgbm-org/LightGBM/pull/7366) was proposed but not merged on 2026-12-23.
  The scanners do not say when a fix arrives, so look at each review.
- **2027-01-20.** Check again that there is no fix and that the reasons above still hold. Only then
  set a new date.
- **A change that makes the flaw reachable.** Two planned parts must review this record before they
  are built, and must not simply relax the guard:
  - **FC-9 in M3**, the SHAP values of each forecast. This runs the code with the faulty write.
  - **ML-2 in M8**, loading model bundles. This reads model text from outside the process.

  With both and no fix, the only protection left would be the signature check of ML-2.
