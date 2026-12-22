"""Gate G1: all DATA checks pass, and the stock flag direction is proven and tested."""

from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Final

from shelfsense_pipeline.dataset.files import DatasetError, open_split
from shelfsense_pipeline.dataset.manifest import SPLITS, Manifest
from shelfsense_pipeline.dataset.settings import ValidationSettings
from shelfsense_pipeline.dataset.validate import validate
from shelfsense_pipeline.gates.evidence import run_tests, uncommitted
from shelfsense_pipeline.profile.check import CheckedFact
from shelfsense_pipeline.profile.report import facts_table, markdown_table
from shelfsense_pipeline.profile.run import profile_train
from shelfsense_pipeline.profile.settings import ProfileSettings

FLAG_TESTS: Final = ("pipeline/tests/test_schema.py", "pipeline/tests/test_profile_flag_check.py")
LEAKAGE_TESTS: Final = ("tests/test_leakage.py",)
RAW_DATA_TESTS: Final = ("tests/test_raw_data.py",)
RUN_OUT_FACTS: Final = ("first_flagged_hour_with_a_sale", "hour_before_with_a_sale")


@dataclass(frozen=True, slots=True)
class Check:
    requirement: str
    what: str
    passed: bool
    found: str


@dataclass(frozen=True, slots=True)
class Inputs:
    manifest: Manifest
    raw: Path
    validation: ValidationSettings
    profile: ProfileSettings
    tiers: Path
    profile_page: Path


def check_files(inputs: Inputs) -> Iterator[Check]:
    """DATA-1 and DATA-2. `eval` is opened for its hash and structure only."""
    for split in SPLITS:
        name, structure = f"SHA-256 of {split}", f"structure and content rules of {split}"
        try:
            rows = open_split(split, inputs.manifest, inputs.raw)
        except DatasetError as problem:
            yield Check("DATA-1", name, False, str(problem))
            yield Check("DATA-2", structure, False, "not run, because the file was refused")
            continue
        yield Check("DATA-1", name, True, "equal to data/manifest.json")
        limits = inputs.validation
        report = validate(
            rows, inputs.manifest.files[split].rows, limits.periods[split].days(), limits
        )
        broken = [finding.rule for finding in report.errors]
        skipped = [f"{rule.rule} (skipped)" for rule in report.skipped]
        found = "; ".join([*broken, *skipped]) or "no rule broken, none skipped"
        yield Check("DATA-2", structure, report.passed, found)


def check_profile(inputs: Inputs) -> tuple[list[Check], Mapping[str, CheckedFact]]:
    """DATA-3, DATA-4 and DATA-5, measured again on `train`."""
    flag = "flag 1 sells less than flag 0 in every hour that is judged"
    run_out = "the item runs out in the last unflagged hour"
    facts = "every published fact"
    page = f"{inputs.profile_page} is what the data gives now"
    try:
        profile, text = profile_train(inputs.manifest, inputs.raw, inputs.profile, inputs.tiers)
    except (DatasetError, OSError, ValueError) as problem:
        names = {"DATA-3": [flag], "DATA-4": [run_out], "DATA-5": [facts, page]}
        reason = f"not measured: {problem}"
        return [Check(key, what, False, reason) for key in names for what in names[key]], {}

    failed = [fact.label for fact in profile.facts.values() if not fact.passed]
    count = len(profile.facts)
    same = inputs.profile_page.is_file() and inputs.profile_page.read_text("utf-8") == text
    judged = "true" if profile.flag_check_passed else "not true"
    return [
        Check("DATA-3", flag, profile.flag_check_passed, judged),
        Check(
            "DATA-4",
            run_out,
            all(profile.facts[name].passed for name in RUN_OUT_FACTS),
            f"a sale in {profile.run_out.first_flagged_hour_with_a_sale:.1%} of first flagged "
            f"hours, and in {profile.run_out.hour_before_with_a_sale:.1%} of the hours before",
        ),
        Check(
            "DATA-5",
            facts,
            not failed,
            f"failed: {'; '.join(failed)}" if failed else f"{count} of {count} match",
        ),
        Check("DATA-5", page, same, "identical" if same else "different: run `make profile`"),
    ], profile.facts


def check_tests(requirement: str, what: str, paths: Sequence[str]) -> Check:
    return Check(requirement, what, *run_tests(paths))


def run_checks(inputs: Inputs) -> tuple[list[Check], Mapping[str, CheckedFact]]:
    """Every check runs, also after a failure, so the report shows all problems at once."""
    changed = uncommitted()
    measured, facts = check_profile(inputs)
    checks = [
        *check_files(inputs),
        *measured,
        check_tests("DATA-3", "tests of the flag's meaning, also with swapped flags", FLAG_TESTS),
        check_tests("DATA-6", "leakage tests, and leaky features that are caught", LEAKAGE_TESTS),
        check_tests("DATA-7", "no raw data in Git or in CI", RAW_DATA_TESTS),
        Check(
            "Commit",
            "code, tests, settings and lock file are committed",
            not changed,
            f"not committed: {', '.join(changed)}" if changed else "nothing uncommitted",
        ),
    ]
    return sorted(
        checks, key=lambda check: (check.requirement == "Commit", check.requirement)
    ), facts


def passed(checks: Sequence[Check]) -> bool:
    return bool(checks) and all(check.passed for check in checks)


def verdict(is_pass: bool) -> str:
    return "pass" if is_pass else "FAIL"


def render(
    checks: Sequence[Check],
    facts: Mapping[str, CheckedFact],
    manifest: Manifest,
    commit: str,
) -> str:
    """The page `docs/gates/G1.md`."""
    requirements = list(dict.fromkeys(check.requirement for check in checks))
    summary = [
        [name, verdict(passed([check for check in checks if check.requirement == name]))]
        for name in requirements
    ]
    details = [
        [check.requirement, check.what, check.found.replace("|", "/"), verdict(check.passed)]
        for check in checks
    ]
    shown = facts_table(facts) if facts else "Not measured."
    return f"""# Gate G1: Data

Written by `make gate-g1`. **Do not edit this file by hand.**

Rule: all DATA checks pass, and the stock flag direction is proven and tested.

Result: **{verdict(passed(checks))}**

- Dataset revision: `{manifest.revision}`
- Git commit of the code that was checked: `{commit}`
- The test week (`eval`) was opened only for its hash and the validation rules. Nothing about its
  sales was measured.

{markdown_table(["Requirement", "Result"], summary, text_columns=1)}

## Every check

{markdown_table(["Requirement", "Check", "Found", "Result"], details, text_columns=3)}

## Published facts, measured again

The definitions, such as run-out days, are in `docs/data-profile.md`.

{shown}
"""
