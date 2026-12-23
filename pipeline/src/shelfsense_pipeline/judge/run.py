"""One scoring run of every method and protocol, and the log of looks at the judging days."""

from datetime import UTC, datetime
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Final

import polars as pl

from shelfsense_pipeline.gates.settings import GateSettings
from shelfsense_pipeline.judge.bootstrap import STORE, StoreBootstrap
from shelfsense_pipeline.judge.copies import REALISTIC
from shelfsense_pipeline.judge.report import JUDGING, Page
from shelfsense_pipeline.judge.results import Plan, judge
from shelfsense_pipeline.judge.settings import JudgeSettings
from shelfsense_pipeline.profile.settings import PROFILE_SETTINGS, load_profile_settings
from shelfsense_pipeline.profile.tiers import TIER_CUTS, load_cuts
from shelfsense_pipeline.recovery.__main__ import find_cutoff
from shelfsense_pipeline.recovery.settings import RecoverySettings

TUNING: Final = "tuning"
# Git ignores this folder. The hidden rows are deleted after the run.
WORK_FOLDER: Final = Path(".cache/judge")
LOG_HEADER: Final = """\
# Every look at the judging days

Days 63 to 90 are for judging recovery, not for choosing. `make gate-g2` and
`make judge-recovery DAYS=judging` add a line here before they run. Never remove one.

| Date (UTC) | Commit | Reason |
| --- | --- | --- |
"""


def record_judging(log: Path, commit: str, reason: str) -> None:
    """Add one line to the log. It is written before the run, so no run can go missing."""
    if not log.exists():
        log.write_text(LOG_HEADER, encoding="utf-8")
    today = datetime.now(UTC).date().isoformat()
    with log.open("a", encoding="utf-8") as file:
        file.write(f"| {today} | `{commit}` | {' '.join(reason.replace('|', '/').split())} |\n")


def score_methods(
    rows: pl.LazyFrame,
    days: str,
    settings: JudgeSettings,
    recovery: RecoverySettings,
    gates: GateSettings,
    revision: str,
    commit: str,
    work: Path,
) -> Page:
    """`days` is `tuning` or `judging`. The hidden rows go to a new folder in `work`."""
    span = recovery.judging_days if days == JUDGING else recovery.tuning_days
    plan = Plan(find_cutoff(1), span, settings.cutoffs[days])
    work.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=work) as folder:
        results = judge(
            rows,
            plan,
            Path(folder),
            settings,
            recovery,
            load_cuts(TIER_CUTS),
            load_profile_settings(PROFILE_SETTINGS).tier_level_decimals,
        )
    stores = results.truth[REALISTIC][STORE]
    return Page(
        results=results,
        plan=plan,
        label=days,
        commit=commit,
        revision=revision,
        gates=gates,
        settings=settings,
        recovery=recovery,
        bootstrap=StoreBootstrap.draw(stores, gates.bootstrap, gates.g2.confidence),
    )
