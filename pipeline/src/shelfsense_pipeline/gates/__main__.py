"""Command line: python -m shelfsense_pipeline.gates g1|g2"""

import argparse
import sys
from collections.abc import Sequence
from pathlib import Path
from resource import RUSAGE_SELF, getrusage
from typing import Final

from shelfsense_pipeline.dataset.files import MANIFEST, RAW_FOLDER, DatasetError, open_split
from shelfsense_pipeline.dataset.manifest import load_manifest
from shelfsense_pipeline.dataset.settings import SETTINGS, load_settings
from shelfsense_pipeline.gates.evidence import find_commit, uncommitted
from shelfsense_pipeline.gates.g1 import Inputs, passed, render, run_checks, verdict
from shelfsense_pipeline.gates.g2 import check_rule, check_tests
from shelfsense_pipeline.gates.g2 import render as render_g2
from shelfsense_pipeline.gates.settings import GATE_SETTINGS, load_gate_settings
from shelfsense_pipeline.judge.report import JUDGING
from shelfsense_pipeline.judge.report import render as render_scores
from shelfsense_pipeline.judge.run import TUNING, WORK_FOLDER, record_judging, score_methods
from shelfsense_pipeline.judge.settings import JUDGE_SETTINGS, load_judge_settings
from shelfsense_pipeline.profile.settings import PROFILE_SETTINGS, load_profile_settings
from shelfsense_pipeline.profile.tiers import TIER_CUTS
from shelfsense_pipeline.recovery.settings import RECOVERY_SETTINGS, load_recovery_settings

REPORT: Final = Path("docs/gates/G1.md")
DOCS: Final = Path("docs")
# Git ignores this folder.
REHEARSAL: Final = Path(".cache/rehearsal")
PROFILE_PAGE: Final = Path("docs/data-profile.md")


def run_g1(options: argparse.Namespace) -> int:
    """Write the report whether the gate passes or fails."""
    manifest, commit = load_manifest(options.manifest), find_commit()
    checks, facts = run_checks(
        Inputs(
            manifest=manifest,
            raw=options.raw,
            validation=load_settings(options.data_config).validation,
            profile=load_profile_settings(options.profile_config),
            tiers=options.tiers,
            profile_page=options.profile_page,
        )
    )
    options.out.parent.mkdir(parents=True, exist_ok=True)
    options.out.write_text(render(checks, facts, manifest, commit), encoding="utf-8")
    for check in checks:
        print(f"{verdict(check.passed)}  {check.requirement}: {check.what} ({check.found})")
    print(f"Gate G1: {verdict(passed(checks))}. Dataset {manifest.revision}, commit {commit}")
    print(f"Wrote {options.out}")
    return 0 if passed(checks) else 1


def run_g2(options: argparse.Namespace) -> int:
    """Judge the chosen method on the judging days, once. Anything else is only a rehearsal."""
    real = options.days == JUDGING and options.manifest == MANIFEST
    folder = DOCS if real else options.folder or REHEARSAL
    if real and options.folder:
        raise ValueError(f"the real gate always writes to {DOCS}, so that no result can hide")
    if not real and folder.resolve().is_relative_to(DOCS.resolve()):
        raise ValueError(f"a rehearsal must not write to {DOCS}")
    report, log = folder / "gates" / "G2.md", folder / "judging-log.md"
    scores = folder / f"recovery-results-{options.days}.md"
    if real and report.exists() and not options.reason.strip():
        raise ValueError(f'{report} already holds a result. To judge again, add REASON="why"')
    if changed := uncommitted():
        raise ValueError(f"commit first, so that the result belongs to one commit: {changed}")

    settings, recovery = (
        load_judge_settings(JUDGE_SETTINGS),
        load_recovery_settings(RECOVERY_SETTINGS),
    )
    gates, manifest = load_gate_settings(GATE_SETTINGS), load_manifest(options.manifest)
    commit, method = find_commit(), recovery.chosen_method
    tests = check_tests()
    if not passed(tests):
        # Broken code must not use up a look at the judging days.
        problems = "; ".join(f"{check.what}: {check.found}" for check in tests if not check.passed)
        raise ValueError(f"the tests failed, so no day was judged: {problems}")
    rows = open_split("train", manifest, options.raw)

    report.parent.mkdir(parents=True, exist_ok=True)
    record_judging(log, commit, options.reason or f"Gate G2 for {method.upper()}")
    try:
        page = score_methods(
            rows, options.days, settings, recovery, gates, manifest.revision, commit, options.work
        )
        checks = [*check_rule(page, method), *tests]
        text = render_g2(page, method, checks, str(scores), real=real)
        shown = render_scores(page)
    except BaseException as problem:
        reason = f"The run above stopped with {type(problem).__name__}, and wrote no result"
        record_judging(log, commit, reason)
        raise
    scores.write_text(shown, encoding="utf-8")
    report.write_text(text, encoding="utf-8")

    print(shown.partition("## Details")[0])
    for check in checks:
        print(f"{verdict(check.passed)}  {check.requirement}: {check.what} ({check.found})")
    kind = "Gate G2" if real else "Rehearsal of gate G2"
    print(f"{kind}: {verdict(passed(checks))}. Dataset {manifest.revision}, commit {commit}")
    # Linux counts the peak in units of 1024 bytes.
    print(f"Peak memory: {getrusage(RUSAGE_SELF).ru_maxrss * 1024 / 1e9:.2f} GB")
    print(f"Wrote {scores}, {report} and {log}")
    return 0 if passed(checks) else 1


def main(arguments: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m shelfsense_pipeline.gates", description="Run a gate and write its report."
    )
    commands = {"g1": run_g1, "g2": run_g2}
    parser.add_argument("gate", choices=commands)
    parser.add_argument("--manifest", type=Path, default=MANIFEST)
    parser.add_argument("--raw", type=Path, default=RAW_FOLDER, help="folder of the real files")
    parser.add_argument("--data-config", type=Path, default=SETTINGS)
    parser.add_argument("--profile-config", type=Path, default=PROFILE_SETTINGS)
    parser.add_argument("--tiers", type=Path, default=TIER_CUTS)
    parser.add_argument("--profile-page", type=Path, default=PROFILE_PAGE)
    parser.add_argument("--out", type=Path, default=REPORT, help="for `g1`: the report to write")
    parser.add_argument(
        "--days", choices=(JUDGING, TUNING), default=JUDGING, help="for `g2`: `tuning` rehearses it"
    )
    parser.add_argument("--folder", type=Path, help="for a rehearsal of `g2`: where to write")
    parser.add_argument("--reason", default="", help="for `g2`: why it runs, for the log")
    parser.add_argument("--work", type=Path, default=WORK_FOLDER, help="for the hidden rows")
    options = parser.parse_args(arguments)

    try:
        return commands[options.gate](options)
    except (DatasetError, OSError, ValueError) as problem:
        print(f"Stopped: {problem}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
