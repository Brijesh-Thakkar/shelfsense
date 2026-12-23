"""Gate G2 follows its rule exactly, runs once, and cannot lose a look at the judging days.

Everything here is synthetic, so no result says anything about the real gate.
"""

from collections.abc import Callable
from dataclasses import replace
from pathlib import Path

import polars as pl
import pytest
from shelfsense_pipeline.gates import __main__ as gates
from shelfsense_pipeline.gates.g1 import Check
from shelfsense_pipeline.gates.g2 import TESTS, best_method, check_rule, render
from shelfsense_pipeline.gates.settings import load_gate_settings
from shelfsense_pipeline.judge.copies import REALISTIC
from shelfsense_pipeline.judge.report import Page
from shelfsense_pipeline.judge.run import score_methods
from shelfsense_pipeline.judge.settings import load_judge_settings
from shelfsense_pipeline.recovery.settings import RecoverySettings
from shelfsense_pipeline.synthetic.generate import Dataset

ROOT = Path(__file__).parents[2]
GATES = load_gate_settings(ROOT / "config" / "gates.yaml")
type Factors = dict[str, float]


@pytest.fixture(autouse=True)
def in_the_repo(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(ROOT)


@pytest.fixture(scope="module")
def page(tiny: Dataset, quick: RecoverySettings, tmp_path_factory: pytest.TempPathFactory) -> Page:
    """A real run on four fake stores, with tiny models."""
    with pytest.MonkeyPatch.context() as patch:
        patch.chdir(ROOT)
        settings = load_judge_settings(ROOT / "config" / "judge.yaml")
        work = tmp_path_factory.mktemp("work")
        rows = tiny.train.lazy()
        return score_methods(rows, "tuning", settings, quick, GATES, "rev", "abc", work)


def answers(page: Page, factors: Factors, minimum_stores: int = 2) -> Page:
    """The same page, where each method named returns the truth times a factor."""
    realistic = dict(page.results.scored[REALISTIC])
    for method, factor in factors.items():
        realistic[method] = realistic[method].with_columns(recovered=pl.col("truth") * factor)
    scored = {**page.results.scored, REALISTIC: realistic}
    bootstrap = replace(page.bootstrap, minimum_stores=minimum_stores)
    return replace(page, results=replace(page.results, scored=scored), bootstrap=bootstrap)


@pytest.mark.parametrize(
    ("factors", "expected"),
    [
        ({"r0": 0.6, "r1": 0.8, "r2": 0.96}, [True, True, True]),
        ({"r0": 0.6, "r1": 0.8, "r2": 1.04}, [True, True, True]),
        # Better than both, but too low or too high in total.
        ({"r0": 0.6, "r1": 0.8, "r2": 0.94}, [True, True, False]),
        ({"r0": 0.6, "r1": 0.8, "r2": 1.06}, [True, True, False]),
        # Worse than R1, or just as good.
        ({"r0": 0.6, "r1": 0.98, "r2": 0.97}, [True, False, True]),
        ({"r0": 0.6, "r1": 0.97, "r2": 0.97}, [True, False, True]),
    ],
)
def test_each_part_of_the_rule_can_fail(page: Page, factors: Factors, expected: list[bool]) -> None:
    checks = check_rule(answers(page, factors), "r2")

    assert [check.requirement for check in checks] == ["WAPE", "WAPE", "WPE"]
    assert [check.passed for check in checks] == expected


def test_without_an_interval_nothing_is_proven(page: Page) -> None:
    few = answers(page, {"r0": 0.6, "r1": 0.8, "r2": 1}, minimum_stores=10)

    assert [check.passed for check in check_rule(few, "r2")] == [False, False, True]


def test_an_interval_that_holds_zero_fails(page: Page) -> None:
    """R2 is better in total, but only because of one of the four stores."""
    scored = answers(page, {"r0": 0.6, "r1": 0.95, "r2": 0.96}).results.scored
    days = scored[REALISTIC]["r2"]
    lucky = days.group_by("store_id").agg(pl.col("truth").sum()).sort("truth")["store_id"][-1]
    recovered = pl.col("truth") * pl.when(pl.col("store_id") == lucky).then(1).otherwise(0.949)
    mixed = {**scored[REALISTIC], "r2": days.with_columns(recovered=recovered)}
    base = answers(page, {})
    one = replace(base, results=replace(base.results, scored={**scored, REALISTIC: mixed}))

    _, against_r1, _ = check_rule(one, "r2")

    assert against_r1.found.startswith("-")
    assert not against_r1.passed


def test_a_better_method_is_named_but_not_used(page: Page) -> None:
    one = answers(page, {"r0": 0.6, "r1": 0.8, "r2": 0.97, "r3": 0.99})

    text = render(one, "r2", check_rule(one, "r2"), "scores.md", real=True)

    assert best_method(one) == "r3"
    assert "**R3 has a lower WAPE than R2 on these days.**" in text
    assert "Nothing is switched" in text
    assert "Result: **pass**" in text
    assert "REHEARSAL" not in text


type Run = Callable[..., int]


@pytest.fixture
def docs(tmp_path: Path) -> Path:
    return tmp_path / "docs"


@pytest.fixture
def run(
    page: Page,
    docs: Path,
    tmp_path: Path,
    tiny_folder: Path,
    tiny_manifest: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> Run:
    """The real path of the gate, with fake files, a fake docs folder and ready scores."""
    monkeypatch.setattr(gates, "DOCS", docs)
    monkeypatch.setattr(gates, "REHEARSAL", tmp_path / "rehearsal")
    monkeypatch.setattr(gates, "MANIFEST", tiny_manifest)
    monkeypatch.setattr(gates, "uncommitted", list)
    monkeypatch.setattr(gates, "check_tests", lambda: [Check("Tests", "all", True, "9 passed")])

    def call(*extra: str, scored: Page | Exception | None = None) -> int:
        def score(*_: object) -> Page:
            if isinstance(scored, Exception):
                raise scored
            return scored or answers(page, {"r0": 0.6, "r1": 0.8, "r2": 0.97})

        monkeypatch.setattr(gates, "score_methods", score)
        files = ["--manifest", str(tiny_manifest), "--raw", str(tiny_folder)]
        return gates.main(["g2", *files, *extra])

    return call


def log_lines(folder: Path) -> list[str]:
    lines = (folder / "judging-log.md").read_text(encoding="utf-8").splitlines()
    return [line.split(" | ")[-1].rstrip(" |") for line in lines if line.startswith("| 2")]


def test_a_pass_writes_the_reports_and_one_line_in_the_log(run: Run, docs: Path) -> None:
    assert run() == 0

    assert "Result: **pass**" in (docs / "gates" / "G2.md").read_text(encoding="utf-8")
    assert (docs / "recovery-results-judging.md").is_file()
    assert log_lines(docs) == ["Gate G2 for R2"]


def test_a_failure_is_written_too_and_is_an_error(run: Run, docs: Path, page: Page) -> None:
    assert run(scored=answers(page, {"r0": 0.6, "r1": 0.8, "r2": 0.9})) == 1

    text = (docs / "gates" / "G2.md").read_text(encoding="utf-8")
    assert "Result: **FAIL**" in text
    assert "-10.0%" in text
    assert log_lines(docs) == ["Gate G2 for R2"]


def test_a_crash_leaves_its_line_in_the_log_and_no_result(run: Run, docs: Path) -> None:
    with pytest.raises(MemoryError):
        run(scored=MemoryError())

    assert not (docs / "gates" / "G2.md").exists()
    assert not (docs / "recovery-results-judging.md").exists()
    after = "The run above stopped with MemoryError, and wrote no result"
    assert log_lines(docs) == ["Gate G2 for R2", after]


def test_a_second_run_needs_a_reason(
    run: Run, docs: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert run() == 0
    first = (docs / "gates" / "G2.md").read_text(encoding="utf-8")

    assert run() == 1
    assert "already holds a result" in capsys.readouterr().err
    assert run("--reason", "a second attempt") == 0

    assert (docs / "gates" / "G2.md").read_text(encoding="utf-8") == first
    assert log_lines(docs) == ["Gate G2 for R2", "a second attempt"]


@pytest.mark.parametrize("problem", ["tests", "commit", "folder", "data"])
def test_a_run_that_cannot_count_never_opens_the_judging_days(
    run: Run, docs: Path, tmp_path: Path, problem: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    extra = []
    if problem == "tests":
        failed = Check("Tests", "leakage", False, "1 failed")
        monkeypatch.setattr(gates, "check_tests", lambda: [failed])
    if problem == "commit":
        monkeypatch.setattr(gates, "uncommitted", lambda: ["config/recovery.yaml"])
    if problem == "folder":
        extra = ["--folder", str(tmp_path / "hidden")]
    if problem == "data":
        extra = ["--raw", str(tmp_path / "nothing")]

    assert run(*extra) == 1
    assert not (docs / "judging-log.md").exists()
    assert not (docs / "gates" / "G2.md").exists()


def test_a_rehearsal_never_writes_to_the_docs(run: Run, docs: Path, tmp_path: Path) -> None:
    assert run("--days", "tuning") == 0

    text = (tmp_path / "rehearsal" / "gates" / "G2.md").read_text(encoding="utf-8")
    assert "A REHEARSAL. This is not the result of the gate" in text
    assert log_lines(tmp_path / "rehearsal") == ["Gate G2 for R2"]
    assert run("--days", "tuning", "--folder", str(docs / "deeper")) == 1
    assert not docs.exists()


def test_other_data_is_always_a_rehearsal(
    run: Run, docs: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(gates, "MANIFEST", ROOT / "data" / "manifest.json")

    assert run("--days", "judging") == 0
    assert (tmp_path / "rehearsal" / "gates" / "G2.md").is_file()
    assert not docs.exists()


def test_the_tests_of_the_gate_exist() -> None:
    assert all((ROOT / path).is_file() for paths in TESTS.values() for path in paths)
