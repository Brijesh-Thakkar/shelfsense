"""`make explain-scoring`: which way to score a forecast tells the truth?

It writes docs/why-in-stock-scores-mislead.md, and fails when the weights are not good enough.
"""

import argparse
import sys
from collections.abc import Sequence
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path
from time import perf_counter
from typing import Final

import yaml

from shelfsense_pipeline.forecast.explain_report import render
from shelfsense_pipeline.forecast.explain_world import ExplainSettings, failures, make_world
from shelfsense_pipeline.synthetic.config import load_config

EXPLAIN_SETTINGS: Final = Path("config/explain.yaml")
SYNTHETIC_SETTINGS: Final = Path("config/synthetic.yaml")
REPORT: Final = Path("docs/why-in-stock-scores-mislead.md")
# Git ignores this folder.
WORK_FOLDER: Final = Path(".cache/explain")


def main(arguments: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m shelfsense_pipeline.forecast.explain",
        description="Show on synthetic data what in-stock scores hide, and what weights repair.",
    )
    parser.add_argument("--settings", type=Path, default=EXPLAIN_SETTINGS)
    parser.add_argument("--out", type=Path, default=REPORT)
    parser.add_argument("--work", type=Path, default=WORK_FOLDER, help="for finished pieces")
    options = parser.parse_args(arguments)

    started = perf_counter()
    settings = ExplainSettings(**yaml.safe_load(options.settings.read_text(encoding="utf-8")))
    config = load_config(SYNTHETIC_SETTINGS, settings.size)
    hard = settings.harder_follows_busy_days
    asked = [(seed, follows) for follows in (0, hard) for seed in settings.seeds]
    # Fresh processes, because Polars cannot live through a fork.
    with ProcessPoolExecutor(settings.workers, mp_context=get_context("spawn")) as pool:
        waiting = [
            pool.submit(make_world, seed, follows, settings, options.work, config)
            for seed, follows in asked
        ]
        worlds = [one.result() for one in waiting]
    text = render(worlds, settings)
    options.out.write_text(text, encoding="utf-8")
    print(text)
    print(f"Wrote {options.out} in {perf_counter() - started:.0f} seconds")
    problems = [
        f"seed {world.seed}: {problem}"
        for world in worlds
        if not world.follows_busy_days
        for problem in failures(world, settings)
    ]
    for problem in problems:
        print(f"STOP: the weights are not good enough. {problem}", file=sys.stderr)
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
