"""Measure the real training data and turn it into the profile page."""

from pathlib import Path
from typing import Final

import numpy as np

from shelfsense_pipeline.dataset.files import open_split
from shelfsense_pipeline.dataset.manifest import Manifest
from shelfsense_pipeline.dataset.settings import SETTINGS, load_settings
from shelfsense_pipeline.profile.measure import Profile, measure_profile
from shelfsense_pipeline.profile.report import render
from shelfsense_pipeline.profile.settings import ProfileSettings
from shelfsense_pipeline.profile.tiers import load_cuts
from shelfsense_pipeline.synthetic.config import load_config
from shelfsense_pipeline.synthetic.generate import generate

SYNTHETIC_SETTINGS: Final = Path("config/synthetic.yaml")


def profile_train(
    manifest: Manifest, raw: Path, settings: ProfileSettings, tiers: Path
) -> tuple[Profile, str]:
    """The measurements, and the full text of `docs/data-profile.md`. It never opens `eval`."""
    data = load_settings(SETTINGS).validation
    days = data.periods["train"].days()
    synthetic = load_config(SYNTHETIC_SETTINGS, settings.synthetic_size)
    profile = measure_profile(
        rows=open_split("train", manifest, raw),
        synthetic=generate(synthetic, np.random.default_rng(synthetic.seed)).train.lazy(),
        days=days,
        tolerance=data.sum_tolerance,
        settings=settings,
        cuts=load_cuts(tiers),
    )
    return profile, render(profile, manifest, settings, len(days))
