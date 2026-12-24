"""TEST-3: on synthetic data true demand is known, and M1 must come closer to it than B2."""

from dataclasses import replace
from datetime import date
from pathlib import Path

import numpy as np
import polars as pl
from shelfsense_pipeline.forecast.data import cut
from shelfsense_pipeline.forecast.metrics import forecast_metrics
from shelfsense_pipeline.forecast.model import recover_demand
from shelfsense_pipeline.forecast.quantiles import POINT, points
from shelfsense_pipeline.forecast.run import B2, LEARNED, M1, Settings, forecast_learned
from shelfsense_pipeline.forecast.settings import load_forecast_settings
from shelfsense_pipeline.judge.metrics import COVERAGE, WPE, measure
from shelfsense_pipeline.recovery.settings import load_recovery_settings
from shelfsense_pipeline.synthetic.config import load_config
from shelfsense_pipeline.synthetic.generate import generate

CONFIG = Path(__file__).parents[2] / "config"
RECOVERY = load_recovery_settings(CONFIG / "recovery.yaml")
FORECAST = load_forecast_settings(CONFIG / "forecast.yaml")
# Fewer rounds that learn faster, to save time.
FEWER = {"learning_rate": 0.1}
SETTINGS = Settings(
    replace(
        FORECAST,
        model=replace(FORECAST.model, rounds=60, parameters={**FORECAST.model.parameters, **FEWER}),
    ),
    replace(
        RECOVERY,
        r2=replace(
            RECOVERY.r2,
            expected=replace(
                RECOVERY.r2.expected,
                rounds=60,
                parameters={**RECOVERY.r2.expected.parameters, **FEWER},
            ),
        ),
    ),
)
CUTOFF = date(2024, 6, 18)


def test_recovery_brings_the_forecast_closer_to_true_demand() -> None:
    config = load_config(CONFIG / "synthetic.yaml", "small")
    data = generate(config, np.random.default_rng(config.seed))
    truth = data.true_demand.select(
        pl.col("store_id", "product_id").cast(pl.Int32),
        dt=pl.col("dt").str.to_date(),
        truth=pl.col("demand_amount"),
        never_flagged=pl.lit(True),
    )
    known = cut(data.train.lazy(), data.train.lazy(), CUTOFF, 7)
    recovered = recover_demand(known, SETTINGS.recovery)
    metrics = forecast_metrics(FORECAST.quantiles, FORECAST.interval)

    bias, coverage = {}, {}
    for model in LEARNED:
        demand = recovered if model == M1 else None
        found = dict(forecast_learned(known, model, demand, ["small"], SETTINGS))["small"]
        scored = found.with_columns(
            points(FORECAST.quantiles)["mean"].alias(POINT),
            dt=pl.col("as_of") + pl.duration(days="horizon"),
        ).join(truth, on=["store_id", "product_id", "dt"], validate="1:1")
        assert scored.height == found.height > 3000
        bias[model] = measure(scored, WPE, metrics) or 0
        coverage[model] = measure(scored, COVERAGE, metrics) or 0
        print(f"{model}: {bias[model]:+.1%} against true demand, range {coverage[model]:.1%}")

    assert abs(bias[M1]) < abs(bias[B2])
    assert abs(bias[M1]) < 0.1
    assert coverage[M1] > coverage[B2]
