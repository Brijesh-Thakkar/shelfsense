"""The days of the dataset, and the weather on them."""

from datetime import date, timedelta

from shelfsense_pipeline.synthetic.config import CalendarConfig


def list_days(config: CalendarConfig) -> list[date]:
    """Every training day, then every evaluation day, with no gaps."""
    total = config.train_days + config.eval_days
    return [config.first_day + timedelta(days=offset) for offset in range(total)]
