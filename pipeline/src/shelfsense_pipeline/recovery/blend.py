"""The formula of R2: blend what a day showed with what was expected of it. PRD section 4."""

from shelfsense_pipeline.recovery.history import Floats


def expected_rate(sales: Floats, share: Floats, expected: Floats, trust: Floats) -> Floats:
    """The demand of a full day (lambda), after seeing `sales` in a `share` of it.

    `trust` is k: how many seen days the expected demand is worth. It must be above 0.
    """
    rate: Floats = (trust * expected + sales) / (trust + share)
    return rate


def blend(
    sales: Floats, share: Floats, expected: Floats, trust: Floats, actual_sales: Floats
) -> Floats:
    """Recovered demand: the sales seen, plus the expected rate over the share not seen.

    `sales` are those of the observed hours. `actual_sales` also holds the few in flagged hours, and
    demand is never below them.
    """
    rate = expected_rate(sales, share, expected, trust)
    recovered: Floats = (sales + rate * (1 - share)).clip(min=actual_sales)
    return recovered
