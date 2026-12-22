"""The list of differences between the synthetic and the real data."""

from math import isfinite

from shelfsense_pipeline.profile.comparison import comparable_measures, largest_differences
from shelfsense_pipeline.synthetic.generate import Dataset


def test_differences_are_ranked_by_ratio_in_both_directions() -> None:
    real = {"same": 0.5, "a bit more": 0.4, "far less": 0.4, "never there": 0.0, "never": 0.0}
    fake = {"same": 0.5, "a bit more": 0.6, "far less": 0.1, "never there": 0.01, "never": 0.0}

    found = largest_differences(real, fake, count=3)

    assert [item.label for item in found] == ["never there", "far less", "a bit more"]
    assert (found[1].real, found[1].synthetic) == (0.4, 0.1)


def test_float_noise_does_not_change_the_order() -> None:
    real = {"first": 0.5, "second": 0.5}

    found = largest_differences(real, {"first": 0.5, "second": 0.5 + 1e-12}, count=2)

    assert [item.label for item in found] == ["first", "second"]


def test_a_dataset_does_not_differ_from_itself(tiny: Dataset) -> None:
    measures = comparable_measures(tiny.train.lazy(), tolerance=1e-6)

    assert all(isfinite(value) and value >= 0 for value in measures.values())
    assert {item.size for item in largest_differences(measures, measures, count=99)} == {0}
