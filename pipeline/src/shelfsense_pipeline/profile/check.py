"""Compare a measured fact with its published value. See docs/decisions/0006."""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass

from shelfsense_pipeline.profile.settings import Published


@dataclass(frozen=True, slots=True)
class CheckedFact:
    """One published fact. `readings` maps each way to read it to the number measured that way."""

    label: str
    published: Published
    readings: Mapping[str, float]

    @property
    def matching(self) -> Sequence[str]:
        return [name for name, found in self.readings.items() if self.published.matches(found)]

    @property
    def passed(self) -> bool:
        """At least one reading matches. The profile shows every reading, matching or not."""
        return bool(self.matching)
