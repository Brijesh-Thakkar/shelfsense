"""Which code made a piece: a fingerprint of a module, and of everything of ours that it imports.

A commit is too strict for that. A new sentence in a report would throw away hours of forecasts that
it cannot have changed.
"""

import ast
import hashlib
from collections.abc import Iterator
from importlib.metadata import version
from importlib.util import find_spec
from pathlib import Path
from typing import Final

PACKAGE: Final = "shelfsense_pipeline"
# The libraries that turn the same code into numbers.
LIBRARIES: Final = ("lightgbm", "numpy", "polars")


def source_of(module: str) -> Path | None:
    """The file of one of our modules, and None for a name that is no module."""
    try:
        spec = find_spec(module)
    except ModuleNotFoundError:
        # The name before the last dot is a module and not a package.
        return None
    return Path(spec.origin) if spec and spec.origin else None


def imports(source: str) -> Iterator[str]:
    """Every name of our package that the source imports, anywhere in it."""
    for node in ast.walk(ast.parse(source)):
        names = [found.name for found in node.names] if isinstance(node, ast.Import) else []
        if isinstance(node, ast.ImportFrom) and node.module:
            # `from package import module` names a module only together.
            names = [node.module, *(f"{node.module}.{found.name}" for found in node.names)]
        yield from (name for name in names if name.partition(".")[0] == PACKAGE)


def modules_of(start: str) -> dict[str, str]:
    """The source of a module and of all of ours that it needs, by name."""
    found: dict[str, str] = {}
    waiting = [start]
    while waiting:
        name = waiting.pop()
        file = source_of(name)
        if name in found or file is None:
            continue
        found[name] = file.read_text(encoding="utf-8")
        waiting += imports(found[name])
    if not found:
        raise ValueError(f"there is no module {start}")
    return found


def code_of(start: str) -> str:
    """The same for the same code and libraries, and different after any change to them."""
    facts = [sorted(modules_of(start).items()), [version(name) for name in LIBRARIES]]
    return hashlib.sha256(repr(facts).encode()).hexdigest()
