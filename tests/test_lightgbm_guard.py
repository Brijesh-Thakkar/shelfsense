"""CVE-2026-92786 is accepted because our code never loads a LightGBM model and never asks for SHAP
values. This fails when that stops being true: review decision 0018 before you change it.
"""

import ast
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).parents[1]

# Ways to give LightGBM a model as a file or as text, from its `basic.py` and `engine.py`.
LOADING = {
    "model_file",
    "model_str",
    "init_model",
    "model_from_string",
    "from_model_file",
    "LGBM_BoosterCreateFromModelfile",
    "LGBM_BoosterLoadModelFromString",
}
# The last two are other names of the same setting. The shap package asks LightGBM for the same.
SHAP = {"pred_contrib", "predict_contrib", "is_predict_contrib", "shap"}
# The same arguments without a name: this many arguments by position reach one of them.
BY_POSITION = {"Booster": 3, "CVBooster": 1, "train": 7, "cv": 10, "predict": 6}


def names_in(node: ast.AST) -> list[str]:
    """The names that a piece of code uses. Whole strings count, for `{"pred_contrib": True}`."""
    match node:
        case ast.Name(id=name) | ast.Attribute(attr=name) | ast.Constant(value=str(name)):
            return [name]
        case ast.keyword(arg=str(name)):
            return [name]
        case ast.Import(names=found):
            return [alias.name.split(".")[0] for alias in found]
        case ast.ImportFrom(module=module, names=found):
            return [(module or "").split(".")[0], *(alias.name for alias in found)]
    return []


def findings(code: str) -> list[str]:
    """Each use of a banned name, and each call with enough arguments to reach one."""
    found = []
    for node in ast.walk(ast.parse(code)):
        line = getattr(node, "lineno", 0)
        found += [f"line {line}: {name}" for name in names_in(node) if name in LOADING | SHAP]
        if isinstance(node, ast.Call):
            called = [name for name in names_in(node.func) if name in BY_POSITION]
            found += [
                f"line {line}: {name} with {len(node.args)} arguments by position"
                for name in called
                if len(node.args) >= BY_POSITION[name]
            ]
    return found


def source_files() -> list[Path]:
    """Every Python file of the repo, new ones too, except tests."""
    listed = subprocess.run(
        ["git", "ls-files", "--cached", "--others", "--exclude-standard", "--", "*.py"],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=True,
    ).stdout.splitlines()
    files = [ROOT / name for name in listed if "tests" not in Path(name).parts]
    return [file for file in files if file.is_file()]


def test_our_code_loads_no_model_and_asks_for_no_shap_values() -> None:
    files = source_files()
    assert ROOT / "pipeline/src/shelfsense_pipeline/recovery/expected.py" in files
    found = {
        str(file.relative_to(ROOT)): uses
        for file in files
        if (uses := findings(file.read_text(encoding="utf-8")))
    }
    assert not found, f"Review docs/decisions/0018-accepted-lightgbm-flaw.md first: {found}"


@pytest.mark.parametrize(
    "code",
    [
        # From a file.
        'lightgbm.Booster(model_file="m.txt")',
        'lightgbm.Booster(None, None, "m.txt")',
        'lightgbm.train(p, d, init_model="m.txt")',
        'lightgbm.train(p, d, 10, None, None, None, "m.txt")',
        'lightgbm.CVBooster("m.txt")',
        # From a string.
        "lgb.Booster(model_str=text)",
        "from lightgbm import Booster as B\nB(model_str=text)",
        "booster.model_from_string(text)",
        'lightgbm.Booster(**{"model_str": text})',
        # SHAP values.
        "model.predict(x, pred_contrib=True)",
        "model.predict(x, 0, None, False, False, True)",
        'model.predict(x, **{"pred_contrib": True})',
        "import shap",
        "from shap import TreeExplainer",
    ],
)
def test_a_deliberate_example_is_caught(code: str) -> None:
    assert findings(code)


def test_training_and_predicting_are_allowed() -> None:
    code = "def f() -> lightgbm.Booster: return lightgbm.train(p, d, num_boost_round=9)"
    assert not findings(code)
    assert not findings("model.predict(x)")
