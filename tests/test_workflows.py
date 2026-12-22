"""Every workflow must follow the supply-chain rules SEC-24 and SEC-25.

`problems` holds the rules. The bad examples below prove that it catches each kind of mistake.
"""

import re
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest
import yaml

FOLDER = Path(__file__).parents[1] / ".github" / "workflows"
WORKFLOWS = sorted([*FOLDER.glob("*.yml"), *FOLDER.glob("*.yaml")])

PINNED = re.compile(r"[\w.-]+/[\w./-]+@[0-9a-f]{40}")
EXPRESSION = re.compile(r"\$\{\{(.*?)\}\}", re.DOTALL)
ALLOWED_SECRET = re.compile(r"\bsecrets\.GITHUB_TOKEN\b", re.IGNORECASE)
ANY_SECRET = re.compile(r"\bsecrets\b", re.IGNORECASE)


def triggers(workflow: dict[Any, Any]) -> set[str]:
    # YAML 1.1 reads the bare word `on` as true.
    events = workflow.get("on", workflow.get(True))
    return {events} if isinstance(events, str) else set(events or [])


def is_read_only(permissions: object) -> bool:
    if isinstance(permissions, dict):
        return all(level in ("read", "none") for level in permissions.values())
    return permissions == "read-all"


def expressions(node: object) -> Iterator[str]:
    """Every place GitHub evaluates an expression: inside ${{ }}, and a whole `if`."""
    if isinstance(node, dict):
        for key, value in node.items():
            if key == "if":
                yield str(value)
            yield from expressions(value)
    elif isinstance(node, list):
        for value in node:
            yield from expressions(value)
    elif isinstance(node, str):
        yield from EXPRESSION.findall(node)


def uses_secrets(node: object) -> bool:
    return any(ANY_SECRET.search(ALLOWED_SECRET.sub("", text)) for text in expressions(node))


def job_problems(name: str, job: dict[str, Any], *, pull_request: bool) -> Iterator[str]:
    steps = job.get("steps", [])
    for action in [part["uses"] for part in [job, *steps] if "uses" in part]:
        if not action.startswith("./") and not PINNED.fullmatch(action):
            yield f"{name}: action is not pinned: {action}"
    if any(EXPRESSION.search(step.get("run", "")) for step in steps):
        yield f"{name}: expression inside a run script"
    if "uses" not in job and "timeout-minutes" not in job:
        yield f"{name}: no timeout"
    if pull_request and (job.get("secrets") == "inherit" or uses_secrets(job)):
        yield f"{name}: pull request job uses a secret"


def problems(text: str) -> list[str]:
    workflow = yaml.safe_load(text)
    events = triggers(workflow)
    found = []
    if "pull_request_target" in events:
        found.append("pull_request_target is banned")
    if "permissions" not in workflow:
        found.append("top-level permissions are missing")
    elif not is_read_only(workflow["permissions"]):
        found.append("top-level permissions are not read-only")
    if "pull_request" in events and uses_secrets(workflow.get("env")):
        found.append("pull request workflow uses a secret")
    for name, job in workflow["jobs"].items():
        found.extend(job_problems(name, job, pull_request="pull_request" in events))
    return found


def test_there_are_workflows_to_check() -> None:
    assert WORKFLOWS


@pytest.mark.parametrize("path", WORKFLOWS, ids=lambda path: path.name)
def test_workflow_follows_the_rules(path: Path) -> None:
    assert problems(path.read_text(encoding="utf-8")) == []


SHA = "0123456789abcdef0123456789abcdef01234567"
GOOD = f"""
on:
  pull_request:
permissions:
  contents: read
jobs:
  a:
    timeout-minutes: 5
    steps:
      - uses: owner/repo/folder@{SHA} # v1.2.3
      - uses: ./.github/actions/local
      - run: echo "$TOKEN"
        env:
          TOKEN: ${{{{ secrets.GITHUB_TOKEN }}}}
"""


def test_a_good_workflow_passes() -> None:
    assert problems(GOOD) == []


@pytest.mark.parametrize("reference", ["v1.2.3", "main", SHA[:7], SHA[:39], f"{SHA}0"])
def test_unpinned_action_is_caught(reference: str) -> None:
    assert problems(GOOD.replace(f"@{SHA}", f"@{reference}")) == [
        f"a: action is not pinned: owner/repo/folder@{reference}"
    ]


def test_action_without_any_version_is_caught() -> None:
    assert problems(GOOD.replace(f"@{SHA}", "")) == ["a: action is not pinned: owner/repo/folder"]


def test_unpinned_reusable_workflow_is_caught() -> None:
    called = "owner/repo/.github/workflows/x.yml@v1"
    text = f"on: push\npermissions: {{}}\njobs:\n  a:\n    uses: {called}\n"
    assert problems(text) == [f"a: action is not pinned: {called}"]


@pytest.mark.parametrize(
    "events",
    [
        "on: pull_request_target",
        "on: [push, pull_request_target]",
        "on:\n  pull_request_target:\n    branches: [main]",
        '"on": pull_request_target',
    ],
)
def test_pull_request_target_is_caught(events: str) -> None:
    text = GOOD.replace("on:\n  pull_request:", events)
    assert problems(text) == ["pull_request_target is banned"]


def test_missing_permissions_are_caught() -> None:
    text = GOOD.replace("permissions:\n  contents: read\n", "")
    assert problems(text) == ["top-level permissions are missing"]


@pytest.mark.parametrize("value", ["write-all", "\n  contents: write", ""])
def test_wide_permissions_are_caught(value: str) -> None:
    text = GOOD.replace("permissions:\n  contents: read", f"permissions: {value}")
    assert problems(text) == ["top-level permissions are not read-only"]


@pytest.mark.parametrize(
    "expression",
    [
        "secrets.DEPLOY_KEY",
        "SECRETS.deploy_key",
        "secrets['DEPLOY_KEY']",
        "toJSON(secrets)",
        "secrets.GITHUB_TOKEN_2",
        "secrets.GITHUB_TOKEN || secrets.DEPLOY_KEY",
    ],
)
def test_secret_in_a_pull_request_job_is_caught(expression: str) -> None:
    text = GOOD.replace("secrets.GITHUB_TOKEN", expression)
    assert problems(text) == ["a: pull request job uses a secret"]
    on_push = text.replace("pull_request:", "push:")
    assert problems(on_push) == []


def test_secret_in_a_condition_is_caught() -> None:
    text = GOOD.replace("timeout-minutes: 5", "timeout-minutes: 5\n    if: secrets.KEY != ''")
    assert problems(text) == ["a: pull request job uses a secret"]


def test_inherited_secrets_are_caught() -> None:
    text = GOOD.replace("timeout-minutes: 5", "timeout-minutes: 5\n    secrets: inherit")
    assert problems(text) == ["a: pull request job uses a secret"]


def test_secret_in_the_workflow_env_is_caught() -> None:
    text = GOOD.replace("jobs:", "env:\n  KEY: ${{ secrets.KEY }}\njobs:")
    assert problems(text) == ["pull request workflow uses a secret"]


def test_expression_in_a_script_is_caught() -> None:
    text = GOOD.replace('echo "$TOKEN"', "echo ${{ github.event.pull_request.title }}")
    assert problems(text) == ["a: expression inside a run script"]


def test_missing_timeout_is_caught() -> None:
    assert problems(GOOD.replace("    timeout-minutes: 5\n", "")) == ["a: no timeout"]
