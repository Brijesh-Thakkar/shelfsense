"""Dependabot must wait 7 days in every ecosystem (SEC-23) and may hold back only TypeScript.

`problems` holds the rules. The bad examples below prove that it catches each kind of mistake.
"""

from pathlib import Path

import pytest
import yaml

CONFIG = (Path(__file__).parents[1] / ".github" / "dependabot.yml").read_text(encoding="utf-8")

# Patch updates are not listed, so they stay allowed.
IGNORED = [
    (
        "npm",
        {
            "dependency-name": "typescript",
            "update-types": ["version-update:semver-major", "version-update:semver-minor"],
        },
    )
]


def problems(text: str) -> list[str]:
    updates = yaml.safe_load(text)["updates"]
    found = [
        f"{update['package-ecosystem']}: cooldown is not 7 days"
        for update in updates
        if update.get("cooldown") != {"default-days": 7}
    ]
    ignored = [
        (update["package-ecosystem"], rule)
        for update in updates
        for rule in update.get("ignore", [])
    ]
    # `versions` can also block security updates.
    if any("versions" in rule for _, rule in ignored):
        found.append("an ignore rule uses `versions`")
    if ignored != IGNORED:
        found.append("ignore rules are not exactly the TypeScript one")
    return found


def test_every_ecosystem_is_present() -> None:
    ecosystems = [update["package-ecosystem"] for update in yaml.safe_load(CONFIG)["updates"]]
    assert sorted(ecosystems) == ["github-actions", "npm", "uv"]


def test_config_follows_the_rules() -> None:
    assert problems(CONFIG) == []


@pytest.mark.parametrize("ecosystem", ["uv", "npm", "github-actions"])
@pytest.mark.parametrize("cooldown", ["", "    cooldown:\n      default-days: 3\n"])
def test_missing_or_short_cooldown_is_caught(ecosystem: str, cooldown: str) -> None:
    before, entry = CONFIG.split(f"package-ecosystem: {ecosystem}\n")
    entry = entry.replace("    cooldown:\n      default-days: 7\n", cooldown, 1)
    text = f"{before}package-ecosystem: {ecosystem}\n{entry}"
    assert problems(text) == [f"{ecosystem}: cooldown is not 7 days"]


def test_another_ignored_package_is_caught() -> None:
    text = CONFIG.replace("    ignore:\n", "    ignore:\n      - dependency-name: react\n")
    assert problems(text) == ["ignore rules are not exactly the TypeScript one"]


def test_versions_is_caught() -> None:
    rule = "      - dependency-name: typescript\n"
    text = CONFIG.replace(rule, f'{rule}        versions: [">=6.1.0"]\n')
    assert "an ignore rule uses `versions`" in problems(text)
