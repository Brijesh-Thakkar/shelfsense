"""Fail when a SARIF report holds a high or critical finding, and print every finding.

Usage: python3 scripts/sarif_gate.py FILE_OR_FOLDER

CodeQL never fails a job by itself, and Semgrep's own severity filter hides the smaller findings.
This runs on the CI machine's own Python, so it uses only the standard library.
"""

import json
import sys
from pathlib import Path
from typing import Any

# CVSS v3 and v4 define scores from 7.0 as high and from 9.0 as critical.
HIGH = 7.0


def find_rule(run: dict[str, Any], result: dict[str, Any]) -> dict[str, Any]:
    """The rule a result belongs to. CodeQL keeps its rules in extensions, not in the driver."""
    tool = run["tool"]
    rule_id = result.get("ruleId") or result.get("rule", {}).get("id")
    for component in [tool["driver"], *tool.get("extensions", [])]:
        for rule in component.get("rules", []):
            if rule["id"] == rule_id:
                return dict(rule)
    return {}


def is_blocking(rule: dict[str, Any], result: dict[str, Any]) -> bool:
    """Use the security score when there is one, otherwise the level."""
    score = rule.get("properties", {}).get("security-severity")
    if score is not None:
        return float(score) >= HIGH
    # SARIF 2.1.0: a missing level means the rule's default, and a missing default means warning.
    default = rule.get("defaultConfiguration", {}).get("level", "warning")
    return bool(result.get("level", default) == "error")


def describe(result: dict[str, Any]) -> str:
    place = "unknown place"
    for location in result.get("locations", [])[:1]:
        physical = location.get("physicalLocation", {})
        uri = physical.get("artifactLocation", {}).get("uri", "?")
        place = f"{uri}:{physical.get('region', {}).get('startLine', '?')}"
    rule_id = result.get("ruleId") or result.get("rule", {}).get("id", "?")
    return f"{place} {rule_id}: {result['message'].get('text', '')}"


def main(target: Path) -> int:
    files = sorted(target.rglob("*.sarif")) if target.is_dir() else [target]
    if not files:
        print(f"No SARIF file in {target}, so nothing was scanned.", file=sys.stderr)
        return 2
    blocking = others = 0
    for file in files:
        for run in json.loads(file.read_text(encoding="utf-8"))["runs"]:
            for result in run.get("results", []):
                blocks = is_blocking(find_rule(run, result), result)
                blocking += blocks
                others += not blocks
                print(f"{'BLOCKING' if blocks else 'lower   '} {describe(result)}")
    print(f"{blocking} high or critical, {others} lower, in {len(files)} report(s).")
    return 1 if blocking else 0


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    sys.exit(main(Path(sys.argv[1])))
