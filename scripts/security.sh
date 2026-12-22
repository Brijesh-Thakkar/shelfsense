#!/usr/bin/env bash
# `make security`: runs every scanner that can work on this machine, side by side.
# A scanner whose service cannot be reached is SKIPPED, never counted as passed.
# CI does not use this script. It runs each make target directly, so nothing is skipped there.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."

logs=.cache/security
mkdir -p "$logs"

# Any HTTP answer will do. It only has to be reachable from here.
reachable() { curl --silent --output /dev/null --max-time 10 "https://$1"; }

# run TARGET [HOST]: exit code 0 passed, 3 skipped, anything else failed.
run() {
  if [ -n "${2:-}" ] && ! reachable "$2"; then
    echo "$2 cannot be reached from here."
    return 3
  fi
  "${MAKE:-make}" --no-print-directory "$1" || return 1
}

targets=() pids=()
start() {
  run "$@" >"$logs/$1.log" 2>&1 &
  targets+=("$1")
  pids+=("$!")
}

start scan-secrets
start scan-workflows
start scan-code semgrep.dev
start audit-python pypi.org
start audit-node registry.npmjs.org
start scan-files mirror.gcr.io

summary="" failed=0 skipped=1 # CodeQL below is always skipped.
for i in "${!targets[@]}"; do
  code=0
  wait "${pids[$i]}" || code=$?
  case $code in
    0) state="passed " ;;
    3) state="SKIPPED" skipped=$((skipped + 1)) ;;
    *) state="FAILED " failed=$((failed + 1)) ;;
  esac
  echo "=== ${targets[$i]}"
  cat "$logs/${targets[$i]}.log"
  echo
  summary+="$state ${targets[$i]}"
  [ "$code" -ne 3 ] || summary+=": $(tail -n 1 "$logs/${targets[$i]}.log")"
  summary+=$'\n'
done

echo "=== Summary"
printf '%s' "$summary"
echo "SKIPPED codeql: it runs only on GitHub. See the CodeQL jobs of the pull request."
echo "$failed failed, $skipped skipped. A skipped scanner has checked nothing."
[ "$failed" -eq 0 ]
