#!/usr/bin/env bash
# Installs a pinned Gitleaks into .cache/bin inside this repo (SEC-22).
# To upgrade, change VERSION and all four hashes from the release's checksums file.
set -euo pipefail

root=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
# shellcheck source=scripts/lib/install-tool.sh
source "$root/scripts/lib/install-tool.sh"

VERSION=8.30.1
platform=$(detect_platform)
case "$platform" in
  linux_x64) sha=551f6fc83ea457d62a0d98237cbad105af8d557003051f41f3e7ca7b3f2470eb ;;
  linux_arm64) sha=e4a487ee7ccd7d3a7f7ec08657610aa3606637dab924210b3aee62570fb4b080 ;;
  darwin_x64) sha=dfe101a4db2255fc85120ac7f3d25e4342c3c20cf749f2c20a18081af1952709 ;;
  darwin_arm64) sha=b40ab0ae55c505963e365f271a8d3846efbc170aa17f2607f13df610a9aeb6a5 ;;
esac

install_tool "$root" gitleaks "$VERSION" \
  "https://github.com/gitleaks/gitleaks/releases/download/v$VERSION/gitleaks_${VERSION}_$platform.tar.gz" \
  "$sha"
