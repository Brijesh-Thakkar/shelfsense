#!/usr/bin/env bash
# Installs a pinned Trivy into .cache/bin inside this repo (SEC-27).
# We download the program itself instead of using aquasecurity/trivy-action, whose version tags
# were moved to malware in March 2026 (GHSA-69fq-xp46-6x23).
# To upgrade, change VERSION and all four hashes from the release's checksums file.
set -euo pipefail

root=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
# shellcheck source=scripts/lib/install-tool.sh
source "$root/scripts/lib/install-tool.sh"

VERSION=0.77.0
platform=$(detect_platform)
case "$platform" in
  linux_x64) file=Linux-64bit sha=c9504e6ff8184b91e8e7266c84ad8538f76347f1e5488e07cb083855883cd9a6 ;;
  linux_arm64) file=Linux-ARM64 sha=fd74c0251b136a68532f1cdbe38c3a52c2da1b4f11b0b81f643babfbc36ca595 ;;
  darwin_x64) file=macOS-64bit sha=80418b41b3371b2013a28d438f6051e0d430ba6619a71efb4bcb423b367fdfd7 ;;
  darwin_arm64) file=macOS-ARM64 sha=83a0ed9b360e31c07b9bdfed3dadea01136f83fbe3b7f6f57112b2aa033783c5 ;;
esac

install_tool "$root" trivy "$VERSION" \
  "https://github.com/aquasecurity/trivy/releases/download/v$VERSION/trivy_${VERSION}_$file.tar.gz" \
  "$sha"
