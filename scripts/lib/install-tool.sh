# Sourced by the install-*.sh scripts. Works with the old Bash 3.2 on macOS.
# Downloads one release archive, checks its SHA-256, and only then unpacks it into .cache/bin.

# Prints one of linux_x64, linux_arm64, darwin_x64 or darwin_arm64.
detect_platform() {
  local os arch
  case "$(uname -s)" in
    Linux) os=linux ;;
    Darwin) os=darwin ;;
    *) echo "Unsupported system: $(uname -s)" >&2; return 1 ;;
  esac
  case "$(uname -m)" in
    x86_64 | amd64) arch=x64 ;;
    arm64 | aarch64) arch=arm64 ;;
    *) echo "Unsupported processor: $(uname -m)" >&2; return 1 ;;
  esac
  echo "${os}_${arch}"
}

sha256_of() {
  if command -v sha256sum >/dev/null; then
    sha256sum "$1" | cut -d ' ' -f 1
  else
    shasum -a 256 "$1" | cut -d ' ' -f 1
  fi
}

# install_tool ROOT NAME VERSION URL SHA256
install_tool() {
  local root=$1 name=$2 version=$3 url=$4 expected=$5
  local bin="$root/.cache/bin" actual
  local stamp="$bin/.$name.sha256"

  if [ -x "$bin/$name" ] && [ -f "$stamp" ] && [ "$(cat "$stamp")" = "$expected" ]; then
    echo "$name $version is already installed."
    return 0
  fi

  mkdir -p "$bin"
  # Global, so that the trap can still see it after this function returns.
  work=$(mktemp -d "$root/.cache/install.XXXXXX")
  trap 'rm -rf "$work"' EXIT

  curl --fail --silent --show-error --location --proto '=https' --retry 3 \
    --output "$work/archive.tar.gz" "$url"
  actual=$(sha256_of "$work/archive.tar.gz")
  if [ "$actual" != "$expected" ]; then
    echo "REFUSED: wrong SHA-256 for $url" >&2
    echo "  expected $expected" >&2
    echo "  got      $actual" >&2
    return 1
  fi

  tar -xzf "$work/archive.tar.gz" -C "$work" "$name"
  chmod 755 "$work/$name"
  mv -f "$work/$name" "$bin/$name"
  echo "$expected" >"$stamp"
  echo "Installed $name $version in .cache/bin."
}
