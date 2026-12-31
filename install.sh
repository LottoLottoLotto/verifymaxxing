#!/bin/sh
# Install the latest vmx release binary (SHA-256 verified).
#   curl -fsSL https://github.com/LottoLottoLotto/verifymaxxing/releases/latest/download/install.sh | sh
# Environment: VMX_INSTALL_DIR (default ~/.local/bin), VMX_VERSION (a tag such as v0.2.0; default latest).
set -eu

repo="LottoLottoLotto/verifymaxxing"
dir="${VMX_INSTALL_DIR:-$HOME/.local/bin}"

case "$(uname -s)" in
  Linux) os=linux ;;
  Darwin) os=darwin ;;
  *) echo "vmx: no release binary for $(uname -s); install from source (see the README)" >&2; exit 1 ;;
esac
case "$(uname -m)" in
  x86_64 | amd64) arch=x64 ;;
  aarch64 | arm64) arch=arm64 ;;
  *) echo "vmx: no release binary for $(uname -m); install from source (see the README)" >&2; exit 1 ;;
esac
asset="vmx-$os-$arch"

if [ -n "${VMX_VERSION:-}" ]; then
  base="https://github.com/$repo/releases/download/$VMX_VERSION"
else
  base="https://github.com/$repo/releases/latest/download"
fi

tmp="$(mktemp -d)"
trap 'rm -rf "$tmp"' EXIT
echo "Downloading $base/$asset"
curl -fsSL -o "$tmp/$asset" "$base/$asset"
curl -fsSL -o "$tmp/checksums.txt" "$base/checksums.txt"

want="$(awk -v a="$asset" '$2 == a || $2 == "*"a { print $1 }' "$tmp/checksums.txt")"
if command -v sha256sum >/dev/null 2>&1; then
  got="$(sha256sum "$tmp/$asset" | awk '{ print $1 }')"
else
  got="$(shasum -a 256 "$tmp/$asset" | awk '{ print $1 }')"
fi
if [ -z "$want" ] || [ "$want" != "$got" ]; then
  echo "vmx: SHA-256 mismatch for $asset (expected ${want:-nothing}, got $got); nothing was installed" >&2
  exit 1
fi

mkdir -p "$dir"
chmod 755 "$tmp/$asset"
mv "$tmp/$asset" "$dir/vmx"
echo "Installed $("$dir/vmx" --version | head -n 1) to $dir/vmx"
case ":$PATH:" in
  *":$dir:"*) ;;
  *) echo "Add $dir to your PATH to run vmx from anywhere." ;;
esac
echo "Later: vmx update"
