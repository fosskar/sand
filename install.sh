#!/bin/sh
# installs the sand binary of the latest release on Linux (static musl) and macOS
# usage: curl -fsSL https://raw.githubusercontent.com/fosskar/sand/main/install.sh | sh
# SAND_INSTALL_DIR: where to put sand, default ~/.local/bin
# SAND_RELEASE_URL: where to download the release assets from, default the latest github release
set -eu

repo_url=https://github.com/fosskar/sand
release_url=${SAND_RELEASE_URL:-$repo_url/releases/latest/download}
install_dir=${SAND_INSTALL_DIR:-$HOME/.local/bin}

die() {
	echo "sand install: $*" >&2
	exit 1
}

unsupported() {
	die "no prebuilt sand binary for $1; build it from source instead: cargo install --git $repo_url"
}

os=$(uname -s)
machine=$(uname -m)
case "$os:$machine" in
Linux:x86_64 | Linux:amd64) asset=sand-x86_64-linux.tar.gz ;;
Linux:aarch64 | Linux:arm64) asset=sand-aarch64-linux.tar.gz ;;
Darwin:arm64 | Darwin:aarch64) asset=sand-aarch64-macos.tar.gz ;;
Darwin:x86_64) asset=sand-x86_64-macos.tar.gz ;;
*) unsupported "$os $machine" ;;
esac

if command -v curl >/dev/null 2>&1; then
	fetch() { curl -fsSL -o "$2" "$1"; }
elif command -v wget >/dev/null 2>&1; then
	fetch() { wget -q -O "$2" "$1"; }
else
	die "curl or wget is required"
fi

verify_sha256() {
	if command -v sha256sum >/dev/null 2>&1; then
		(cd "$1" && grep "  $2\$" SHA256SUMS | sha256sum -c -) >/dev/null
	elif command -v shasum >/dev/null 2>&1; then
		(cd "$1" && grep "  $2\$" SHA256SUMS | shasum -a 256 -c -) >/dev/null
	else
		die "sha256sum or shasum is required to verify $2"
	fi
}

tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT

fetch "$release_url/$asset" "$tmp/$asset"
fetch "$release_url/SHA256SUMS" "$tmp/SHA256SUMS"
verify_sha256 "$tmp" "$asset" || die "checksum of $asset does not match SHA256SUMS"
tar -xzf "$tmp/$asset" -C "$tmp" sand

# checked before installing, so a binary that cannot run does not replace a working one
if ! output=$("$tmp/sand" --version 2>&1); then
	die "the release binary failed to run on this system: $output
build it from source instead: cargo install --git $repo_url"
fi

mkdir -p "$install_dir"
# a rename replaces a running sand, which writing over the file would not
cp "$tmp/sand" "$install_dir/.sand.new"
chmod 755 "$install_dir/.sand.new"
mv -f "$install_dir/.sand.new" "$install_dir/sand"

echo "installed sand ($output) to $install_dir/sand"
case ":$PATH:" in
*":$install_dir:"*) echo "$install_dir is on PATH" ;;
*) echo "$install_dir is not on PATH; add it to run sand by name" ;;
esac
