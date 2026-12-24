#!/bin/sh
# Build the portable Linux tarball for simpipe, for any distribution with
# glibc 2.35 or newer (Fedora, Arch, openSUSE, RHEL 10, Debian, Ubuntu, ...):
#
#   dist/simpipe-<version>-linux-<x86_64|aarch64>.tar.gz
#
# It unpacks into one folder laid out like a prefix, so
#   tar -xzf simpipe-*.tar.gz -C ~/.local --strip-components=1
# (or -C /usr/local as root) installs it:
#   bin/simpipe, bin/simpipe-ui                 the CLI and the desktop app
#   share/simpipe/examples                       the bundled benchmarks and examples
#   share/doc/simpipe                            README, LICENSE, CHANGELOG, third-party licenses
#   share/man/man1/simpipe.1.gz                  manual page
#   share/bash-completion, share/zsh, share/fish shell completions
#   share/applications, share/icons              desktop entry and icons
#
# Usage: packaging/linux/build-tarball.sh   (from anywhere in the checkout)
# Needs: cargo, python3, GNU tar, pkg-config, libxkbcommon-dev (build only).
# Build it on an old distribution (packaging/linux/docker-build.sh tarball
# uses Ubuntu 22.04) so that it runs on every newer one.
set -eu

ROOT=$(cd "$(dirname "$0")/../.." && pwd)
cd "$ROOT"
VERSION=$(sed -n 's/^version = "\(.*\)"/\1/p' Cargo.toml | head -1)
case $(uname -m) in
    x86_64|amd64) ARCH=x86_64 ;;
    aarch64|arm64) ARCH=aarch64 ;;
    *) ARCH=$(uname -m) ;;
esac
TARGET_DIR=${CARGO_TARGET_DIR:-$ROOT/target}
OUT="$ROOT/dist"
WORK="$TARGET_DIR/package-tarball"
NAME="simpipe-$VERSION-linux-$ARCH"
STAGE="$WORK/$NAME"

echo "simpipe $VERSION ($ARCH): building"
cargo build --release --locked -p simpipe-cli -p simpipe-ui

rm -rf "$WORK"
mkdir -p "$STAGE/bin" "$STAGE/share/simpipe" "$STAGE/share/doc/simpipe" "$OUT"
install -m 0755 -s "$TARGET_DIR/release/simpipe" "$TARGET_DIR/release/simpipe-ui" "$STAGE/bin/"

# The examples (bundled benchmarks, assembly, kernels, configs) as committed.
if git rev-parse --git-dir >/dev/null 2>&1; then
    git archive HEAD examples | tar -x -C "$STAGE/share/simpipe"
else
    cp -R examples "$STAGE/share/simpipe/"
fi

# Completions, manual page and license notices, from the binary just built.
packaging/extras.sh "$TARGET_DIR/release/simpipe" "$WORK/extras"
install -D -m 0644 "$WORK/extras/completions/simpipe.bash" "$STAGE/share/bash-completion/completions/simpipe"
install -D -m 0644 "$WORK/extras/completions/_simpipe" "$STAGE/share/zsh/site-functions/_simpipe"
install -D -m 0644 "$WORK/extras/completions/simpipe.fish" "$STAGE/share/fish/vendor_completions.d/simpipe.fish"
mkdir -p "$STAGE/share/man/man1"
gzip -9n -c "$WORK/extras/man/simpipe.1" > "$STAGE/share/man/man1/simpipe.1.gz"

install -m 0644 README.md LICENSE CHANGELOG.md "$WORK/extras/THIRD-PARTY-LICENSES.txt" "$STAGE/share/doc/simpipe/"
install -D -m 0644 packaging/linux/simpipe.desktop "$STAGE/share/applications/simpipe.desktop"
for s in 48 128 256 512; do
    install -D -m 0644 "packaging/assets/simpipe-$s.png" "$STAGE/share/icons/hicolor/${s}x${s}/apps/simpipe.png"
done
install -D -m 0644 packaging/assets/simpipe.svg "$STAGE/share/icons/hicolor/scalable/apps/simpipe.svg"

find "$STAGE" -type d -exec chmod 0755 {} +
find "$STAGE/share" -type f -exec chmod 0644 {} +
# Prebuilt guest programs stay executable (simpipe runs them, the host never does).
find "$STAGE/share/simpipe/examples/bin" -type f -exec chmod 0755 {} +

# A reproducible archive: sorted names, root ownership, the commit's time.
MTIME=$(git log -1 --format=%ct 2>/dev/null || date +%s)
TARBALL="$OUT/$NAME.tar.gz"
tar --sort=name --owner=0 --group=0 --numeric-owner --mtime="@$MTIME" -C "$WORK" -cf - "$NAME" \
    | gzip -9n > "$TARBALL"
echo "built:"
du -h "$TARBALL" | sed 's/^/  /'
