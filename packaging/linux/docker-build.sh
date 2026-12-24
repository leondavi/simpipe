#!/bin/sh
# Build simpipe .deb packages in an Ubuntu 22.04 container, so they install
# on Ubuntu 22.04 and newer and on Debian 12 and newer.
#
# Usage: packaging/linux/docker-build.sh [amd64] [arm64]   (default: both)
# Output: dist/simpipe_<version>-1_<arch>.deb
# A platform other than the host's runs under emulation and is slower.
set -eu

ROOT=$(cd "$(dirname "$0")/../.." && pwd)
ARCHES=${*:-amd64 arm64}
IMAGE=ubuntu:22.04

for arch in $ARCHES; do
    echo "=== linux/$arch"
    docker run --rm --platform "linux/$arch" \
        -v "$ROOT":/src -w /src \
        -v "simpipe-cargo-$arch":/root/.cargo \
        -v "simpipe-rustup-$arch":/root/.rustup \
        -e CARGO_TARGET_DIR="/src/target/linux-$arch" \
        -e DEBIAN_FRONTEND=noninteractive \
        "$IMAGE" sh -euc '
            apt-get update -qq
            apt-get install -y -qq --no-install-recommends \
                ca-certificates curl git build-essential pkg-config dpkg-dev \
                libxkbcommon-dev >/dev/null
            if [ ! -x /root/.cargo/bin/cargo ]; then
                curl -sSf https://sh.rustup.rs | sh -s -- -y -q --profile minimal
            fi
            . /root/.cargo/env
            rustup -q update stable >/dev/null 2>&1 || true
            git config --global --add safe.directory /src
            packaging/linux/build-deb.sh
        '
done
VERSION=$(sed -n 's/^version = "\(.*\)"/\1/p' "$ROOT/Cargo.toml" | head -1)
ls -lh "$ROOT"/dist/simpipe_"$VERSION"-1_*.deb
