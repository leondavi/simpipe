#!/bin/sh
# Build the simpipe Linux packages in an Ubuntu 22.04 container: the .deb
# (Ubuntu 22.04 and newer, Debian 12 and newer) and the portable tarball
# (any distribution with glibc 2.35 or newer, such as Fedora and Arch).
#
# Usage: packaging/linux/docker-build.sh [deb] [tarball] [amd64] [arm64]
#        (default: both packages for both architectures)
# Output: dist/simpipe_<version>-1_<arch>.deb
#         dist/simpipe-<version>-linux-<x86_64|aarch64>.tar.gz
# A platform other than the host's runs under emulation and is slower.
set -eu

ROOT=$(cd "$(dirname "$0")/../.." && pwd)
IMAGE=ubuntu:22.04
ARCHES=
KINDS=
for a in "$@"; do
    case $a in
        amd64|arm64) ARCHES="$ARCHES $a" ;;
        deb|tarball) KINDS="$KINDS $a" ;;
        *) echo "usage: $0 [deb] [tarball] [amd64] [arm64]" >&2; exit 2 ;;
    esac
done
ARCHES=${ARCHES:-amd64 arm64}
KINDS=${KINDS:-deb tarball}

# In a git worktree the repository lives outside the checkout: mount it at the
# same path so git works in the container.
GITDIR=$(git -C "$ROOT" rev-parse --path-format=absolute --git-common-dir 2>/dev/null || true)
case $GITDIR in
    "$ROOT"/*|"") GITDIR= ;;
esac

for arch in $ARCHES; do
    echo "=== linux/$arch:$KINDS"
    docker run --rm --platform "linux/$arch" \
        -v "$ROOT":/src -w /src \
        ${GITDIR:+-v} ${GITDIR:+"$GITDIR:$GITDIR"} \
        -v "simpipe-cargo-$arch":/root/.cargo \
        -v "simpipe-rustup-$arch":/root/.rustup \
        -e CARGO_TARGET_DIR="/src/target/linux-$arch" \
        -e DEBIAN_FRONTEND=noninteractive \
        -e KINDS="$KINDS" \
        -e CARGO_BUILD_JOBS="${CARGO_BUILD_JOBS:-0}" \
        "$IMAGE" sh -euc '
            apt-get update -qq
            apt-get install -y -qq --no-install-recommends \
                ca-certificates curl git build-essential pkg-config dpkg-dev python3 \
                libxkbcommon-dev >/dev/null
            if [ ! -x /root/.cargo/bin/cargo ]; then
                curl -sSf https://sh.rustup.rs | sh -s -- -y -q --profile minimal
            fi
            . /root/.cargo/env
            rustup -q update stable >/dev/null 2>&1 || true
            git config --global --add safe.directory /src
            # 0: one job per core (the default), else the caller'"'"'s limit.
            [ "$CARGO_BUILD_JOBS" != 0 ] || unset CARGO_BUILD_JOBS
            for kind in $KINDS; do
                case $kind in
                    deb) packaging/linux/build-deb.sh ;;
                    tarball) packaging/linux/build-tarball.sh ;;
                esac
            done
        '
done
ls -lh "$ROOT"/dist/simpipe*linux* "$ROOT"/dist/simpipe_*.deb 2>/dev/null || true
