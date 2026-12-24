#!/bin/sh
# Set the version and the sha256 checksums of the Homebrew formula and cask
# from a release's checksum file.
#
# Usage: packaging/homebrew/update.sh VERSION [SHA256SUMS-FILE]
#
# Without a file, it downloads SHA256SUMS-packages from the GitHub release
# vVERSION (the Packages workflow attaches it). Then copy Formula/simpipe.rb
# and Casks/simpipe-app.rb into the tap repository leondavi/homebrew-simpipe.
set -eu

DIR=$(cd "$(dirname "$0")" && pwd)
[ $# -ge 1 ] || { echo "usage: $0 VERSION [SHA256SUMS-FILE]" >&2; exit 2; }
VERSION=${1#v}
SUMS=${2:-}
TMP=$(mktemp -d)
trap 'rm -rf "$TMP"' EXIT
if [ -z "$SUMS" ]; then
    SUMS="$TMP/SHA256SUMS"
    curl -fsSL -o "$SUMS" "https://github.com/leondavi/simpipe/releases/download/v$VERSION/SHA256SUMS-packages"
fi

sum() { # file name -> its checksum
    s=$(awk -v f="$1" '$2 == f || $2 == "*" f { print $1; exit }' "$SUMS")
    [ -n "$s" ] || { echo "no checksum for $1 in $SUMS" >&2; exit 1; }
    printf '%s' "$s"
}

# Replace the version, and the checksum on each line marked with an asset tag.
set_sums() { # file, then tag=checksum pairs
    f=$1
    shift
    script="s/^\\(  *\\)version \"[^\"]*\"/\\1version \"$VERSION\"/"
    for pair in "$@"; do
        script="$script;/# ${pair%%=*}\$/s/sha256 \"[0-9a-f]*\"/sha256 \"${pair#*=}\"/"
    done
    sed "$script" "$f" > "$TMP/out"
    cat "$TMP/out" > "$f"
}

set_sums "$DIR/Formula/simpipe.rb" \
    "macos-universal=$(sum "simpipe-$VERSION-macos-universal.tar.gz")" \
    "linux-x86_64=$(sum "simpipe-$VERSION-linux-x86_64.tar.gz")" \
    "linux-aarch64=$(sum "simpipe-$VERSION-linux-aarch64.tar.gz")"
set_sums "$DIR/Casks/simpipe-app.rb" \
    "macos-dmg=$(sum "simpipe-$VERSION-macos-universal.dmg")"
grep -n 'version \|sha256 ' "$DIR/Formula/simpipe.rb" "$DIR/Casks/simpipe-app.rb"
