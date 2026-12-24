#!/bin/sh
# simpipe installer: macOS and Debian/Ubuntu.
#
#   curl -fsSL https://leondavi.github.io/simpipe/install.sh | sh
#
# Downloads the latest release from GitHub and installs:
#   macOS          simpipe.app into /Applications (or ~/Applications), and the
#                  `simpipe` command into /usr/local/bin (or ~/.local/bin)
#   Debian/Ubuntu  the .deb package for this machine, with apt
#
# Settings (environment variables):
#   SIMPIPE_VERSION=0.1.3   install this version instead of the latest
#   SIMPIPE_APP_DIR=DIR     macOS: where to put simpipe.app
#   SIMPIPE_BIN_DIR=DIR     macOS: where to link the simpipe command
#
# Source: https://github.com/leondavi/simpipe/blob/master/docs/install.sh
set -eu

REPO=leondavi/simpipe
BASE=${SIMPIPE_DOWNLOAD_BASE:-https://github.com/$REPO/releases/download}

say() { printf '%s\n' "$*"; }
step() { printf '\033[1;34m==>\033[0m %s\n' "$*"; }
die() { printf '\033[1;31merror:\033[0m %s\n' "$*" >&2; exit 1; }
need() { command -v "$1" >/dev/null 2>&1 || die "this installer needs \`$1\`"; }

need curl
need uname

# --- Which version.
VERSION=${SIMPIPE_VERSION:-}
if [ -z "$VERSION" ]; then
    # The latest release page redirects to .../releases/tag/vX.Y.Z.
    url=$(curl -fsSLI -o /dev/null -w '%{url_effective}' "https://github.com/$REPO/releases/latest") \
        || die "cannot reach GitHub to find the latest release"
    VERSION=${url##*/v}
    case $VERSION in
        [0-9]*.[0-9]*) ;;
        *) die "cannot find the latest release (got \`$url\`)" ;;
    esac
fi
VERSION=${VERSION#v}

TMP=$(mktemp -d 2>/dev/null || mktemp -d -t simpipe)
cleanup() {
    if [ -n "${MOUNT:-}" ]; then hdiutil detach -quiet "$MOUNT" 2>/dev/null || true; fi
    rm -rf "$TMP"
}
trap cleanup EXIT INT TERM

fetch() { # url file
    step "Downloading $(basename "$2")"
    curl -fL --progress-bar -o "$2" "$1" || die "download failed: $1"
}

# Run a command as root: directly, or with sudo.
as_root() {
    if [ "$(id -u)" = 0 ]; then
        "$@"
    elif command -v sudo >/dev/null 2>&1; then
        sudo "$@"
    else
        die "this step needs root: run as root, or install sudo"
    fi
}

install_macos() {
    need hdiutil
    file="simpipe-$VERSION-macos-universal.dmg"
    fetch "$BASE/v$VERSION/$file" "$TMP/$file"

    step "Installing simpipe.app"
    MOUNT=$(hdiutil attach -nobrowse -readonly -noverify "$TMP/$file" 2>/dev/null | awk -F '\t' '/\/Volumes\//{print $NF; exit}')
    [ -d "$MOUNT/simpipe.app" ] || die "the disk image does not contain simpipe.app"
    app_dir=${SIMPIPE_APP_DIR:-}
    if [ -z "$app_dir" ]; then
        if [ -w /Applications ]; then app_dir=/Applications; else app_dir="$HOME/Applications"; fi
    fi
    mkdir -p "$app_dir"
    rm -rf "$app_dir/simpipe.app"
    ditto "$MOUNT/simpipe.app" "$app_dir/simpipe.app"
    hdiutil detach -quiet "$MOUNT" || true
    MOUNT=
    # Downloaded with curl, so there is no quarantine flag; clear it anyway
    # in case the file came through a browser cache or proxy.
    xattr -dr com.apple.quarantine "$app_dir/simpipe.app" 2>/dev/null || true

    cli="$app_dir/simpipe.app/Contents/MacOS/simpipe"
    bin_dir=${SIMPIPE_BIN_DIR:-}
    if [ -n "$bin_dir" ]; then
        mkdir -p "$bin_dir"
        ln -sfn "$cli" "$bin_dir/simpipe"
    elif [ -d /usr/local/bin ] && [ -w /usr/local/bin ]; then
        bin_dir=/usr/local/bin
        ln -sfn "$cli" "$bin_dir/simpipe"
    elif command -v sudo >/dev/null 2>&1 && [ -r /dev/tty ]; then
        # /usr/local/bin is on every macOS PATH; it needs an administrator.
        step "Linking the simpipe command into /usr/local/bin (asks for your password)"
        # Read the password from the terminal: stdin is this script under `curl | sh`.
        # shellcheck disable=SC2024
        if sudo mkdir -p /usr/local/bin < /dev/tty && sudo ln -sfn "$cli" /usr/local/bin/simpipe < /dev/tty; then
            bin_dir=/usr/local/bin
        fi
    fi
    if [ -z "$bin_dir" ]; then
        bin_dir="$HOME/.local/bin"
        mkdir -p "$bin_dir"
        ln -sfn "$cli" "$bin_dir/simpipe"
    fi

    say ""
    step "simpipe $VERSION is installed"
    say "  App:      $app_dir/simpipe.app  (open it from Launchpad or Spotlight)"
    say "  Command:  $bin_dir/simpipe"
    say "  Examples: $app_dir/simpipe.app/Contents/Resources/examples"
    case ":$PATH:" in
        *":$bin_dir:"*) ;;
        *) say ""; say "  Add $bin_dir to your PATH to run \`simpipe\`:"
           say "    echo 'export PATH=\"$bin_dir:\$PATH\"' >> ~/.zprofile && . ~/.zprofile" ;;
    esac
    say ""
    say "Try:  simpipe run coremark      (a bundled benchmark on a 4-wide out-of-order core)"
    say "      open -a simpipe            (the desktop app)"
}

install_debian() {
    need dpkg
    arch=$(dpkg --print-architecture)
    case $arch in
        amd64|arm64) ;;
        *) die "no package for $arch yet: build from source (https://leondavi.github.io/simpipe/guide/quick-start.html)" ;;
    esac
    file="simpipe_${VERSION}-1_${arch}.deb"
    fetch "$BASE/v$VERSION/$file" "$TMP/$file"
    step "Installing $file (this asks for your password if needed)"
    chmod 0644 "$TMP/$file"
    chmod 0755 "$TMP"
    if command -v apt-get >/dev/null 2>&1; then
        as_root apt-get install -y "$TMP/$file"
    else
        as_root dpkg -i "$TMP/$file"
    fi
    say ""
    step "simpipe $VERSION is installed"
    say "  Command:  simpipe    Desktop app: simpipe-ui (or simpipe in the application menu)"
    say "  Examples: /usr/share/simpipe/examples"
    say ""
    say "Try:  simpipe run coremark      (a bundled benchmark on a 4-wide out-of-order core)"
    say "      simpipe-ui                 (the desktop app)"
}

case $(uname -s) in
    Darwin) install_macos ;;
    Linux)
        if command -v dpkg >/dev/null 2>&1; then
            install_debian
        else
            die "packages exist for Debian and Ubuntu; on other Linux systems, build from source (https://leondavi.github.io/simpipe/guide/quick-start.html)"
        fi
        ;;
    *) die "no installer for $(uname -s): build from source (https://leondavi.github.io/simpipe/guide/quick-start.html)" ;;
esac
