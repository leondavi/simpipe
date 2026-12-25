#!/bin/sh
# simpipe installer: macOS and Linux.
#
#   curl -fsSL https://github.com/leondavi/simpipe/releases/latest/download/install.sh | sh
#
# Downloads the latest release from GitHub and installs:
#   macOS          simpipe.app into /Applications (or ~/Applications), and the
#                  `simpipe` command into /usr/local/bin (or ~/.local/bin)
#   Debian/Ubuntu  the .deb package for this machine, with apt
#   other Linux    the portable tarball (Fedora, Arch, openSUSE, ...): into
#                  /usr/local when run as root (or with sudo), else ~/.local
#
# Settings (environment variables):
#   SIMPIPE_VERSION=0.1.4   install this version instead of the latest
#   SIMPIPE_APP_DIR=DIR     macOS: where to put simpipe.app
#   SIMPIPE_BIN_DIR=DIR     macOS: where to link the simpipe command
#   SIMPIPE_PREFIX=DIR      Linux: install the portable tarball into DIR
#                           (also on Debian/Ubuntu, instead of the .deb)
#   SIMPIPE_DOWNLOAD_BASE=URL  download from URL/v<version>/ instead of the
#                           GitHub releases (a mirror, or a local test server)
#
# Source: https://github.com/leondavi/simpipe/blob/master/scripts/install.sh
set -eu

REPO=leondavi/simpipe
BASE=${SIMPIPE_DOWNLOAD_BASE:-https://github.com/$REPO/releases/download}

say() { printf '%s\n' "$*"; }

# If directory $1 is not on PATH, print how to add it, for the startup file
# the user's login shell reads (nothing is edited).
path_hint() {
    case ":$PATH:" in *":$1:"*) return ;; esac
    say ""
    say "  $1 is not on your PATH. To run \`simpipe\` from any terminal:"
    case "${SHELL##*/}" in
        fish)
            say "    fish_add_path $1" ;;
        zsh)
            # Terminal on macOS starts login shells (~/.zprofile); Linux
            # terminals start interactive ones (~/.zshrc).
            rc="$HOME/.zshrc"; [ "$(uname -s)" = Darwin ] && rc="$HOME/.zprofile"
            say "    echo 'export PATH=\"$1:\$PATH\"' >> $rc && . $rc" ;;
        bash)
            # Linux terminals read ~/.bashrc; macOS login shells read
            # ~/.bash_profile, which hides ~/.profile when it exists.
            rc="$HOME/.bashrc"
            if [ "$(uname -s)" = Darwin ]; then
                rc="$HOME/.profile"; [ -f "$HOME/.bash_profile" ] && rc="$HOME/.bash_profile"
            fi
            say "    echo 'export PATH=\"$1:\$PATH\"' >> $rc && . $rc" ;;
        *)
            say "    echo 'export PATH=\"$1:\$PATH\"' >> ~/.profile    (then log out and in again)" ;;
    esac
}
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
    # The manual page and shell completions, linked next to the command in
    # /usr/local (where man, zsh, bash-completion and fish look by default).
    res="$app_dir/simpipe.app/Contents/Resources"
    # shellcheck disable=SC2016
    links='[ -f "$1/man/simpipe.1" ] || exit 0
        for pair in man/simpipe.1:man/man1/simpipe.1 completions/_simpipe:zsh/site-functions/_simpipe \
            completions/simpipe.bash:bash-completion/completions/simpipe \
            completions/simpipe.fish:fish/vendor_completions.d/simpipe.fish; do
            dest=/usr/local/share/${pair#*:}
            mkdir -p "${dest%/*}" && ln -sfn "$1/${pair%%:*}" "$dest"
        done'
    bin_dir=${SIMPIPE_BIN_DIR:-}
    if [ -n "$bin_dir" ]; then
        mkdir -p "$bin_dir"
        ln -sfn "$cli" "$bin_dir/simpipe"
    elif [ -d /usr/local/bin ] && [ -w /usr/local/bin ]; then
        bin_dir=/usr/local/bin
        ln -sfn "$cli" "$bin_dir/simpipe"
        sh -c "$links" sh "$res" 2>/dev/null || true
    elif command -v sudo >/dev/null 2>&1 && [ -r /dev/tty ]; then
        # /usr/local/bin is on every macOS PATH; it needs an administrator.
        step "Linking the simpipe command into /usr/local/bin (asks for your password)"
        # Read the password from the terminal: stdin is this script under `curl | sh`.
        # shellcheck disable=SC2024
        if sudo mkdir -p /usr/local/bin < /dev/tty && sudo ln -sfn "$cli" /usr/local/bin/simpipe < /dev/tty; then
            bin_dir=/usr/local/bin
            # shellcheck disable=SC2024
            sudo sh -c "$links" sh "$res" < /dev/tty 2>/dev/null || true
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
    path_hint "$bin_dir"
    say ""
    say "Try:  simpipe run coremark      (a bundled benchmark on a 4-wide out-of-order core)"
    say "      open -a simpipe            (the desktop app)"
}

# The portable Linux tarball, unpacked into a prefix (bin/, share/).
install_tarball() {
    need tar
    case $(uname -m) in
        x86_64|amd64) arch=x86_64 ;;
        aarch64|arm64) arch=aarch64 ;;
        *) die "no Linux build for $(uname -m) yet: build from source (https://leondavi.github.io/simpipe/guide/quick-start.html)" ;;
    esac
    prefix=${SIMPIPE_PREFIX:-}
    if [ -z "$prefix" ]; then
        if [ "$(id -u)" = 0 ]; then prefix=/usr/local; else prefix="$HOME/.local"; fi
    fi
    case $prefix in
        /*) ;;
        *) prefix="$(pwd)/$prefix" ;;
    esac
    name="simpipe-$VERSION-linux-$arch"
    fetch "$BASE/v$VERSION/$name.tar.gz" "$TMP/$name.tar.gz"
    mkdir -p "$TMP/unpack"
    tar -xzf "$TMP/$name.tar.gz" -C "$TMP/unpack" || die "cannot unpack $name.tar.gz"
    src="$TMP/unpack/$name"
    [ -x "$src/bin/simpipe" ] || die "the archive does not contain bin/simpipe"
    # Start menu entries cannot rely on PATH (~/.local/bin often is not on it
    # for the desktop session): point the entry at the installed program.
    desktop="$src/share/applications/simpipe.desktop"
    if [ -f "$desktop" ]; then
        sed "s|^Exec=simpipe-ui|Exec=$prefix/bin/simpipe-ui|" "$desktop" > "$TMP/simpipe.desktop"
        cat "$TMP/simpipe.desktop" > "$desktop"
    fi

    # As root only when the prefix is not ours to write.
    run=
    if ! mkdir -p "$prefix" 2>/dev/null || [ ! -w "$prefix" ]; then
        run=as_root
        step "Installing into $prefix (this asks for your password)"
    else
        step "Installing into $prefix"
    fi
    # Remove the examples of an earlier version, so deleted files do not linger.
    $run rm -rf "$prefix/share/simpipe/examples"
    $run mkdir -p "$prefix"
    # File by file into the existing folders: their permissions stay as they
    # are, and folders that are symbolic links stay links (on Arch Linux,
    # /usr/local/share/man links to ../man).
    # shellcheck disable=SC2016
    $run sh -c 'cd "$1" && find . -type d | while IFS= read -r d; do mkdir -p "$2/$d"; done \
        && find . ! -type d | while IFS= read -r f; do cp -P "$f" "$2/$f" || exit 1; done' sh "$src" "$prefix" \
        || die "cannot copy the files into $prefix"
    if command -v update-desktop-database >/dev/null 2>&1; then
        $run update-desktop-database -q "$prefix/share/applications" 2>/dev/null || true
    fi
    if command -v gtk-update-icon-cache >/dev/null 2>&1 && [ -f "$prefix/share/icons/hicolor/index.theme" ]; then
        $run gtk-update-icon-cache -q "$prefix/share/icons/hicolor" 2>/dev/null || true
    fi

    say ""
    step "simpipe $VERSION is installed"
    say "  Command:  $prefix/bin/simpipe    Desktop app: $prefix/bin/simpipe-ui (or simpipe in the application menu)"
    say "  Examples: $prefix/share/simpipe/examples"
    path_hint "$prefix/bin"
    say ""
    say "  The desktop app needs OpenGL (or Vulkan) and X11 or Wayland, as on any desktop system."
    say "  To uninstall:  cd $prefix && ${run:+sudo }rm -rf bin/simpipe bin/simpipe-ui share/simpipe share/doc/simpipe \\"
    say "      share/man/man1/simpipe.1.gz share/applications/simpipe.desktop share/icons/hicolor/*/apps/simpipe.* \\"
    say "      share/bash-completion/completions/simpipe share/zsh/site-functions/_simpipe share/fish/vendor_completions.d/simpipe.fish"
    say ""
    say "Try:  simpipe run coremark      (a bundled benchmark on a 4-wide out-of-order core)"
    say "      simpipe-ui                 (the desktop app)"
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
        # The .deb on Debian/Ubuntu (when root or sudo is available), else
        # the portable tarball.
        if [ -z "${SIMPIPE_PREFIX:-}" ] && command -v dpkg >/dev/null 2>&1 \
            && { [ "$(id -u)" = 0 ] || command -v sudo >/dev/null 2>&1; }; then
            install_debian
        else
            install_tarball
        fi
        ;;
    *) die "no installer for $(uname -s): build from source (https://leondavi.github.io/simpipe/guide/quick-start.html)" ;;
esac
