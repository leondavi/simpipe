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
# With Python mode (custom hardware components written in Python; optional,
# see https://leondavi.github.io/simpipe/guide/python-mode.html):
#
#   curl -fsSL .../install.sh | sh -s -- --with-python [--torch]
#   curl -fsSL .../install.sh | SIMPIPE_WITH_PYTHON=1 sh
#
# With OpenCL support (the compiler that opens OpenCL C kernels; optional,
# see https://leondavi.github.io/simpipe/guide/opencl.html#setup):
#
#   curl -fsSL .../install.sh | sh -s -- --with-opencl
#
# Options:
#   --with-python   after installing, set up Python mode: a private Python
#                   environment with NumPy and the simpipe package, made by
#                   `simpipe python enable` (needs Python 3.9+ and network)
#   --torch         with --with-python: also install PyTorch (CPU build)
#   --with-opencl   after installing, set up OpenCL support: a private Python
#                   environment with ziglang (an open-source clang with the
#                   SPIR-V backend, about 400 MB), made by `simpipe opencl
#                   enable` (needs Python 3.9+ and network)
#   --uninstall     remove simpipe and its Python and OpenCL environments
#                   (your saved architectures are kept)
#   -h, --help      print this help
#
# Settings (environment variables):
#   SIMPIPE_VERSION=0.1.4   install this version instead of the latest
#   SIMPIPE_APP_DIR=DIR     macOS: where to put (or, with --uninstall, find)
#                           simpipe.app
#   SIMPIPE_BIN_DIR=DIR     macOS: where to link the simpipe command
#   SIMPIPE_PREFIX=DIR      Linux: install the portable tarball into DIR
#                           (also on Debian/Ubuntu, instead of the .deb)
#   SIMPIPE_DOWNLOAD_BASE=URL  download from URL/v<version>/ instead of the
#                           GitHub releases (a mirror, or a local test server)
#   SIMPIPE_WITH_PYTHON=1   the same as --with-python
#   SIMPIPE_WITH_TORCH=1    the same as --torch
#   SIMPIPE_WITH_OPENCL=1   the same as --with-opencl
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
# Run a command as root: directly, or with sudo. Defined before any step that
# uses it (the uninstaller runs before the install functions are defined).
as_root() {
    if [ "$(id -u)" = 0 ]; then
        "$@"
    elif command -v sudo >/dev/null 2>&1; then
        sudo "$@"
    else
        die "this step needs root: run as root, or install sudo"
    fi
}

# --- Options.
WITH_PYTHON=${SIMPIPE_WITH_PYTHON:-0}
WITH_TORCH=${SIMPIPE_WITH_TORCH:-0}
WITH_OPENCL=${SIMPIPE_WITH_OPENCL:-0}
UNINSTALL=0
while [ $# -gt 0 ]; do
    case $1 in
        --with-python) WITH_PYTHON=1 ;;
        --torch) WITH_TORCH=1 ;;
        --with-opencl) WITH_OPENCL=1 ;;
        --uninstall) UNINSTALL=1 ;;
        -h|--help)
            # The comment block at the top of this file.
            if case $0 in *install.sh) [ -f "$0" ] ;; *) false ;; esac; then
                sed -n '2,/^# Source:/s/^# \{0,1\}//p' "$0"
            else
                say "usage: install.sh [--with-python [--torch]] [--with-opencl] [--uninstall]"
                say "See https://github.com/leondavi/simpipe/blob/master/scripts/install.sh"
            fi
            exit 0 ;;
        *) die "unknown option: $1 (try --help)" ;;
    esac
    shift
done
case $WITH_PYTHON in 1|yes|true) WITH_PYTHON=1 ;; *) WITH_PYTHON=0 ;; esac
case $WITH_TORCH in 1|yes|true) WITH_TORCH=1; WITH_PYTHON=1 ;; *) WITH_TORCH=0 ;; esac
case $WITH_OPENCL in 1|yes|true) WITH_OPENCL=1 ;; *) WITH_OPENCL=0 ;; esac

# The `simpipe` command this script installed (set by the install_* functions).
INSTALLED_CLI=

# Where Python mode keeps its environments and state (as `simpipe python`
# does): SIMPIPE_HOME when set, else the per-user data folder.
simpipe_home() {
    if [ -n "${SIMPIPE_HOME:-}" ]; then
        printf '%s\n' "$SIMPIPE_HOME"
    elif [ "$(uname -s)" = Darwin ]; then
        printf '%s\n' "$HOME/Library/Application Support/simpipe"
    else
        printf '%s\n' "${XDG_DATA_HOME:-$HOME/.local/share}/simpipe"
    fi
}

# Run the installed simpipe as the user who asked for the install: under
# `sudo sh install.sh`, Python mode belongs in that user's home, not root's.
# stdin is /dev/null: under `curl | sh` it is the rest of this script.
as_user() {
    if [ "$(id -u)" = 0 ] && [ -n "${SUDO_USER:-}" ] && [ "$SUDO_USER" != root ]; then
        # sudo resets the environment: pass SIMPIPE_HOME on when it is set.
        if [ -n "${SIMPIPE_HOME:-}" ]; then
            sudo -u "$SUDO_USER" -H env SIMPIPE_HOME="$SIMPIPE_HOME" "$@" < /dev/null
        else
            sudo -u "$SUDO_USER" -H "$@" < /dev/null
        fi
    else
        "$@" < /dev/null
    fi
}

# Set up Python mode with the installed simpipe. Passing --with-python is the
# consent, hence --yes. A failure (no suitable Python, no network) leaves the
# base install as it is.
enable_python() {
    say ""
    if [ -z "$INSTALLED_CLI" ] || [ ! -x "$INSTALLED_CLI" ]; then
        INSTALLED_CLI=$(command -v simpipe 2>/dev/null || true)
    fi
    if [ -z "$INSTALLED_CLI" ]; then
        say "  Python mode was not set up: the simpipe command was not found."
        say "  Run \`simpipe python enable\` later to set it up."
        return 0
    fi
    step "Setting up Python mode (simpipe python enable)"
    if [ "$WITH_TORCH" = 1 ]; then
        set -- python enable --yes --torch
    else
        set -- python enable --yes
    fi
    if as_user "$INSTALLED_CLI" "$@"; then
        say ""
        say "  Python mode is on: architectures with hardware components written in"
        say "  Python run from the command line and the desktop app."
    else
        rc=$?
        say ""
        say "  Python mode was not set up (\`simpipe python enable\` exited with status $rc)."
        say "  simpipe itself is installed and works. To try again later:"
        say "    simpipe python enable"
    fi
}

# Set up OpenCL support with the installed simpipe. Passing --with-opencl is
# the consent, hence --yes. A failure leaves the base install as it is.
enable_opencl() {
    say ""
    if [ -z "$INSTALLED_CLI" ] || [ ! -x "$INSTALLED_CLI" ]; then
        INSTALLED_CLI=$(command -v simpipe 2>/dev/null || true)
    fi
    if [ -z "$INSTALLED_CLI" ]; then
        say "  OpenCL support was not set up: the simpipe command was not found."
        say "  Run \`simpipe opencl enable\` later to set it up."
        return 0
    fi
    step "Setting up OpenCL support (simpipe opencl enable)"
    if as_user "$INSTALLED_CLI" opencl enable --yes; then
        say ""
        say "  OpenCL support is on: OpenCL C kernels (.cl) open from the command line,"
        say "  Python and the desktop app."
    else
        rc=$?
        say ""
        say "  OpenCL support was not set up (\`simpipe opencl enable\` exited with status $rc)."
        say "  simpipe itself is installed and works. To try again later:"
        say "    simpipe opencl enable"
    fi
}

# Remove OpenCL support's environment and state.
remove_opencl() {
    cli=$(command -v simpipe 2>/dev/null || true)
    if [ -n "$cli" ]; then
        as_user "$cli" opencl disable --remove --yes >/dev/null 2>&1 || true
    fi
    home=$(simpipe_home)
    if [ -d "$home/opencl" ] || [ -f "$home/opencl-state.json" ]; then
        step "Removing the OpenCL environment in $home/opencl"
        rm -rf "$home/opencl" "$home/opencl-state.json"
    fi
}

# Remove Python mode's environments and state; keep the user's architectures.
remove_python() {
    cli=$(command -v simpipe 2>/dev/null || true)
    if [ -n "$cli" ]; then
        as_user "$cli" python disable --remove --yes >/dev/null 2>&1 || true
    fi
    home=$(simpipe_home)
    if [ -d "$home/python" ] || [ -f "$home/python-state.json" ]; then
        step "Removing the Python environment in $home/python"
        rm -rf "$home/python" "$home/python-state.json"
    fi
    if [ -d "$home/architectures" ]; then
        say "  Your saved architectures are kept in $home/architectures"
    fi
}

# Remove one installed file or link, as root when its folder is not ours.
remove_path() {
    [ -e "$1" ] || [ -L "$1" ] || return 0
    if [ -w "$(dirname "$1")" ]; then rm -rf "$1"; else as_root rm -rf "$1"; fi
}

uninstall() {
    remove_opencl
    remove_python
    case $(uname -s) in
        Darwin)
            if [ -n "${SIMPIPE_APP_DIR:-}" ]; then
                set -- "$SIMPIPE_APP_DIR"
            else
                set -- /Applications "$HOME/Applications"
            fi
            found=
            for d in "$@"; do
                [ -d "$d/simpipe.app" ] || continue
                app="$d/simpipe.app"
                # The links the installer made point into this simpipe.app.
                for l in "${SIMPIPE_BIN_DIR:-/usr/local/bin}/simpipe" /usr/local/bin/simpipe "$HOME/.local/bin/simpipe" \
                    /usr/local/share/man/man1/simpipe.1 /usr/local/share/zsh/site-functions/_simpipe \
                    /usr/local/share/bash-completion/completions/simpipe \
                    /usr/local/share/fish/vendor_completions.d/simpipe.fish; do
                    if [ -L "$l" ]; then
                        case $(readlink "$l") in "$app"/*) remove_path "$l" ;; esac
                    fi
                done
                step "Removing $app"
                remove_path "$app"
                found=1
            done
            [ -n "$found" ] || die "simpipe.app was not found (set SIMPIPE_APP_DIR to its folder)"
            ;;
        Linux)
            if command -v dpkg >/dev/null 2>&1 && dpkg -s simpipe >/dev/null 2>&1 && [ -z "${SIMPIPE_PREFIX:-}" ]; then
                step "Removing the simpipe package"
                as_root dpkg -r simpipe
            else
                prefix=${SIMPIPE_PREFIX:-}
                if [ -z "$prefix" ]; then
                    if [ "$(id -u)" = 0 ]; then prefix=/usr/local; else prefix="$HOME/.local"; fi
                fi
                [ -x "$prefix/bin/simpipe" ] || die "no simpipe install found in $prefix (set SIMPIPE_PREFIX)"
                step "Removing simpipe from $prefix"
                for f in bin/simpipe bin/simpipe-ui share/simpipe share/doc/simpipe share/man/man1/simpipe.1.gz \
                    share/applications/simpipe.desktop share/bash-completion/completions/simpipe \
                    share/zsh/site-functions/_simpipe share/fish/vendor_completions.d/simpipe.fish; do
                    remove_path "$prefix/$f"
                done
                for f in "$prefix"/share/icons/hicolor/*/apps/simpipe.*; do remove_path "$f"; done
            fi
            ;;
        *) die "no uninstaller for $(uname -s)" ;;
    esac
    step "simpipe is uninstalled"
}

if [ "$UNINSTALL" = 1 ]; then
    uninstall
    exit 0
fi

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
# An interrupt stops the install (a trapped signal alone would let the
# script go on with the next step after the cleanup).
trap cleanup EXIT
trap 'cleanup; trap - EXIT; say ""; say "simpipe: installation interrupted"; exit 130' INT
trap 'cleanup; trap - EXIT; exit 143' TERM HUP

fetch() { # url file
    step "Downloading $(basename "$2")"
    curl -fL --progress-bar -o "$2" "$1" || die "download failed: $1"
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
    INSTALLED_CLI=$cli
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
    INSTALLED_CLI="$prefix/bin/simpipe"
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
    INSTALLED_CLI=$(command -v simpipe 2>/dev/null || printf '%s' /usr/bin/simpipe)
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

if [ "$WITH_PYTHON" = 1 ]; then
    enable_python
fi
if [ "$WITH_OPENCL" = 1 ]; then
    enable_opencl
fi
