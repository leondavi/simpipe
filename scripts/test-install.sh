#!/bin/sh
# Offline checks of scripts/install.sh --uninstall in the cases that need
# root: a .deb install, a macOS folder the user cannot write, and sudo's
# hand-over to the invoking user. uname, id, dpkg, sudo and simpipe are
# stubs that only record their arguments; nothing is installed or removed
# outside a temporary folder.
#
#   sh scripts/test-install.sh      (SH=dash: run install.sh with dash)
set -eu

here=$(cd "$(dirname "$0")" && pwd)
script="$here/install.sh"
TMP=$(mktemp -d 2>/dev/null || mktemp -d -t simpipe-test)
trap 'chmod -R u+w "$TMP" 2>/dev/null; rm -rf "$TMP"' EXIT
fails=0

stubs="$TMP/stubs"
mkdir -p "$stubs"
LOG="$TMP/log"
export LOG
# shellcheck disable=SC2016
{
    printf '#!/bin/sh\nprintf "%%s\\n" "$STUB_UNAME"\n' > "$stubs/uname"
    printf '#!/bin/sh\nprintf "%%s\\n" "$STUB_UID"\n' > "$stubs/id"
    printf '#!/bin/sh\ncase $1 in -s) exit 0 ;; esac\nprintf "dpkg %%s\\n" "$*" >> "$LOG"\n' > "$stubs/dpkg"
    printf '#!/bin/sh\nprintf "sudo %%s\\n" "$*" >> "$LOG"\n' > "$stubs/sudo"
    printf '#!/bin/sh\nprintf "simpipe %%s\\n" "$*" >> "$LOG"\n' > "$stubs/simpipe"
}
chmod +x "$stubs"/*

# run NAME ENV... : run the uninstaller with the stubs first on PATH.
run() {
    name=$1; shift
    : > "$LOG"
    rc=0
    env PATH="$stubs:/usr/bin:/bin" SIMPIPE_HOME="$TMP/home" "$@" \
        "${SH:-sh}" "$script" --uninstall > "$TMP/out" 2>&1 || rc=$?
    if [ "$rc" != 0 ]; then
        printf 'FAIL %s: exit status %s\n' "$name" "$rc"
        sed 's/^/    /' "$TMP/out"
        fails=$((fails + 1))
        return 1
    fi
}

# expect NAME LINE : the stubs recorded LINE.
expect() {
    if grep -qxF "$2" "$LOG"; then
        printf 'ok   %s\n' "$1"
    else
        printf 'FAIL %s: expected "%s", recorded:\n' "$1" "$2"
        sed 's/^/    /' "$LOG"
        fails=$((fails + 1))
    fi
}

# A .deb install, as a user: dpkg -r through sudo.
if run deb STUB_UNAME=Linux STUB_UID=1000; then
    expect "deb, as a user" "sudo dpkg -r simpipe"
fi

# A .deb install under sudo: dpkg directly, and Python mode removed as the
# invoking user, with SIMPIPE_HOME kept.
if run deb-root STUB_UNAME=Linux STUB_UID=0 SUDO_USER=alice; then
    expect "deb, as root" "dpkg -r simpipe"
    expect "sudo keeps SIMPIPE_HOME" \
        "sudo -u alice -H env SIMPIPE_HOME=$TMP/home $stubs/simpipe python disable --remove --yes"
fi

# macOS, simpipe.app in a folder the user cannot write: removed through sudo.
# (Root can write anywhere, so the case means nothing when run as root.)
if [ "$(/usr/bin/id -u)" != 0 ]; then
    mkdir -p "$TMP/apps/simpipe.app"
    chmod a-w "$TMP/apps"
    if run macos STUB_UNAME=Darwin STUB_UID=501 SIMPIPE_APP_DIR="$TMP/apps" SIMPIPE_BIN_DIR="$TMP/bin"; then
        expect "macOS, folder not writable" "sudo rm -rf $TMP/apps/simpipe.app"
    fi
fi

if [ "$fails" != 0 ]; then
    printf '%s check(s) failed\n' "$fails"
    exit 1
fi
printf 'all install.sh checks passed\n'
