# Sourced by the build scripts of the executables committed in examples/bin.
# They are built with zig 0.17.1 (clang 22.1.8), pinned in
# requirements-build.txt, so a rebuild reproduces the committed files byte for
# byte. $CC is `zig cc` unless set; a $CC of the form "<zig command> cc" (such
# as "python3 -m ziglang cc") is checked with "<zig command> version".
# SIMPIPE_ANY_CC=1 skips the check, to build with another compiler (the
# executables then differ from the committed ones).
# shellcheck shell=sh disable=SC2086
SIMPIPE_ZIG_VERSION=0.17.1
CC="${CC:-zig cc}"
if [ -z "${SIMPIPE_ANY_CC:-}" ]; then
    case $CC in
        *" cc") zig_have=$(${CC% cc} version 2>/dev/null || true) ;;
        *) zig_have="" ;;
    esac
    if [ "$zig_have" != "$SIMPIPE_ZIG_VERSION" ]; then
        echo "error: the executables in examples/bin are built with zig $SIMPIPE_ZIG_VERSION;" >&2
        if [ -n "$zig_have" ]; then
            echo "  CC=\"$CC\" is zig $zig_have." >&2
        else
            echo "  CC=\"$CC\" is not a zig compiler that reports its version." >&2
        fi
        echo "  python3 -m pip install -r examples/requirements-build.txt" >&2
        echo "  CC=\"python3 -m ziglang cc\" $0" >&2
        echo "  (SIMPIPE_ANY_CC=1 builds with \$CC anyway; the results then differ from the committed files)" >&2
        exit 2
    fi
fi
