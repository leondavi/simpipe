#!/bin/sh
# Write the files every simpipe package ships next to the binaries:
#
#   OUT/completions/simpipe.bash   bash completion
#   OUT/completions/_simpipe       zsh completion
#   OUT/completions/simpipe.fish   fish completion
#   OUT/completions/_simpipe.ps1   PowerShell completion
#   OUT/man/simpipe.1              manual page (roff)
#   OUT/THIRD-PARTY-LICENSES.txt   license notices of the Rust crates in the
#                                  CLI and the desktop app
#
# The completions and the manual page come from the freshly built CLI
# (`simpipe completions <shell>`, `simpipe manpage`), so they always match it.
#
# Usage: packaging/extras.sh SIMPIPE_BINARY OUT [TARGET_TRIPLE]
# TARGET_TRIPLE selects the platform the license notices are for (default:
# the host). The binary must run on the build machine.
set -eu

ROOT=$(cd "$(dirname "$0")/.." && pwd)
BIN=$1
OUT=$2
TARGET=${3:-$(rustc -vV | sed -n 's/^host: //p')}

mkdir -p "$OUT/completions" "$OUT/man"
"$BIN" completions bash > "$OUT/completions/simpipe.bash"
"$BIN" completions zsh > "$OUT/completions/_simpipe"
"$BIN" completions fish > "$OUT/completions/simpipe.fish"
"$BIN" completions powershell > "$OUT/completions/_simpipe.ps1"
"$BIN" manpage > "$OUT/man/simpipe.1"
for f in "$OUT"/completions/* "$OUT/man/simpipe.1"; do
    [ -s "$f" ] || { echo "extras: $f is empty" >&2; exit 1; }
done

PYTHON=$(command -v python3 || command -v python) || { echo "extras: needs python3" >&2; exit 1; }
"$PYTHON" "$ROOT/scripts/third_party_licenses.py" -p simpipe-cli -p simpipe-ui --target "$TARGET" \
    -o "$OUT/THIRD-PARTY-LICENSES.txt"
