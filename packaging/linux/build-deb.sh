#!/bin/sh
# Build the Debian/Ubuntu package for simpipe on a Debian-based system:
#
#   dist/simpipe_<version>-1_<arch>.deb
#
# It installs the `simpipe` CLI and the `simpipe-ui` desktop app into
# /usr/bin, the examples into /usr/share/simpipe/examples, and a desktop
# entry with icons, so the app appears in the application menu, the manual
# page, shell completions (bash, zsh, fish) and the license notices of the
# Rust crates the programs are built from.
#
# Usage: packaging/linux/build-deb.sh   (from anywhere in the checkout)
# Needs: cargo, python3, dpkg-dev, pkg-config, libxkbcommon-dev (build only).
# To build for other systems from any machine with Docker, use
# packaging/linux/docker-build.sh, which runs this in an Ubuntu 22.04
# container so the package also installs on older releases.
set -eu

ROOT=$(cd "$(dirname "$0")/../.." && pwd)
cd "$ROOT"
VERSION=$(sed -n 's/^version = "\(.*\)"/\1/p' Cargo.toml | head -1)
ARCH=$(dpkg --print-architecture)
TARGET_DIR=${CARGO_TARGET_DIR:-$ROOT/target}
OUT="$ROOT/dist"
WORK="$TARGET_DIR/package-deb"
PKG="$WORK/simpipe_${VERSION}-1_${ARCH}"

echo "simpipe $VERSION ($ARCH): building"
cargo build --release --locked -p simpipe-cli -p simpipe-ui

rm -rf "$WORK"
mkdir -p "$PKG/DEBIAN" "$PKG/usr/bin" "$PKG/usr/share/simpipe" "$PKG/usr/share/applications" \
    "$PKG/usr/share/doc/simpipe" "$OUT"
install -m 0755 -s "$TARGET_DIR/release/simpipe" "$TARGET_DIR/release/simpipe-ui" "$PKG/usr/bin/"

# The examples (bundled benchmarks, assembly, kernels, configs) as committed.
if git rev-parse --git-dir >/dev/null 2>&1; then
    git archive HEAD examples | tar -x -C "$PKG/usr/share/simpipe"
else
    cp -R examples "$PKG/usr/share/simpipe/"
fi
find "$PKG/usr/share/simpipe" -type d -exec chmod 0755 {} +
find "$PKG/usr/share/simpipe" -type f -exec chmod 0644 {} +
# Prebuilt guest programs stay executable (simpipe runs them, the host never does).
find "$PKG/usr/share/simpipe/examples/bin" -type f -exec chmod 0755 {} +

install -m 0644 packaging/linux/simpipe.desktop "$PKG/usr/share/applications/simpipe.desktop"
for s in 48 128 256 512; do
    install -D -m 0644 "packaging/assets/simpipe-$s.png" "$PKG/usr/share/icons/hicolor/${s}x${s}/apps/simpipe.png"
done
install -D -m 0644 packaging/assets/simpipe.svg "$PKG/usr/share/icons/hicolor/scalable/apps/simpipe.svg"

# Completions, manual page and license notices, from the binary just built.
packaging/extras.sh "$TARGET_DIR/release/simpipe" "$WORK/extras"
install -D -m 0644 "$WORK/extras/completions/simpipe.bash" "$PKG/usr/share/bash-completion/completions/simpipe"
install -D -m 0644 "$WORK/extras/completions/_simpipe" "$PKG/usr/share/zsh/vendor-completions/_simpipe"
install -D -m 0644 "$WORK/extras/completions/simpipe.fish" "$PKG/usr/share/fish/vendor_completions.d/simpipe.fish"
mkdir -p "$PKG/usr/share/man/man1"
gzip -9n -c "$WORK/extras/man/simpipe.1" > "$PKG/usr/share/man/man1/simpipe.1.gz"
chmod 0644 "$PKG/usr/share/man/man1/simpipe.1.gz"

install -m 0644 README.md "$PKG/usr/share/doc/simpipe/README.md"
gzip -9n -c "$WORK/extras/THIRD-PARTY-LICENSES.txt" > "$PKG/usr/share/doc/simpipe/THIRD-PARTY-LICENSES.txt.gz"
chmod 0644 "$PKG/usr/share/doc/simpipe/THIRD-PARTY-LICENSES.txt.gz"
gzip -9n -c CHANGELOG.md > "$PKG/usr/share/doc/simpipe/changelog.gz"
chmod 0644 "$PKG/usr/share/doc/simpipe/changelog.gz"
cat > "$PKG/usr/share/doc/simpipe/copyright" <<EOF
Format: https://www.debian.org/doc/packaging-manuals/copyright-format/1.0/
Upstream-Name: simpipe
Upstream-Contact: David Leon
Source: https://github.com/leondavi/simpipe

Files: *
Copyright: 2026 David Leon
License: GPL-3.0-or-later
 On Debian systems, the full text of the GNU General Public License version 3
 can be found in /usr/share/common-licenses/GPL-3.

Files: usr/share/simpipe/examples/third_party/* usr/share/simpipe/examples/bin/*
Copyright: their respective authors
License: various
 The bundled benchmarks (CoreMark, Dhrystone, Embench, the Benchmarks Game
 and MachSuite programs) and the C library and runtime statically linked
 into the executables (musl libc and the Zig compiler runtime, MIT) keep
 their own licenses; see
 /usr/share/simpipe/examples/third_party/README.md and the license files
 under /usr/share/simpipe/examples/third_party/.

Files: usr/share/simpipe/examples/gpu/thirdparty/*
Copyright: their respective authors
License: various
 The GPU benchmark kernels from Rodinia (BSD-style Rodinia license), SHOC
 (BSD-3-Clause), Parboil (University of Illinois/NCSA Open Source License)
 and the Khronos OpenCL SDK (Apache-2.0) keep their own licenses; see
 /usr/share/simpipe/examples/gpu/thirdparty/README.md and the license file
 in each suite's directory there.

Files: usr/bin/*
Copyright: their respective authors
License: various
 The programs are built from open-source Rust crates (MIT, Apache-2.0 and
 other permissive licenses). Their license texts are in
 /usr/share/doc/simpipe/THIRD-PARTY-LICENSES.txt.gz.
EOF

# Shared-library dependencies of the binaries, plus what the GUI loads at
# run time: Vulkan or OpenGL/EGL for drawing, the X11 or Wayland client
# libraries, and a desktop portal (or zenity) for the file dialogs.
mkdir -p "$WORK/shlibs/debian"
printf 'Source: simpipe\n\nPackage: simpipe\nArchitecture: any\n' > "$WORK/shlibs/debian/control"
SHLIBS=$(cd "$WORK/shlibs" && dpkg-shlibdeps -O "$PKG/usr/bin/simpipe" "$PKG/usr/bin/simpipe-ui" \
    | sed -n 's/^shlibs:Depends=//p')
if [ -z "$SHLIBS" ]; then
    echo "dpkg-shlibdeps found no dependencies; is dpkg-dev installed?" >&2
    exit 1
fi
SIZE=$(du -sk --exclude=DEBIAN "$PKG" | cut -f1)

cat > "$PKG/DEBIAN/control" <<EOF
Package: simpipe
Version: ${VERSION}-1
Architecture: $ARCH
Maintainer: David Leon <leondavi@users.noreply.github.com>
Installed-Size: $SIZE
Depends: $SHLIBS, libgl1, libegl1, libxkbcommon0
Recommends: libxkbcommon-x11-0, libx11-xcb1, libxcursor1, libxi6, libxrandr2, libwayland-client0, libwayland-cursor0, libwayland-egl1, libvulkan1, xdg-desktop-portal-gtk | xdg-desktop-portal-backend | zenity
Suggests: python3
Section: science
Priority: optional
Homepage: https://leondavi.github.io/simpipe/
Description: cycle-level CPU and GPU micro-architecture simulator
 simpipe runs unmodified, statically linked RISC-V and x86-64 Linux programs
 on configurable in-order and out-of-order cores with caches, prefetchers,
 modern branch predictors and a DRAM controller, and runs kernels on an open
 SIMT GPU programmed in a small assembly language or in OpenCL C.
 .
 This package contains the simpipe command line tool, the simpipe-ui desktop
 app with its live pipeline and architecture views, and the bundled
 benchmarks and examples in /usr/share/simpipe/examples.
EOF

DEB="$OUT/simpipe_${VERSION}-1_${ARCH}.deb"
dpkg-deb --root-owner-group -Zxz --build "$PKG" "$DEB" >/dev/null
echo "built:"
du -h "$DEB" | sed 's/^/  /'
