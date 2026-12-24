#!/bin/sh
# Build the macOS installers for simpipe:
#
#   dist/simpipe-<version>-macos-universal.dmg   drag-to-Applications disk image
#   dist/simpipe-<version>-macos-universal.pkg   installer: the app and the CLI
#
# Both hold one universal (Apple silicon + Intel) build of the GUI app
# simpipe.app, with the `simpipe` CLI and the examples inside the bundle.
# The .pkg also links the CLI into /usr/local/bin.
#
# Usage: packaging/macos/build.sh            (from anywhere in the checkout)
# Needs: Xcode command line tools, rustup targets aarch64-apple-darwin and
# x86_64-apple-darwin (`rustup target add ...`).
#
# Signing: by default the app is signed ad hoc and the .pkg is unsigned, so
# Gatekeeper asks users to approve them once. SIMPIPE_SIGN_ID (a "Developer ID
# Application" identity) signs the app with a secure timestamp, and
# SIMPIPE_INSTALLER_ID (a "Developer ID Installer" identity) signs the .pkg;
# notarize the results with `xcrun notarytool` before distributing them.
set -eu

ROOT=$(cd "$(dirname "$0")/../.." && pwd)
cd "$ROOT"
VERSION=$(sed -n 's/^version = "\(.*\)"/\1/p' Cargo.toml | head -1)
OUT="$ROOT/dist"
TARGET_DIR=${CARGO_TARGET_DIR:-$ROOT/target}
WORK="$TARGET_DIR/package-macos"
APP="$WORK/root/simpipe.app"
SIGN_ID=${SIMPIPE_SIGN_ID:--}
INSTALLER_ID=${SIMPIPE_INSTALLER_ID:-}
if [ "$SIGN_ID" = "-" ]; then TIMESTAMP=--timestamp=none; else TIMESTAMP=--timestamp; fi
BUNDLE_ID=io.github.leondavi.simpipe

echo "simpipe $VERSION: building universal binaries"
for t in aarch64-apple-darwin x86_64-apple-darwin; do
    MACOSX_DEPLOYMENT_TARGET=11.0 cargo build --release --locked -p simpipe-cli -p simpipe-ui --target "$t"
done

rm -rf "$WORK"
mkdir -p "$APP/Contents/MacOS" "$APP/Contents/Resources" "$OUT"
for b in simpipe simpipe-ui; do
    lipo -create -output "$APP/Contents/MacOS/$b" \
        "$TARGET_DIR/aarch64-apple-darwin/release/$b" "$TARGET_DIR/x86_64-apple-darwin/release/$b"
done
cp packaging/assets/simpipe.icns "$APP/Contents/Resources/simpipe.icns"
# The examples (bundled benchmarks, assembly, kernels, configs) as committed.
git archive HEAD examples | tar -x -C "$APP/Contents/Resources"
cp README.md LICENSE CHANGELOG.md "$APP/Contents/Resources/"

cat > "$APP/Contents/Info.plist" <<EOF
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
  <key>CFBundleName</key><string>simpipe</string>
  <key>CFBundleDisplayName</key><string>simpipe</string>
  <key>CFBundleIdentifier</key><string>$BUNDLE_ID</string>
  <key>CFBundleExecutable</key><string>simpipe-ui</string>
  <key>CFBundleIconFile</key><string>simpipe</string>
  <key>CFBundlePackageType</key><string>APPL</string>
  <key>CFBundleShortVersionString</key><string>$VERSION</string>
  <key>CFBundleVersion</key><string>$VERSION</string>
  <key>CFBundleInfoDictionaryVersion</key><string>6.0</string>
  <key>LSMinimumSystemVersion</key><string>11.0</string>
  <key>LSApplicationCategoryType</key><string>public.app-category.developer-tools</string>
  <key>NSHighResolutionCapable</key><true/>
  <key>NSSupportsAutomaticGraphicsSwitching</key><true/>
  <key>NSHumanReadableCopyright</key><string>Copyright 2026 David Leon. GPL-3.0-or-later.</string>
</dict>
</plist>
EOF
plutil -lint "$APP/Contents/Info.plist" >/dev/null

echo "signing ($SIGN_ID)"
codesign --force --sign "$SIGN_ID" --options runtime $TIMESTAMP --identifier "$BUNDLE_ID.cli" "$APP/Contents/MacOS/simpipe"
codesign --force --sign "$SIGN_ID" --options runtime $TIMESTAMP "$APP"
codesign --verify --strict "$APP"

# --- Disk image: the app, a link to /Applications and a short read-me.
DMG_DIR="$WORK/dmg"
mkdir -p "$DMG_DIR"
cp -R "$APP" "$DMG_DIR/"
ln -s /Applications "$DMG_DIR/Applications"
cat > "$DMG_DIR/Read me.txt" <<EOF
simpipe $VERSION, a cycle-level CPU/GPU micro-architecture simulator.

Install: drag simpipe.app onto Applications.

First start: the app is not notarized, so macOS blocks it the first time.
Open simpipe.app once, dismiss the warning, then go to System Settings >
Privacy & Security and click "Open Anyway" next to the simpipe message.
(On macOS 14 and older, Control-click the app and choose Open instead.)
Or, in Terminal:  xattr -dr com.apple.quarantine /Applications/simpipe.app

Command line: the simpipe CLI is inside the app. To put it on your PATH:
  sudo mkdir -p /usr/local/bin
  sudo ln -sf /Applications/simpipe.app/Contents/MacOS/simpipe /usr/local/bin/simpipe
(The .pkg installer does this for you.)

The bundled benchmarks and examples are in
  /Applications/simpipe.app/Contents/Resources/examples

Documentation: https://leondavi.github.io/simpipe/
Source and issues: https://github.com/leondavi/simpipe
EOF
DMG="$OUT/simpipe-$VERSION-macos-universal.dmg"
rm -f "$DMG"
hdiutil create -quiet -volname "simpipe $VERSION" -srcfolder "$DMG_DIR" -fs HFS+ -format UDZO -imagekey zlib-level=9 "$DMG"

# --- Installer package: the app into /Applications; a postinstall script
# links the CLI into /usr/local/bin. The payload holds only simpipe.app, so
# the installer never touches the permissions of /Applications or
# /usr/local/bin (which Homebrew owns on Intel Macs).
mkdir -p "$WORK/scripts"
cat > "$WORK/scripts/postinstall" <<'EOF'
#!/bin/sh
mkdir -p /usr/local/bin
ln -sfn /Applications/simpipe.app/Contents/MacOS/simpipe /usr/local/bin/simpipe
exit 0
EOF
chmod 0755 "$WORK/scripts/postinstall"
pkgbuild --analyze --root "$WORK/root" "$WORK/components.plist" >/dev/null
# Always install to /Applications, never into a copy found elsewhere.
plutil -replace 0.BundleIsRelocatable -bool NO "$WORK/components.plist"
pkgbuild --quiet --root "$WORK/root" --component-plist "$WORK/components.plist" --scripts "$WORK/scripts" \
    --identifier "$BUNDLE_ID" --version "$VERSION" --install-location /Applications "$WORK/simpipe-component.pkg"
# Rewrite the component: keep existing folder permissions
# (overwrite-permissions="false"), describe the install location like
# /Applications itself (root:admin, 0775), and drop the "._" AppleDouble
# entries pkgbuild makes from extended attributes that cannot be removed from
# the staged files in some environments (com.apple.provenance).
rm -rf "$WORK/component"
pkgutil --expand "$WORK/simpipe-component.pkg" "$WORK/component"
lsbom "$WORK/component/Bom" | grep -v '/\._' \
    | awk -F '\t' 'BEGIN { OFS = "\t" } $1 == "." { $2 = "40775"; $3 = "0/80" } { print }' > "$WORK/bom.txt"
rm "$WORK/component/Bom"
mkbom -i "$WORK/bom.txt" "$WORK/component/Bom"
chmod 0775 "$WORK/root"
(cd "$WORK/root" && find . | cpio -o --quiet --format odc -R 0:0 | gzip -9n > "$WORK/component/Payload")
NFILES=$(wc -l < "$WORK/bom.txt" | tr -d ' ')
sed -i '' -e "s/numberOfFiles=\"[0-9]*\"/numberOfFiles=\"$NFILES\"/" \
    -e 's/overwrite-permissions="true"/overwrite-permissions="false"/' "$WORK/component/PackageInfo"
rm "$WORK/simpipe-component.pkg"
pkgutil --flatten "$WORK/component" "$WORK/simpipe-component.pkg"
rm -rf "$WORK/component"

mkdir -p "$WORK/resources"
cp LICENSE "$WORK/resources/LICENSE.txt"
cat > "$WORK/resources/welcome.txt" <<EOF
simpipe $VERSION

This installs:
  - simpipe.app in /Applications: the desktop app, with the bundled benchmarks and examples
    (in /Applications/simpipe.app/Contents/Resources/examples)
  - the simpipe command line tool, linked as /usr/local/bin/simpipe

Documentation: https://leondavi.github.io/simpipe/
EOF
cat > "$WORK/distribution.xml" <<EOF
<?xml version="1.0" encoding="utf-8"?>
<installer-gui-script minSpecVersion="2">
  <title>simpipe $VERSION</title>
  <welcome file="welcome.txt"/>
  <license file="LICENSE.txt"/>
  <options customize="never" require-scripts="false" hostArchitectures="arm64,x86_64"/>
  <domains enable_localSystem="true"/>
  <volume-check><allowed-os-versions><os-version min="11.0"/></allowed-os-versions></volume-check>
  <choices-outline><line choice="default"><line choice="$BUNDLE_ID"/></line></choices-outline>
  <choice id="default"/>
  <choice id="$BUNDLE_ID" visible="false"><pkg-ref id="$BUNDLE_ID"/></choice>
  <pkg-ref id="$BUNDLE_ID" version="$VERSION" onConclusion="none">simpipe-component.pkg</pkg-ref>
</installer-gui-script>
EOF
PKG="$OUT/simpipe-$VERSION-macos-universal.pkg"
rm -f "$PKG"
if [ -n "$INSTALLER_ID" ]; then
    productbuild --quiet --distribution "$WORK/distribution.xml" --resources "$WORK/resources" \
        --package-path "$WORK" --sign "$INSTALLER_ID" "$PKG"
else
    productbuild --quiet --distribution "$WORK/distribution.xml" --resources "$WORK/resources" \
        --package-path "$WORK" "$PKG"
fi

echo "built:"
ls -lh "$DMG" "$PKG" | awk '{print "  " $5 "  " $NF}'
