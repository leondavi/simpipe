# Packaging

Scripts that build the simpipe installers. Output goes to `dist/`.

| Installer | Script | Contents |
|---|---|---|
| `simpipe-<version>-macos-universal.dmg` | `macos/build.sh` | `simpipe.app` (Apple silicon and Intel), to drag into Applications. The `simpipe` CLI and the examples are inside the bundle. |
| `simpipe-<version>-macos-universal.pkg` | `macos/build.sh` | The same app installed into `/Applications`, plus `/usr/local/bin/simpipe`. |
| `simpipe_<version>-1_<arch>.deb` | `linux/build-deb.sh` (on Debian/Ubuntu) or `linux/docker-build.sh` (anywhere with Docker) | `/usr/bin/simpipe`, `/usr/bin/simpipe-ui`, the examples in `/usr/share/simpipe/examples`, a desktop entry and icons. |

```shell
packaging/macos/build.sh                 # on a Mac: .dmg and .pkg
packaging/linux/docker-build.sh          # .deb for amd64 and arm64 (Ubuntu 22.04 base)
packaging/linux/docker-build.sh arm64    # one architecture
```

The `.deb` packages are built on Ubuntu 22.04 and install on Ubuntu 22.04 or newer and on Debian 12 or newer. The macOS app needs macOS 11 or newer. By default it is signed ad hoc and the `.pkg` is unsigned, so macOS asks users to approve them once (System Settings › Privacy & Security › Open Anyway). For signed releases, set `SIMPIPE_SIGN_ID` to a "Developer ID Application" identity and `SIMPIPE_INSTALLER_ID` to a "Developer ID Installer" identity, then notarize the files with `xcrun notarytool`.

The desktop app looks for the examples (a folder with `examples/bin`) upward from its executable, then from the current directory. That covers a checkout, `simpipe.app/Contents/Resources` and `<prefix>/share/simpipe`. `SIMPIPE_HOME` overrides the location.

The [Packages workflow](../.github/workflows/packages.yml) runs the same scripts on every version tag and attaches the files to the release.

The icons in `assets/` are rendered from `docs/assets/img/app-icon.svg`, which `docs/tools/logo.py` generates.
