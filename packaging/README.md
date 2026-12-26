# Packaging

Scripts that build the simpipe installers. Output goes to `dist/`.

| Installer | Script | Contents |
|---|---|---|
| `simpipe-<version>-macos-universal.dmg` | `macos/build.sh` | `simpipe.app` (Apple silicon and Intel), to drag into Applications. The `simpipe` CLI, the examples, the manual page, shell completions and the third-party license notices are inside the bundle. |
| `simpipe-<version>-macos-universal.pkg` | `macos/build.sh` | The same app installed into `/Applications`, plus `/usr/local/bin/simpipe`, the manual page and the completions linked into `/usr/local/share`. |
| `simpipe-<version>-macos-universal.tar.gz` | `macos/build.sh` | `bin/simpipe`, `bin/simpipe-ui` and `share/` (examples, manual page, completions, documents) for the Homebrew formula. |
| `simpipe_<version>-1_<arch>.deb` | `linux/build-deb.sh` (on Debian/Ubuntu) or `linux/docker-build.sh` (anywhere with Docker) | `/usr/bin/simpipe`, `/usr/bin/simpipe-ui`, the examples in `/usr/share/simpipe/examples`, a desktop entry and icons, the manual page, bash/zsh/fish completions and the license notices in `/usr/share/doc/simpipe`. |
| `simpipe-<version>-linux-<x86_64\|aarch64>.tar.gz` | `linux/build-tarball.sh` or `linux/docker-build.sh` | The same files in a prefix layout (`bin/`, `share/`), for any distribution with glibc 2.35 or newer: `tar -xzf ... -C ~/.local --strip-components=1`. |
| `simpipe-<version>-windows-x86_64-setup.exe` | `windows/build-setup.ps1` (on Windows, with Inno Setup) | The Windows setup program: the same folder as the zip, installed per user into `%LOCALAPPDATA%\Programs\simpipe` (or, for all users, into `C:\Program Files\simpipe`), added to PATH, with a Start menu shortcut, an optional desktop shortcut, an entry in Settings › Apps and an uninstaller. |
| `simpipe-<version>-windows-x86_64.zip` | `windows/build-zip.ps1` (on Windows) | `simpipe.exe`, `simpipe-ui.exe`, the examples, the PowerShell completion script, the icon and the license notices, in one folder. |
| container image | `../Dockerfile` | The CLI in `/usr/bin` and the examples in `/usr/share/simpipe/examples`, on Debian slim. |

```shell
packaging/macos/build.sh                         # on a Mac: .dmg, .pkg and the Homebrew tarball
packaging/linux/docker-build.sh                  # .deb and tarball for amd64 and arm64 (Ubuntu 22.04 base)
packaging/linux/docker-build.sh tarball arm64    # one kind, one architecture
pwsh packaging/windows/build-zip.ps1             # on Windows: the .zip
pwsh packaging/windows/build-setup.ps1 -NoBuild  # on Windows: the setup program, from the zip's folder
docker build -t simpipe .                        # the container image
```

The Packages workflow builds the CLI and the app with profile-guided optimization first (`scripts/pgo.sh profile`, then `RUSTFLAGS` from `scripts/pgo.sh flags`; on macOS only the Apple silicon slice, `CARGO_TARGET_AARCH64_APPLE_DARWIN_RUSTFLAGS`), and builds without it, with a warning, if that fails. The scripts above work either way; see [CONTRIBUTING.md](../CONTRIBUTING.md#profile-guided-release-builds).

The `.deb` packages and the tarballs are built on Ubuntu 22.04, so the `.deb` installs on Ubuntu 22.04 or newer and on Debian 12 or newer, and the tarball runs on any distribution with glibc 2.35 or newer (Fedora, Arch, openSUSE, RHEL 10, ...). The macOS app needs macOS 11 or newer. By default it is signed ad hoc and the `.pkg` is unsigned, so macOS asks users to approve them once (System Settings › Privacy & Security › Open Anyway). For signed releases, set `SIMPIPE_SIGN_ID` to a "Developer ID Application" identity and `SIMPIPE_INSTALLER_ID` to a "Developer ID Installer" identity, then notarize the files with `xcrun notarytool`. The Windows programs and the setup program are not signed either, so SmartScreen warns about them when they come from a browser ("Windows protected your PC", then **More info** › **Run anyway**); `install.ps1` downloads without that mark. For signed releases, set `SIMPIPE_SIGN_PFX` (or `SIMPIPE_SIGN_PFX_BASE64`) and `SIMPIPE_SIGN_PFX_PASSWORD`, or `SIMPIPE_SIGN_COMMAND` for another signing tool: `windows/sign.ps1` then signs `simpipe.exe` and `simpipe-ui.exe` before they are packed, and Inno Setup signs the setup program and its uninstaller through the same script. The Packages workflow passes the repository secrets `WINDOWS_SIGN_PFX_BASE64` and `WINDOWS_SIGN_PFX_PASSWORD` through, so adding them turns signing on.

The desktop app and the CLI look for the examples (a folder with `examples/bin`) upward from their executable, then from the current directory, then in the installers' locations (`/usr/share/simpipe`, `/usr/local/share/simpipe`, the macOS app, `%LOCALAPPDATA%\simpipe`). That covers a checkout, `simpipe.app/Contents/Resources`, `<prefix>/share/simpipe`, the unpacked Windows zip and the setup program's folder. `SIMPIPE_EXAMPLES` overrides the location (a folder with the examples in `SIMPIPE_HOME` is still found, as before; `SIMPIPE_HOME` is otherwise the user's data folder: Python environments, saved architectures and programs).

`extras.sh` writes what every package ships next to the binaries: the shell completions and the manual page, generated by the freshly built CLI (`simpipe completions <shell>`, `simpipe manpage`), and the license notices of the Rust crates the programs are built from, by `scripts/third_party_licenses.py`. The notices are generated at package time for the target platform and are not kept in git. The Python wheels carry the notices of the extension's crates as `simpipe/THIRD-PARTY-LICENSES.txt`. The bundled executables under `examples/bin` are static and contain musl libc and Zig's compiler runtime (MIT, the only runtimes bundled programs may link); every package ships the examples tree, and with it `examples/third_party/README.md` and their license texts in `examples/third_party/runtime-licenses/`. The Windows notices end with a section that points to the bundled benchmarks' license folders, `examples\third_party` and `examples\gpu\thirdparty` (`third_party_licenses.py --examples`), as the Debian copyright file does. The Windows setup program adds the license of Inno Setup (`windows/inno-setup-license.txt`) to its copy of `THIRD-PARTY-LICENSES.txt`, because its setup and uninstall programs are Inno Setup's; nothing from Inno Setup is linked into simpipe's own programs, so cargo-deny, which checks the Rust crates, is not involved.

The installer scripts `scripts/install.sh` (macOS, Linux) and `scripts/install.ps1` (Windows) download from the GitHub release; `SIMPIPE_DOWNLOAD_BASE=URL` makes them download from `URL/v<version>/` instead, for testing against locally built files (`python3 -m http.server` in a folder holding `v<version>/<files>`).

### The Windows setup program

`windows/simpipe.iss` describes the setup program for [Inno Setup](https://jrsoftware.org/isinfo.php) 6.3 or newer (free, under its own permissive license). `windows/build-setup.ps1` packs the folder that `build-zip.ps1` stages, so build the zip first or let the script do it; it finds `ISCC.exe` (preinstalled on GitHub's Windows runners) or installs Inno Setup with Chocolatey, and passes the version and folders to the script. `windows/make-setup-assets.py` draws the wizard artwork from the icon's shapes and colours at every display scale, and turns `LICENSE` into the RTF the license page shows. Inno Setup 6.6 and newer show the wizard in the Windows light or dark mode.

- **Scope.** Per user by default, with no administrator rights (`PrivilegesRequired=lowest`); the first page offers an install for all users, and so does `/ALLUSERS`.
- **PATH.** The install folder is added once to the user PATH (or the system PATH, for all users) and removed on uninstall; every other entry stays as it was. The `addtopath` task turns it off.
- **Upgrades.** The AppId is fixed, so each newer setup program replaces the installed version in place and keeps its folder, scope and tasks. It replaces the examples folder as a whole, so files a release drops do not linger. An older setup program refuses to install over a newer version. An earlier install by `install.ps1` in `%LOCALAPPDATA%\simpipe` is removed first.
- **Command line.** `/VERYSILENT /SUPPRESSMSGBOXES` installs without any window; `/DIR`, `/TASKS` (`addtopath`, `desktopicon`), `/MERGETASKS`, `/ALLUSERS` and `/LOG` are documented at the top of `simpipe.iss`.
- **Testing.** `windows/test-setup.ps1` installs, checks and uninstalls it silently under Windows PowerShell 5.1: the files, PATH (exactly once), the shortcuts, the Add/Remove Programs entry, `simpipe run coremark` through the new PATH, an upgrade into a folder with a space, a refused downgrade and an install for all users, with nothing left after each uninstall. The workflow runs it on every build, and then `install.ps1` against both the zip and the setup program.
- **Why Inno Setup.** A setup `.exe` is what most Windows users expect to double-click, and Inno Setup makes a polished, small one from a single readable script: per-user or all-users installs, upgrades in place, a clean uninstaller and the standard silent-install switches that winget and IT tools know. Its compiler is one small download, preinstalled on GitHub's runners, and needs no .NET SDK or other toolchain.

`winget/` holds the manifests for the Windows Package Manager and the steps to submit them; see [`winget/README.md`](winget/README.md).

The [Packages workflow](../.github/workflows/packages.yml) runs the same scripts on every version tag and attaches the files to the release. The Homebrew formula and cask are in [`homebrew/`](homebrew/README.md).

The icons in `assets/` are rendered from `docs/assets/img/app-icon.svg`, which `docs/tools/logo.py` generates; `windows/make-ico.py` packs the PNGs into `simpipe.ico`.

## Publishing

The workflow builds and attaches files to the GitHub release on a tag, and does nothing else until the rest is turned on:

| Channel | Switch | Steps |
|---|---|---|
| PyPI (`pip install simpipe`) | repository variable `PYPI_PUBLISH` = `true`, environment `pypi` | On pypi.org, add a pending trusted publisher for the project `simpipe`: owner `leondavi`, repository `simpipe`, workflow `packages.yml`, environment `pypi`. On GitHub, create the environment `pypi` (Settings › Environments; add yourself as a required reviewer to approve each upload) and the repository variable `PYPI_PUBLISH` with the value `true` (Settings › Secrets and variables › Actions › Variables). The next version tag uploads the wheels and the source distribution. |
| Container image (`ghcr.io/leondavi/simpipe`) | repository variable `DOCKER_PUBLISH` = `true` | Create the variable as above. The next version tag pushes `vX.Y.Z`, `X.Y.Z` and `latest` (amd64 and arm64). After the first push, make the package public under the repository's Packages settings if it should be pullable without logging in. |
| Homebrew | the tap repository `leondavi/homebrew-simpipe` | See [`homebrew/README.md`](homebrew/README.md). |
| crates.io (`cargo install simpipe-cli`) | `cargo publish` by hand | `cargo login`, then `cargo publish -p simpipe-core` and, once it is on the index, `cargo publish -p simpipe-cli` (or `cargo publish -p simpipe-core -p simpipe-cli` with cargo 1.90 or newer). The `version` next to `path` in `src_rs/simpipe-cli/Cargo.toml` must equal the workspace version. |
