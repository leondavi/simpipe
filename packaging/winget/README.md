# winget

Manifests for the Windows Package Manager, so that Windows users can run

```powershell
winget install DavidLeon.simpipe
```

once simpipe is in the community repository
[microsoft/winget-pkgs](https://github.com/microsoft/winget-pkgs). Nothing
has been submitted yet.

The package installs the release's `.msi` (`simpipe-<version>-windows-x86_64.msi`)
for the current user, silently: winget runs it with `/quiet`, so simpipe goes
into `%LOCALAPPDATA%\Programs\simpipe`, on the user PATH and in the Start menu,
without administrator rights. `winget upgrade` installs the newer `.msi`, which
replaces the older one, and `winget uninstall` removes it.

## Files

| File | What |
|---|---|
| `templates/DavidLeon.simpipe.yaml` | the version manifest |
| `templates/DavidLeon.simpipe.installer.yaml` | the installer: type `wix`, user scope, the download URL, the SHA-256, the commands it adds, the UpgradeCode that Add/Remove Programs shows |
| `templates/DavidLeon.simpipe.locale.en-US.yaml` | the description, license, links and tags |
| `make-manifest.py` | fills in the version, release date and SHA-256 |

The templates follow manifest schema 1.6.0. `{VERSION}`, `{RELEASE_DATE}`
and `{SHA256}` are filled in by the script; everything else is written once
here.

## Submitting a release

1. Publish the release on GitHub, with the `.msi` attached (the Packages
   workflow does this on a version tag).
2. Write the manifests. The script downloads the `.msi` from the release to
   hash it:

   ```shell
   python3 packaging/winget/make-manifest.py 0.1.6
   ```

   They are written to `dist/winget/manifests/d/DavidLeon/simpipe/0.1.6/`.
3. Check them on a Windows machine, and try the install from the local files:

   ```powershell
   winget validate --manifest dist\winget\manifests\d\DavidLeon\simpipe\0.1.6
   winget settings --enable LocalManifestFiles     # once, in an administrator prompt
   winget install --manifest dist\winget\manifests\d\DavidLeon\simpipe\0.1.6
   ```

4. Fork [microsoft/winget-pkgs](https://github.com/microsoft/winget-pkgs),
   copy the folder to the same path in the fork
   (`manifests/d/DavidLeon/simpipe/0.1.6/`) and open a pull request. The
   repository's bots validate the manifests and test the installer in a
   sandbox; a moderator merges it. The first submission takes the longest.

   [wingetcreate](https://github.com/microsoft/winget-create) can do this
   step for you and also handles later versions:
   `wingetcreate update DavidLeon.simpipe --version 0.1.7 --urls <msi url> --submit`.

## Notes

- The release files are not signed. winget accepts unsigned installers,
  although its automated checks may flag them for a manual review. Once the
  builds are signed (see `packaging/windows/sign.ps1`), nothing changes here.
- The `.msi` also installs for all users with `ALLUSERS=1` from an elevated
  prompt; the manifest offers only the per-user install, which needs no
  administrator rights.
- If the UpgradeCode in `packaging/windows/simpipe.wxs` ever changes, change
  it in the installer template too.
