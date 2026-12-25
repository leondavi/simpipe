# winget

Manifests for the Windows Package Manager, so that Windows users can run

```powershell
winget install DavidLeon.simpipe
```

once simpipe is in the community repository
[microsoft/winget-pkgs](https://github.com/microsoft/winget-pkgs). Nothing
has been submitted yet.

The package installs the release's setup program
(`simpipe-<version>-windows-x86_64-setup.exe`, built with Inno Setup)
silently. winget knows the Inno Setup switches (`/VERYSILENT`,
`/SUPPRESSMSGBOXES`, `/NORESTART`, `/LOG`), and the manifest adds the scope:

- **user** (the default): `/CURRENTUSER`, so simpipe goes into
  `%LOCALAPPDATA%\Programs\simpipe`, on the user PATH and in the Start menu,
  without administrator rights;
- **machine** (`winget install DavidLeon.simpipe --scope machine`):
  `/ALLUSERS`, into `C:\Program Files\simpipe` and onto the system PATH; the
  setup program asks for administrator rights itself.

`winget upgrade` runs the newer setup program, which replaces the older
version in place, and `winget uninstall` runs the uninstaller that Settings ›
Apps runs.

## Files

| File | What |
|---|---|
| `templates/DavidLeon.simpipe.yaml` | the version manifest |
| `templates/DavidLeon.simpipe.installer.yaml` | the installer: type `inno`, a user and a machine entry for the same download, the SHA-256, the commands it adds, and the product code (the Add/Remove Programs key `{AppId}_is1`) |
| `templates/DavidLeon.simpipe.locale.en-US.yaml` | the description, license, links and tags |
| `make-manifest.py` | fills in the version, release date and SHA-256 |

The templates follow manifest schema 1.6.0. `{VERSION}`, `{RELEASE_DATE}`
and `{SHA256}` are filled in by the script; everything else is written once
here.

## Submitting a release

1. Publish the release on GitHub, with the setup program attached (the
   Packages workflow does this on a version tag).
2. Write the manifests. The script downloads the setup program from the
   release to hash it:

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
   `wingetcreate update DavidLeon.simpipe --version 0.1.7 --urls <setup url> --submit`.

## Notes

- The release files are not signed. winget accepts unsigned installers,
  although its automated checks may flag them for a manual review. Once the
  builds are signed (see `packaging/windows/sign.ps1`), nothing changes here.
- If the AppId in `packaging/windows/simpipe.iss` ever changes, change the
  product code in the installer template too (and in `scripts/install.ps1`,
  which uses it to find an earlier install).
