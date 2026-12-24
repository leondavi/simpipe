# Homebrew

A formula and a cask that install simpipe from the release files:

| File | Installs | From |
|---|---|---|
| `Formula/simpipe.rb` | `simpipe` and `simpipe-ui` in the Homebrew prefix, the examples in `share/simpipe`, the manual page and the bash, zsh and fish completions (macOS and Linux) | `simpipe-<version>-macos-universal.tar.gz`, `simpipe-<version>-linux-x86_64.tar.gz`, `simpipe-<version>-linux-aarch64.tar.gz` |
| `Casks/simpipe-app.rb` | `simpipe.app` in `/Applications`, with the `simpipe` command, its manual page and completions linked from the bundle (macOS) | `simpipe-<version>-macos-universal.dmg` |

The two conflict (both provide the `simpipe` command): install one of them.

## Setting up the tap (once, by the owner)

Homebrew installs third-party formulas from a tap: a GitHub repository named
`homebrew-<name>`. The tap repository does not exist yet. To create it:

1. Create the public repository **leondavi/homebrew-simpipe** on GitHub.
2. Copy `Formula/` and `Casks/` from this folder into it.
3. Users then install with

   ```shell
   brew install leondavi/simpipe/simpipe                 # CLI and desktop app (macOS, Linux)
   brew install --cask leondavi/simpipe/simpipe-app      # simpipe.app (macOS)
   ```

## For every release

The version and the checksums in the files here are placeholders until a
release is out. After the Packages workflow has attached the files to the
release `vX.Y.Z` (it also attaches `SHA256SUMS-packages`):

```shell
packaging/homebrew/update.sh X.Y.Z                 # downloads SHA256SUMS-packages from the release
packaging/homebrew/update.sh X.Y.Z path/to/SHA256SUMS-packages
```

Then copy `Formula/simpipe.rb` and `Casks/simpipe-app.rb` into the tap
repository and push. Check them there with
`brew audit --strict leondavi/simpipe/simpipe`,
`brew install leondavi/simpipe/simpipe && brew test simpipe`, and the same
for the cask.

## Notes

- The formula installs prebuilt binaries rather than building from source,
  so it uses a separate archive per system. Homebrew's own repository
  (homebrew-core) does not accept that layout (`brew style` reports
  `FormulaAudit/ComponentsOrder` for it); taps do. A homebrew-core
  submission would instead build from the source archive with
  `depends_on "rust" => :build`.
- `simpipe.app` is signed ad hoc and not notarized, so macOS asks users to
  approve it once (the cask's caveats say how). With a Developer ID and
  notarization (see `packaging/README.md`) this step goes away.
