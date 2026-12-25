# frozen_string_literal: true

# Homebrew cask for the simpipe desktop app on macOS (simpipe.app, from the
# release disk image), with the `simpipe` command, its manual page and shell
# completions linked from the app bundle. Lives in the tap repository
# leondavi/homebrew-simpipe; see packaging/homebrew/README.md. update.sh fills
# in the version and checksum.
cask "simpipe-app" do
  version "0.1.6"
  sha256 "0000000000000000000000000000000000000000000000000000000000000000" # macos-dmg

  url "https://github.com/leondavi/simpipe/releases/download/v#{version}/simpipe-#{version}-macos-universal.dmg"
  name "simpipe"
  desc "Cycle-level CPU and GPU micro-architecture simulator"
  homepage "https://leondavi.github.io/simpipe/"

  livecheck do
    url :url
    strategy :github_latest
  end

  conflicts_with formula: "simpipe"
  depends_on macos: ">= :big_sur"

  app "simpipe.app"
  binary "#{appdir}/simpipe.app/Contents/MacOS/simpipe"
  manpage "#{appdir}/simpipe.app/Contents/Resources/man/simpipe.1"
  bash_completion "#{appdir}/simpipe.app/Contents/Resources/completions/simpipe.bash"
  zsh_completion "#{appdir}/simpipe.app/Contents/Resources/completions/_simpipe"
  fish_completion "#{appdir}/simpipe.app/Contents/Resources/completions/simpipe.fish"

  zap trash: [
    "~/Library/Application Support/simpipe",
    "~/Library/Saved Application State/io.github.leondavi.simpipe.savedState",
  ]

  caveats <<~EOS
    simpipe.app is signed ad hoc and not notarized, so macOS asks you to
    approve it once: open it, then click "Open Anyway" in System Settings >
    Privacy & Security. Or install with:
      brew install --cask --no-quarantine leondavi/simpipe/simpipe-app
  EOS
end
