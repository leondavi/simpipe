# frozen_string_literal: true

# Homebrew formula for the simpipe command line tool and desktop app, from the
# prebuilt release archives (macOS universal, Linux x86-64 and ARM64).
# Lives in the tap repository leondavi/homebrew-simpipe; see
# packaging/homebrew/README.md. update.sh fills in the version and checksums.
class Simpipe < Formula
  desc "Cycle-level CPU and GPU micro-architecture simulator"
  homepage "https://leondavi.github.io/simpipe/"
  version "0.1.6"
  license "GPL-3.0-or-later"

  livecheck do
    url :stable
    strategy :github_latest
  end

  on_macos do
    url "https://github.com/leondavi/simpipe/releases/download/v#{version}/simpipe-#{version}-macos-universal.tar.gz"
    sha256 "0000000000000000000000000000000000000000000000000000000000000000" # macos-universal
  end

  on_linux do
    on_intel do
      url "https://github.com/leondavi/simpipe/releases/download/v#{version}/simpipe-#{version}-linux-x86_64.tar.gz"
      sha256 "0000000000000000000000000000000000000000000000000000000000000000" # linux-x86_64
    end
    on_arm do
      url "https://github.com/leondavi/simpipe/releases/download/v#{version}/simpipe-#{version}-linux-aarch64.tar.gz"
      sha256 "0000000000000000000000000000000000000000000000000000000000000000" # linux-aarch64
    end
  end

  def install
    bin.install "bin/simpipe", "bin/simpipe-ui"
    # The CLI finds the bundled examples in <prefix>/share/simpipe.
    (share/"simpipe").install "share/simpipe/examples"
    man1.install "share/man/man1/simpipe.1.gz"
    bash_completion.install "share/bash-completion/completions/simpipe"
    zsh_completion.install "share/zsh/site-functions/_simpipe"
    fish_completion.install "share/fish/vendor_completions.d/simpipe.fish"
    doc.install Dir["share/doc/simpipe/*"]
    return unless OS.linux?

    (share/"applications").install "share/applications/simpipe.desktop"
    (share/"icons").install "share/icons/hicolor"
  end

  def caveats
    <<~EOS
      Run the desktop app with `simpipe-ui`. On macOS, the app bundle
      (simpipe.app, for Launchpad and the Dock) is in the cask instead:
        brew install --cask leondavi/simpipe/simpipe-app
    EOS
  end

  test do
    assert_match version.to_s, shell_output("#{bin}/simpipe --version")
    assert_match "simpipe report", shell_output("#{bin}/simpipe run dep_chain.s")
  end
end
