---
title: Citing and credits
description: How to cite simpipe (BibTeX, APA and CITATION.cff), who develops it, and the licenses of simpipe and the bundled benchmarks.
lede: If simpipe helps your research or teaching, please cite it. A citation is how other people find the tool, and it keeps the work going.
---

Below you'll find ready-to-paste entries in BibTeX and APA style, the `CITATION.cff` file that GitHub and reference managers read, the people behind simpipe, and the licenses of simpipe and the benchmarks it bundles.

## BibTeX

Paste this into your `.bib` file:

```bibtex title="BibTeX"
@software{leon_simpipe_2026,
  author    = {Leon, David and Eni, Yossi},
  title     = {simpipe: A Fast, Flexible and Accurate {CPU/GPU} Micro-architecture Simulator},
  year      = {2026},
  version   = {0.1.9},
  url       = {https://github.com/leondavi/simpipe},
  license   = {GPL-3.0-or-later}
}
```

## APA

For reference lists in APA style:

<p class="cite__apa">Leon, D., &amp; Eni, Y. (2026). <em>simpipe: A Fast, Flexible and Accurate CPU/GPU Micro-architecture Simulator</em> (Version 0.1.9) [Computer software]. https://github.com/leondavi/simpipe</p>

## CITATION.cff

You may not need to copy anything at all. The repository ships a [`CITATION.cff`](https://github.com/leondavi/simpipe/blob/master/CITATION.cff) file, so the **Cite this repository** button in the sidebar of the GitHub page gives you APA and BibTeX entries, and reference managers such as Zotero import it directly.

```yaml title="CITATION.cff"
cff-version: 1.2.0
message: "If you use simpipe in your research or teaching, please cite it as below."
title: "simpipe: A Fast, Flexible and Accurate CPU/GPU Micro-architecture Simulator"
type: software
authors:
  - family-names: Leon
    given-names: David
    website: "https://github.com/leondavi"
  - family-names: Eni
    given-names: Yossi
    website: "https://www.linkedin.com/in/yossi-eni-b2aa96133/"
version: 0.1.9
date-released: 2026-12-27
license: GPL-3.0-or-later
repository-code: "https://github.com/leondavi/simpipe"
url: "https://leondavi.github.io/simpipe"
```

:::tip Cite the version you used
Models improve from release to release, so results can change. Cite the version you used (the `version` field, or what `simpipe --version` prints).

It also helps to keep the configuration of every experiment next to your paper or course materials. `simpipe config <preset> --toml` writes out a complete one, and every JSON result already carries its configuration in `meta`.
:::

## Related software

simpipe grew out of the original simpipe (v1), a cycle-level multithreaded in-order pipeline model in Python by David Leon and Yossi Eni. It replays instruction traces sampled from gem5. If your work reproduces or compares with its experiments, please cite it as well; `CITATION.cff` lists it under `references`.

```bibtex title="BibTeX (simpipe v1)"
@software{leon_simpipe_v1_2020,
  author    = {Leon, David and Eni, Yossi},
  title     = {simpipe (original Python model)},
  year      = {2020},
  url       = {https://github.com/leondavi/legacy_simpipe}
}
```

## Credits

simpipe is the work of two people:

- **Author, main developer and maintainer:** [David Leon](https://github.com/leondavi) created simpipe, and develops and maintains it.
- **Co-author:** [Yossi Eni](https://www.linkedin.com/in/yossi-eni-b2aa96133/) co-developed the original simpipe (v1) pipeline model that this version grew out of.

That original model was written in Python. It lives on, with its full history, at [leondavi/legacy_simpipe](https://github.com/leondavi/legacy_simpipe). Its gem5 traces and parameters still run on today's engine through [`simpipe legacy`](running-programs.html#legacy-simpipe-v1) and `simpipe.legacy`, so you can reproduce experiments from the v1 days.

## License

simpipe is free software, released under the [GNU General Public License v3.0 or later](https://github.com/leondavi/simpipe/blob/master/LICENSE). You are free to use, study, change and share it under the terms of that license.

## Third-party software

The bundled benchmarks are open-source programs by other authors, under their own licenses. The CoreMark, Dhrystone and Embench sources are unmodified. The Benchmarks Game and MachSuite programs keep their upstream kernels, with an input size, a self-check and a region of interest added, as their READMEs describe. The glue that adapts them to simpipe lives in [`examples/third_party`](https://github.com/leondavi/simpipe/blob/master/examples/third_party/README.md).

| Program | Source | License |
|---|---|---|
| CoreMark | [EEMBC](https://github.com/eembc/coremark) | Apache-2.0 with EEMBC acceptable-use terms |
| Dhrystone 2.1 | via [riscv-tests](https://github.com/riscv-software-src/riscv-tests) | BSD-3-Clause |
| Embench-IoT | [embench-iot](https://github.com/embench/embench-iot) | GPL-3.0-or-later |
| The Computer Language Benchmarks Game (6 C programs) | [benchmarksgame](https://salsa.debian.org/benchmarksgame-team/benchmarksgame) | BSD-3-Clause |
| MachSuite (5 kernels) | [MachSuite](https://github.com/breagen/MachSuite) | BSD-3-Clause |

Simulated performance numbers are for research and teaching. They aren't official CoreMark scores.

simpipe's pipeline logs use the Kanata format of [Konata](https://github.com/shioyadan/Konata), so they open in that viewer.
