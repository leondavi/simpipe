---
title: Citing and credits
description: How to cite simpipe (BibTeX, APA and CITATION.cff), who develops it, and the licenses of simpipe and the bundled benchmarks.
lede: If simpipe helps your research or teaching, please cite it. A citation helps others find the tool and supports its continued development.
---

## BibTeX

```bibtex title="BibTeX"
@software{leon_simpipe_2026,
  author    = {Leon, David and Eni, Yossi},
  title     = {simpipe: A Fast, Flexible and Accurate {CPU/GPU} Micro-architecture Simulator},
  year      = {2026},
  version   = {2.0.0},
  url       = {https://github.com/leondavi/simpipe},
  license   = {GPL-3.0-or-later}
}
```

## APA

<p class="cite__apa">Leon, D., &amp; Eni, Y. (2026). <em>simpipe: A Fast, Flexible and Accurate CPU/GPU Micro-architecture Simulator</em> (Version 2.0.0) [Computer software]. https://github.com/leondavi/simpipe</p>

## CITATION.cff

The repository ships a [`CITATION.cff`](https://github.com/leondavi/simpipe/blob/master/CITATION.cff) file, so GitHub's **Cite this repository** button (in the sidebar of the repository page) produces APA and BibTeX entries, and reference managers such as Zotero can import it directly.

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
version: 2.0.0
date-released: 2026-12-23
license: GPL-3.0-or-later
repository-code: "https://github.com/leondavi/simpipe"
url: "https://leondavi.github.io/simpipe"
```

:::tip Cite the version you used
Results can change between releases as models improve. Cite the version you used (the `version` field, or `simpipe --version`) and keep the configuration files of your experiments alongside your paper or course materials; `simpipe config <preset> --toml` dumps a complete configuration.
:::

## Credits

- **Author, main developer and maintainer:** [David Leon](https://github.com/leondavi), who created simpipe and develops and maintains it.
- **Co-author:** [Yossi Eni](https://www.linkedin.com/in/yossi-eni-b2aa96133/), who co-developed the original simpipe (v1) pipeline model that this version grew out of.

The original Python model is preserved in `src_py/legacy`, and its gem5 traces and parameters still run on the new engine through `simpipe.legacy`.

## License

simpipe is free software, released under the [GNU General Public License v3.0 or later](https://github.com/leondavi/simpipe/blob/master/LICENSE).

## Third-party software

The bundled benchmarks are third-party open-source programs under their own licenses. Their sources are unmodified; the glue that adapts them to simpipe is kept separately in [`examples/third_party`](https://github.com/leondavi/simpipe/blob/master/examples/third_party/README.md).

| Program | Source | License |
|---|---|---|
| CoreMark | [EEMBC](https://github.com/eembc/coremark) | Apache-2.0 with EEMBC acceptable-use terms |
| Dhrystone 2.1 | via [riscv-tests](https://github.com/riscv-software-src/riscv-tests) | BSD-3-Clause |
| Embench-IoT | [embench-iot](https://github.com/embench/embench-iot) | GPL-3.0-or-later |

Simulated performance numbers are for research and teaching. They are not official CoreMark scores.

The pipeline log format follows [Konata](https://github.com/shioyadan/Konata)'s Kanata format, so simpipe's logs open in that viewer.
