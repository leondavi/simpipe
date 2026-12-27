---
title: Architecture figures
badge: new
description: Generate a figure of any simpipe CPU or GPU architecture from its configuration - cores, functional units, custom units, caches, interconnect and DRAM, sized by compute and capacity - as SVG from Python, the simpipe arch figure command or the desktop app, in light and dark themes.
lede: Every simpipe machine can draw itself. The figure is computed from the configuration, not drawn by hand, so it always shows the design you actually simulate: how many cores and units it has, how they connect, and where the compute and the capacity sit. Drop it into notebooks, papers, slides and lab handouts.
---

## Getting a figure

You can get a figure in three ways: from Python, from the command line, or from the desktop app. All three draw the same picture.

<figure class="shot"><a href="../assets/figures/arch-edge-quad-light.svg"><img src="../assets/figures/arch-edge-quad-light.svg" loading="lazy" alt="Architecture figure of a quad-core edge chip: four out-of-order cores with their pipelines and functional-unit pools, private L1 caches and 512 KiB L2s, a ring interconnect to a shared 2 MiB L3 and two LPDDR5 channels"></a><figcaption>edge-quad from the <a href="custom-architectures.html">builder chapter</a>: four small out-of-order cores with private L2s, a ring to a shared L3 and two LPDDR5 channels.</figcaption></figure>

From Python, every architecture and configuration has a `figure()` method. It returns a `Figure`, which Jupyter displays inline:

```python
from simpipe.arch import CpuArch
import simpipe as sp

arch = CpuArch.from_library("server-16c-mesh")
fig = arch.figure()                       # theme="light", detail="auto", width=1200
fig.save("server.svg")
svg_text = fig.svg

sp.Config.preset("ooo-large").figure(theme="dark")
sp.GpuConfig.preset("research-medium").figure(detail="chip")
```

From the command line:

```shell
simpipe arch figure edge-quad -o edge.svg                  # an architecture by name
simpipe arch figure -c my-design.toml --theme dark -o my-design-dark.svg
simpipe arch figure -p ooo-large -s cores=8 -s mem.noc.topology=ring -o big8.svg
simpipe arch figure --gpu-preset research-medium --detail chip -o gpu.svg
```

In the **desktop app**, the Architecture tab has an *Export figure* button that saves the figure of the current machine in the light theme. The tab itself is an interactive view of the same machine, and it shows live activity while a program runs.

## Options

| Python | CLI | Values | Effect |
|---|---|---|---|
| `theme` | `--theme` | `light` (default), `dark` | the palette; both are designed for print and screens |
| `detail` | `--detail` | `auto` (default), `chip`, `core` | `chip` draws every core as a compact tile; `core` draws the cores in full; `auto` draws up to four in full and adds one detailed exemplar to larger chips |
| `width` | `--width` | pixels (default 1200) | the width of the SVG; the height follows from the layout |
| | `-o FILE` | | write to a file instead of standard output |

The output is deterministic: the same configuration always gives the same bytes. That means your figures can live in version control, right next to the architecture files that produced them. There's no built-in PNG export, but you can convert the SVG, for example with `cairosvg`:

```python
import cairosvg
cairosvg.svg2png(bytestring=arch.figure().svg.encode(), write_to="server.png", output_width=2400)
```

## What the figure shows

The figure is a stack of bands, with compute at the top and memory at the bottom. Each block is sized by the amount of compute or capacity it holds. Widths grow with the square root, so one large block doesn't crowd out the rest. Connections run between the bands, and wider links are drawn thicker.

**CPU**

1. **Cores.** Up to four cores are drawn in full. Between 5 and 16 they become compact tiles, with one exemplar in full detail; beyond 16, one tile says "N x core". With a mesh interconnect, this band is replaced by the grid of tiles.
2. **Inside a core:** the front end (fetch width and predictor), rename and the instruction window (ROB, issue queue, load and store queues drawn as bars that grow with capacity), the execute stage with one column per functional-unit pool (`ALU x4`), custom units, then the L1 caches and a private L2.
3. **Interconnect:** a bus, a ring drawn as a loop with stops, or a mesh of routers.
4. **L3**, whole or in slices.
5. **Memory controllers and DRAM channels**, one box per channel, labelled with the technology and its peak bandwidth.
6. A GPU attached to the CPU (heterogeneous mode) sits in a side column, together with its host link.

**GPU**

- The grid of CUs, as square as possible. Up to 16 CUs are drawn in full, up to 64 as compact tiles; beyond that, "N x CU".
- Inside a CU: its SG schedulers, the ALU, SFU, load/store and matrix pipes drawn as lane bars (units x lanes), custom units, local memory and registers, then the L1.
- Below the grid: the crossbar, the L2 slices and the DRAM channels.

**Annotations.** Each core or CU is labelled with its peak operations per cycle, and so is the whole chip. A footer gives the clock, the configuration name and the simpipe version. The legend lists only the kinds of block that appear in the figure:

| Colour | Block |
|---|---|
| blue | compute: pipelines, functional units, SG schedulers and pipes |
| teal | memory: caches, local memory, registers |
| violet | interconnect: bus, ring, mesh, crossbar |
| green | DRAM channels and memory controllers |
| amber, badge "RS" | a custom unit implemented in Rust (`builtin:...`) |
| rose, badge "PY" | a hardware component written in Python |

GPU figures use the same terms as the rest of this guide: CU (compute unit), SG (sub-group), WG (work-group) and local memory.

## Examples

<figure class="shot"><a href="../assets/figures/arch-server-16c-mesh-light.svg"><img src="../assets/figures/arch-server-16c-mesh-light.svg" loading="lazy" alt="Architecture figure of a 16-core server: a 4 by 4 mesh of tiles, each with a core and an L3 slice, one core drawn in detail, and four DDR5 channels with memory controllers on the edges of the mesh"></a><figcaption>server-16c-mesh from the library: a 4 x 4 mesh, sixteen L3 slices and four DDR5 channels on the edges.</figcaption></figure>

<figure class="shot"><a href="../assets/figures/arch-mac-soc-py-light.svg"><img src="../assets/figures/arch-mac-soc-py-light.svg" loading="lazy" alt="Architecture figure of a dual-issue in-order core with a MAC-array custom unit written in Python, marked PY, next to its functional-unit pools"></a><figcaption>mac-soc-py: a dual-issue in-order core whose MAC array is a Python component (PY).</figcaption></figure>

<figure class="shot"><a href="../assets/figures/arch-wide-cu-gpu-light.svg"><img src="../assets/figures/arch-wide-cu-gpu-light.svg" loading="lazy" alt="Architecture figure of a GPU with wide compute units: a grid of CUs, each with four SG schedulers, 64-lane ALU bars, matrix units, local memory and an L1, above a crossbar, L2 slices and DRAM channels"></a><figcaption>wide-cu-gpu: CUs with four SG schedulers and 64-lane ALUs.</figcaption></figure>

Each figure here was made with `simpipe arch figure <name> -o ...`, and clicking one opens the full SVG. The dark variants sit next to them, with `-dark` in the file name.
