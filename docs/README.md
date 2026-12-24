# simpipe project website

This folder is the source of <https://leondavi.github.io/simpipe>, served by
GitHub Pages from the `docs/` folder of the default branch. It is plain HTML,
CSS and JavaScript: no framework, no external CDN, fonts or trackers. The
guides under `guide/` are generated from Markdown by a small standard-library
Python script, and the generated HTML is committed, so GitHub Pages serves
them as-is.

```text
docs/
  index.html                 the landing page
  .nojekyll                  serve files as-is (no Jekyll processing)
  assets/css/site.css        all styles (dark theme default, light theme via [data-theme="light"])
  assets/js/site.js          progressive enhancement: theme toggle, tabs, copy buttons,
                             screenshot tour + lightbox, video fallback, pipeline ribbon
  assets/img/favicon.svg     logo mark
  assets/screenshots/*.png   GUI screenshots used by the screenshot tour
  assets/video/demo-poster.png   1600x900 poster for the demo video
  assets/video/demo.mp4      demo video (H.264/AAC), added by the maintainer
  assets/video/demo.webm     demo video (VP9/Opus), optional
  tools/poster.html          source of demo-poster.png
  tools/how_it_works.py      generates assets/figures/how-it-works-{light,dark}.svg (README figure)
  tools/logo.py              generates the logo, wordmarks, favicon and app icon (assets/img)
  tools/optimize_screenshots.py  copies and recompresses GUI screenshots

  guide/src/*.md             sources of the guides (edit these)
  guide/*.html               generated guide pages (do not edit by hand)
  guide/search-index.json    generated search index
  guide/kernels/*.simt       small kernels used by the GPU guide and labs
  assets/css/docs.css        guide layout: sidebar, table of contents, callouts, tables
  assets/js/docs.js          guide search, sidebar drawer, table-of-contents highlighting
  tools/build_docs.py        builds guide/*.html and the search index from guide/src
  tools/config_reference.py  parameter descriptions for the configuration reference
  tools/data/*.json          preset dumps (`simpipe config <preset>`), source of its defaults
  tools/check_links.py       checks every internal link and anchor of the site
  tools/check_contrast.py    checks WCAG AA contrast of the colour pairs in both themes
```

## Guides

The documentation lives in `guide/src/*.md`, one file per page. After editing,
rebuild and check:

```bash
python3 docs/tools/build_docs.py      # writes guide/*.html and guide/search-index.json
python3 docs/tools/check_links.py     # internal links and #anchors
python3 docs/tools/check_contrast.py  # colour contrast, both themes
```

The sidebar order and section names are the `NAV` list at the top of
`build_docs.py`. The Markdown dialect is documented in the script's docstring:
front matter (`title`, `description`, `lede`, `badge`, `wide`), `##`/`###`
headings, fenced code with a language and optional `title="..."`, callouts
(`:::tip`, `:::note`, `:::warning`, `:::new`), pipe tables, `{.steps}` for
numbered steps, raw HTML blocks for figures and diagrams, and generated
blocks such as `{{config-tables}}`.

The configuration reference is generated from `tools/data/*.json`, which are
verbatim dumps of `simpipe config <preset>`. When parameters change, rebuild
the CLI and run `python3 docs/tools/build_docs.py --refresh-config`; the build
fails if a parameter has no description in `tools/config_reference.py`.

Every page has an "Edit this page on GitHub" link pointing at its Markdown
source. Commands and outputs in the guides were produced with the release
CLI; re-run them when models change.

## Preview locally

```bash
cd docs
python3 -m http.server 8000
# open http://localhost:8000
```

Opening `index.html` directly from disk also works. The copy buttons then fall
back to selecting the text, because browsers only allow clipboard access over
`https://` or `localhost`.

## Publish

In the repository settings, under **Pages**, choose *Deploy from a branch*,
branch `master`, folder `/docs`.

## Updating assets

### Demo video

Put the recording at `assets/video/demo.mp4` (H.264, 1600x900 or 1920x1080) and,
optionally, `assets/video/demo.webm`. No HTML change is needed. Until the files
exist, the page shows the poster with a short "on its way" notice, with no
broken player controls. Suggested encodes:

```bash
ffmpeg -i demo-master.mov -c:v libx264 -preset slow -crf 22 -pix_fmt yuv420p -movflags +faststart -c:a aac -b:a 128k docs/assets/video/demo.mp4
ffmpeg -i demo-master.mov -c:v libvpx-vp9 -crf 34 -b:v 0 -row-mt 1 -c:a libopus -b:a 96k docs/assets/video/demo.webm
```

If you only ship the MP4, you may delete the WebM `<source>` line in
`index.html` to save one failed request.

### Poster

Edit `tools/poster.html`, then render it at exactly 1600x900 with headless
Chrome:

```bash
"/Applications/Google Chrome.app/Contents/MacOS/Google Chrome" --headless=new --hide-scrollbars \
  --window-size=1600,900 --screenshot=docs/assets/video/demo-poster.png docs/tools/poster.html
```

(On Linux use `google-chrome` or `chromium`.) You can also replace the poster
with a frame grabbed from the video:
`ffmpeg -ss 5 -i docs/assets/video/demo.mp4 -frames:v 1 -vf scale=1600:900 docs/assets/video/demo-poster.png`.

### GUI screenshots

The screenshot tour loads these files by name:

```text
01-cpu-dashboard.png  02-cpu-pipeline.png  03-cpu-code.png  04-cpu-registers.png
05-cpu-memory.png     06-cpu-console.png   07-cpu-sweep.png  08-gpu-kernel.png
09-gpu-launch.png     10-gpu-gpudashboard.png  11-gpu-buffers.png
```

To refresh them, capture new PNGs with the same names (any 16:10-ish size; the
current ones are 1480x920) and run:

```bash
python3 docs/tools/optimize_screenshots.py path/to/new/shots   # needs Pillow
```

The script resizes to at most 1600 px wide and recompresses losslessly into
`assets/screenshots/`. If the new images have a different aspect ratio, update
the `width`/`height` attributes of `.tour__img` in `index.html` and the
`aspect-ratio` of `.tour__frame` in `site.css`. To add or remove a view, edit
the matching `<button role="tab">` in the screenshot tour section.

## Content

The numbers, commands, validation table, presets and limitations on the page
come from the repository `README.md`; keep them in sync when the README
changes. The BibTeX entry mirrors `CITATION.cff`.
