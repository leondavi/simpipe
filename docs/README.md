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
  assets/video/simpipe-film-*    the 90-second film: 1080p and 720p MP4, silent hero loop, posters
  assets/video/demo-poster.{png,webp}   1600x900 poster for the app walkthrough (PNG: og:image of the guides)
  assets/video/demo.mp4      app walkthrough video (H.264/AAC)
  assets/video/demo.webm     app walkthrough video (VP9/Opus)
  assets/video/architecture.*    the Architecture view video and its posters
  assets/img/arch-*.svg      architecture figures on the landing page (`simpipe arch figure NAME --theme T`)
  tools/poster.html          source of demo-poster.png
  tools/how_it_works.py      generates assets/figures/how-it-works-{light,dark}.svg (README figure)
  tools/python_figures.py    generates assets/figures/py-*-{light,dark}.svg (the Python figures of the
                             landing page, the guide and the README; --check verifies them)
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
  tools/check_links.py       checks every internal link and anchor of the site, and stray
                             quotes in page titles, ledes and descriptions
  tools/check_contrast.py    checks WCAG AA contrast of the colour pairs in both themes
```

## Guides

The documentation lives in `guide/src/*.md`, one file per page. After editing,
rebuild and check:

```bash
python3 docs/tools/build_docs.py      # writes guide/*.html and guide/search-index.json
python3 docs/tools/check_links.py     # internal links, #anchors, stray quotes in titles and ledes
python3 docs/tools/check_contrast.py  # colour contrast, both themes
```

The sidebar order and section names are the `NAV` list at the top of
`build_docs.py`. The Markdown dialect is documented in the script's docstring:
front matter (`title`, `description`, `lede`, `badge`, `wide`; one line each,
plain or YAML-quoted: a value that starts with a backtick or a quote must be
single-quoted, with `''` for an apostrophe inside), `##`/`###`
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

### The film

The hero card and the player use files derived from the film's master (1920x1080,
60 fps). The page fetches the film only when the player opens: the 1080p file on
wide screens, the 720p file on narrow screens or with data saving on. Keep the
1080p file under 40 MB.

```bash
M=simpipe-promo-90s-1080p.mp4; V=docs/assets/video
X="-c:v libx264 -profile:v high -preset slower -x264-params aq-mode=3:aq-strength=0.9 -pix_fmt yuv420p"
# 1080p30 and 720p30, two-pass (run each pair of lines in order)
ffmpeg -y -i $M -map 0:v:0 -r 30 $X -level 4.2 -b:v 3050k -maxrate 6500k -bufsize 13000k -pass 1 -an -f mp4 /dev/null
ffmpeg -y -i $M -map 0:v:0 -map 0:a:0 -r 30 $X -level 4.2 -b:v 3050k -maxrate 6500k -bufsize 13000k -pass 2 -c:a aac -b:a 160k -movflags +faststart $V/simpipe-film-1080p.mp4
ffmpeg -y -i $M -map 0:v:0 -r 30 -vf scale=1280:720:flags=lanczos $X -level 4.0 -b:v 1050k -maxrate 2400k -bufsize 4800k -pass 1 -an -f mp4 /dev/null
ffmpeg -y -i $M -map 0:v:0 -map 0:a:0 -r 30 -vf scale=1280:720:flags=lanczos $X -level 4.0 -b:v 1050k -maxrate 2400k -bufsize 4800k -pass 2 -c:a aac -b:a 128k -movflags +faststart $V/simpipe-film-720p.mp4
# silent hero loop from the GPU scene (49.8-53.6 s), slowed to 0.8x, its end cross-faded into its start
ffmpeg -y -ss 49.8 -t 3.8 -i $M -filter_complex "[0:v]setpts=(PTS-STARTPTS)/0.8,fps=30,scale=1280:720:flags=lanczos,split[x][y];[x]trim=start=0.6,setpts=PTS-STARTPTS[a];[y]trim=end=0.6,setpts=PTS-STARTPTS[b];[a][b]xfade=transition=fade:duration=0.6:offset=3.55,format=yuv420p[v]" -map "[v]" -an -c:v libx264 -preset veryslow -crf 27 -movflags +faststart $V/simpipe-film-preview.mp4
# posters: the loop's first frame (WebP for the page, JPEG for og:image)
ffmpeg -y -ss 50.28 -i $M -frames:v 1 -vf scale=1600:900:flags=lanczos -c:v libwebp -quality 78 $V/simpipe-film-poster.webp
ffmpeg -y -ss 50.28 -i $M -frames:v 1 -vf scale=1200:675:flags=lanczos -q:v 6 $V/simpipe-film-poster.jpg
```

If the film is re-cut, check that 49.8-53.6 s is still a caption-free shot of the GPU.

### App walkthrough video

Put the recording at `assets/video/demo.mp4` (H.264, 1600x900 or 1920x1080) and,
optionally, `assets/video/demo.webm`. No HTML change is needed. Until the files
exist, the page shows the poster with a short "on its way" notice, with no
broken player controls. Suggested encodes:

```bash
ffmpeg -i demo-master.mov -c:v libx264 -preset slow -crf 22 -pix_fmt yuv420p -movflags +faststart -c:a aac -b:a 128k docs/assets/video/demo.mp4
ffmpeg -i demo-master.mov -c:v libvpx-vp9 -crf 34 -b:v 0 -row-mt 1 -c:a libopus -b:a 96k docs/assets/video/demo.webm
```

If you only ship the MP4, you may delete the WebM `<source>` line in
`index.html` to save one failed request. The page shows the WebP posters
(`cwebp -q 80 -m 6 demo-poster.png -o demo-poster.webp`); the PNG stays as the
guides' share image.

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

The screenshot tour (and some guide pages) load the PNGs in
`assets/screenshots/` by name. They are 1600x900 captures of the desktop app's
screenshot mode (`SIMPIPE_UI_SHOTS=<dir> simpipe-ui`; the variables are listed
at the top of `src_rs/simpipe-ui/src/shots.rs`). Most come from one full run;
the live GPU views come from runs with a kernel of their own:

```bash
# 25-gpu-cores-live.png: tiled matrix multiply on 16 CUs, paused at cycle 3000
SIMPIPE_UI_SHOTS_ONLY=cores-live SIMPIPE_UI_GPU_PRESET=research-medium SIMPIPE_UI_GPU_PAUSE_AT=3000 \
SIMPIPE_UI_GPU_KERNEL=examples/gpu/matmul_tiled.simt \
SIMPIPE_UI_GPU_LAUNCH='grid=8,8,1;block=16,16,1;scalars=128;buffers=f32:16384:rand,f32:16384:rand,f32:16384:zero'
# gpu-cores-barrier.png: reduce_shared on edu-small, paused at cycle 1220
SIMPIPE_UI_SHOTS_ONLY=cores-live SIMPIPE_UI_GPU_PAUSE_AT=1220 SIMPIPE_UI_GPU_KERNEL=examples/gpu/reduce_shared.simt \
SIMPIPE_UI_GPU_LAUNCH='grid=8,1,1;block=256,1,1;scalars=2048;buffers=u32:2048:ones,u32:1:zero'
# 26-gpu-ipc-per-cu.png: the IPC per CU card of an uneven tiled matrix multiply
SIMPIPE_UI_SHOTS_ONLY=gpudashboard SIMPIPE_UI_GPU_PRESET=research-medium SIMPIPE_UI_GPU_DASH_SCROLL=ipc \
SIMPIPE_UI_GPU_KERNEL=examples/gpu/matmul_tiled.simt \
SIMPIPE_UI_GPU_LAUNCH='grid=5,5,1;block=16,16,1;scalars=80;buffers=f32:6400:rand,f32:6400:rand,f32:6400:zero'
# 31-gpu-plan-cores.png: the Cores tab during the SHOC scan plan, paused at plan cycle 30000
SIMPIPE_UI_SHOTS_ONLY=cores-live SIMPIPE_UI_GPU_PAUSE_AT=30000 SIMPIPE_UI_GPU_KERNEL=examples/gpu/plans/tp-scan.toml
```

`27-cpu-architecture-custom-units.png` is `39-settings-python-arch.png` of a
`SIMPIPE_UI_SHOTS_ONLY=python` run, and `28-program-menu-hover.png` is
`43-files-menu-cpu.png` of a `SIMPIPE_UI_SHOTS_ONLY=files` run;
`32-opencl-needed.png` and `33-settings-opencl.png` are `63-opencl-needed.png`
and `71-opencl-on.png` of a `SIMPIPE_UI_SHOTS_ONLY=opencl` run. Point
`SIMPIPE_HOME` and `SIMPIPE_EXAMPLES` at a neutral folder (no user name in the
path), since some views show them, and look at every image before committing.
Then run:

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
