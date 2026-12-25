# Code Sakura 🌸

A full 22-second, `1080×1920` (9:16) procedural 3D sakura tree reel grown from code — progressing from a glowing seed and wireframe skeleton to living cherry bark, pearlescent buds, a full rounded blooming canopy, and swirling petals with glossy ground reflections and an original felt-piano + mechanical typing SFX soundtrack.

**Every single file used to generate this video is included in this repository so anyone can build and customize their own.**

## Live Link
- **Watch online & browse all code:** https://bhaskrrr.github.io/code-sakura/
- **Direct video:** [`code_sakura_full.mp4`](./code_sakura_full.mp4) (`18 MB`, H.264 `yuv420p`, `30 fps`, AAC stereo `-14.0 LUFS`)

## Repository Layout

```text
code-sakura/
├── index.html                  # Public showcase web page (GitHub Pages)
├── code_sakura_full.mp4        # Rendered 22s 1080x1920 Reel
├── poster.jpg                  # OpenGraph / video poster frame
├── final_sheet.png             # 12-tile verification contact sheet
├── src/                        # The clean HTML/CSS/JS shown inside the video's editor
│   ├── index.html
│   ├── style.css
│   └── sakura.js
└── generator/                  # Full Python pipeline that renders the entire video & audio
    ├── requirements.txt        # numpy, scipy, Pillow
    ├── render_video.py         # CLI orchestrator (--preview / --full --workers N)
    ├── sakura_tree.py          # 3D botanical tree, roots, stones, 15,200 blossoms & 681 petals
    ├── sakura_renderer.py      # HDR linear 3D renderer, bloom, reflection & VS Code UI compositor
    ├── sakura_audio.py         # 22s Dmaj9 felt-piano, shimmer pad, wind chimes & typing SFX synth
    └── code_script.py          # Source files shown on screen, syntax tokenizer & typing timeline
```

## Make Your Own

### Prerequisites
- Python `3.10+`
- `ffmpeg` installed and available on `PATH`

### Setup & Render
```bash
git clone https://github.com/Bhaskrrr/code-sakura.git
cd code-sakura/generator
python3 -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt

# 1. Fast 10-frame milestone preview (saves out/preview_sheet.png)
python3 render_video.py --preview

# 2. Full 22s 1080x1920 @ 30fps video + mastered audio (saves out/code_sakura_full.mp4)
python3 render_video.py --full --workers 3
```

> Works cross-platform on Linux, macOS, Windows, Android/Termux — `sakura_renderer.py` automatically resolves installed sans/monospace TrueType fonts (with fallback to Pillow's default font).

## Customization Tips
- **Tree shape & canopy fullness:** tweak `trunk_pts`, `primary_specs`, `N_BLOSSOMS`, and `pal_*` colors in [`generator/sakura_tree.py`](./generator/sakura_tree.py).
- **Camera orbit, bloom & ground reflection:** edit `_camera()`, `bloom_strength`, and `refl_gain` in [`generator/sakura_renderer.py`](./generator/sakura_renderer.py).
- **Code displayed & typing speed:** edit `FILES` and `build_timeline()` in [`generator/code_script.py`](./generator/code_script.py).
- **Music chord progression, wind chimes & keyboard SFX:** edit `build_sakura_audio()` in [`generator/sakura_audio.py`](./generator/sakura_audio.py).

## Stages
1. **Skeleton** (`00:00` – `00:07`) — Glowing emerald astrolabe ring, wireframe basalt stones, seed sprout, flared roots, sculpted trunk & wide-crown lattice canopy.
2. **Wood** (`00:07` – `00:11`) — Upward solidification wave turning wireframe into dark cherry bark, faceted stone boulders, starry curved night horizon & sparkling buds.
3. **Blossoms** (`00:11` – `00:15`) — Radial blooming wave across 15,200 shaded sakura clusters & 5-petal flowers with HDR bloom and obsidian mirror reflection.
4. **Petals** (`00:15` – `00:22`) — Wind-swirled tumbling petals, bokeh foreground drift, fallen petals, and grand full-canopy finale.

![Contact Sheet](./final_sheet.png)
