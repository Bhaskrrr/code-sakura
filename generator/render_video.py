"""Orchestrator: renders preview milestones or full 1080x1920 @ 30fps Code Sakura Reel."""
from __future__ import annotations

import argparse
import subprocess
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from code_script import build_timeline, export_clean_source, state_at_time
from sakura_audio import DURATION, build_sakura_audio
from sakura_renderer import FONT_SANS_BOLD_CANDS, H, W, SakuraRenderer, _resolve_font
from sakura_tree import build_sakura_scene

FPS = 30
TOTAL_FRAMES = int(round(DURATION * FPS))  # 660 frames

# Shared worker state for multiprocessing
_G_RENDERER = None
_G_EVENTS = None


def _init_worker() -> None:
    global _G_RENDERER, _G_EVENTS
    scene = build_sakura_scene()
    _G_RENDERER = SakuraRenderer(scene)
    _G_EVENTS = build_timeline()


def _render_chunk(args: tuple[int, int, str]) -> str:
    f0, f1, out_path = args
    cmd = [
        "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
        "-f", "rawvideo", "-vcodec", "rawvideo", "-pix_fmt", "rgb24",
        "-s", f"{W}x{H}", "-r", str(FPS),
        "-i", "-",
        "-c:v", "libx264", "-preset", "medium", "-crf", "16",
        "-pix_fmt", "yuv420p",
        "-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709",
        out_path,
    ]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    assert proc.stdin is not None
    t_c = time.time()
    for idx, fi in enumerate(range(f0, f1)):
        t = fi / FPS
        rgb = _G_RENDERER.render_frame(state_at_time(_G_EVENTS, t), t)
        proc.stdin.write(rgb.tobytes())
        if (idx + 1) % 55 == 0 or (idx + 1) == (f1 - f0):
            print(f"Chunk [{f0}..{f1}]: {idx + 1}/{f1 - f0} frames ({time.time() - t_c:.1f}s)", flush=True)
    proc.stdin.close()
    rc = proc.wait()
    if rc != 0:
        raise RuntimeError(f"ffmpeg chunk {out_path} failed with exit {rc}")
    return out_path


def run_preview() -> None:
    t_start = time.time()
    out_dir = ROOT / "out"
    out_dir.mkdir(parents=True, exist_ok=True)
    export_clean_source()
    scene = build_sakura_scene()
    events = build_timeline()
    renderer = SakuraRenderer(scene)

    times = [0.6, 2.5, 5.0, 6.8, 8.9, 10.7, 13.0, 15.2, 17.8, 20.8]
    tw, th = 360, 640
    cols, rows = 5, 2
    sheet = Image.new("RGB", (tw * cols, th * rows), (0, 0, 0))
    font = _resolve_font(FONT_SANS_BOLD_CANDS, 22)

    for idx, t in enumerate(times):
        t0 = time.time()
        rgb = renderer.render_frame(state_at_time(events, t), t)
        dt = time.time() - t0
        print(f"Preview t={t:5.2f}s rendered in {dt:.3f}s", flush=True)
        im = Image.fromarray(rgb, mode="RGB")
        # Save key full-res samples too!
        if t in (5.0, 8.9, 15.2, 20.8):
            im.save(out_dir / f"sample_{t:.1f}.png")
        thumb = im.resize((tw, th), Image.Resampling.LANCZOS)
        d = ImageDraw.Draw(thumb)
        d.rectangle([8, 8, 96, 36], fill=(0, 0, 0))
        d.text((14, 10), f"{t:.1f}s", font=font, fill=(255, 220, 236))
        cx = (idx % cols) * tw
        cy = (idx // cols) * th
        sheet.paste(thumb, (cx, cy))

    sheet_path = out_dir / "preview_sheet.png"
    sheet.save(sheet_path)
    print(f"Saved preview sheet: {sheet_path} (total {time.time() - t_start:.1f}s)")


def run_full(workers: int = 3) -> None:
    t_start = time.time()
    out_dir = ROOT / "out"
    out_dir.mkdir(parents=True, exist_ok=True)
    export_clean_source()
    events = build_timeline()

    print(f"Building mastered 22s audio ({TOTAL_FRAMES} video frames @ {FPS} fps)...", flush=True)
    audio_raw = out_dir / "audio_raw.wav"
    audio_master = out_dir / "audio_master.wav"
    build_sakura_audio(events, audio_raw, audio_master)

    print(f"Rendering {TOTAL_FRAMES} frames across {workers} workers...", flush=True)
    chunks_dir = out_dir / "chunks"
    chunks_dir.mkdir(parents=True, exist_ok=True)
    per = (TOTAL_FRAMES + workers - 1) // workers
    tasks = []
    for wi in range(workers):
        f0 = wi * per
        f1 = min(TOTAL_FRAMES, f0 + per)
        if f0 < f1:
            tasks.append((f0, f1, str(chunks_dir / f"chunk_{wi:02d}.mp4")))

    with ProcessPoolExecutor(max_workers=workers, initializer=_init_worker) as pool:
        chunk_paths = list(pool.map(_render_chunk, tasks))

    concat_list = chunks_dir / "list.txt"
    concat_list.write_text("\n".join(f"file '{p}'" for p in chunk_paths) + "\n", encoding="utf-8")

    final_mp4 = out_dir / "code_sakura_full.mp4"
    cmd_mux = [
        "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
        "-f", "concat", "-safe", "0", "-i", str(concat_list),
        "-i", str(audio_master),
        "-map", "0:v:0", "-map", "1:a:0",
        "-c:v", "copy",
        "-c:a", "aac", "-b:a", "192k", "-ar", "48000", "-ac", "2",
        "-shortest", "-movflags", "+faststart",
        str(final_mp4),
    ]
    subprocess.run(cmd_mux, check=True)
    print(f"DONE! {final_mp4} in {time.time() - t_start:.1f}s", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--preview", action="store_true")
    ap.add_argument("--full", action="store_true")
    ap.add_argument("--workers", type=int, default=3)
    args = ap.parse_args()
    if args.preview:
        run_preview()
    elif args.full:
        run_full(workers=args.workers)
    else:
        run_preview()
