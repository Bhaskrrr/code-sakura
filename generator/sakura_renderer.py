"""HDR linear-space 3D Sakura software renderer + macOS preview & VS Code UI compositor."""
from __future__ import annotations

import math
import os
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont
from scipy.ndimage import gaussian_filter

from code_script import (
    FILE_ACCENT,
    FILE_LANG,
    FILE_ORDER,
    FILES,
    TOKEN_COLORS,
    EditorState,
    tokenize_line,
)
from sakura_tree import SakuraSceneData

# Final 9:16 Reel dimensions
W, H = 1080, 1920

# Top macOS Preview window
WIN_X, WIN_W = 36, 1008
PREV_Y, PREV_H = 74, 1042
PREV_TITLE_H = 50
PREV_FOOT_H = 62
VP_X, VP_Y = WIN_X + 6, PREV_Y + PREV_TITLE_H
VP_W, VP_H = WIN_W - 12, PREV_H - PREV_TITLE_H - PREV_FOOT_H  # 996 x 930

# Bottom macOS VS Code Editor window
ED_Y, ED_H = 1316, 540
ED_TAB_H = 44
ED_STAT_H = 34
ED_SIDE_W = 166
ED_GUTTER_W = 54
ED_LINE_H = 31

def _resolve_font(candidates: List[str], size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    """Resolve the first available TrueType font across Linux, macOS, Windows, Android & Termux."""
    prefix = os.environ.get("PREFIX", "")
    expanded: List[str] = []
    for c in candidates:
        expanded.append(c)
        if prefix and c.startswith("/usr/"):
            expanded.append(prefix + c)
    for path in expanded:
        if Path(path).is_file():
            try:
                return ImageFont.truetype(path, size)
            except OSError:
                continue
    return ImageFont.load_default()


FONT_SANS_BOLD_CANDS = [
    "/system/fonts/SourceSansPro-Bold.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
    "/usr/share/fonts/TTF/DejaVuSans-Bold.ttf",
    "/System/Library/Fonts/Helvetica.ttc",
    "C:/Windows/Fonts/segoeuib.ttf",
    "C:/Windows/Fonts/arialbd.ttf",
]
FONT_SANS_SEMI_CANDS = [
    "/system/fonts/SourceSansPro-SemiBold.ttf",
    "/system/fonts/SourceSansPro-Bold.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
    "/usr/share/fonts/TTF/DejaVuSans-Bold.ttf",
    "/System/Library/Fonts/Helvetica.ttc",
    "C:/Windows/Fonts/seguisb.ttf",
    "C:/Windows/Fonts/arial.ttf",
]
FONT_SANS_REG_CANDS = [
    "/system/fonts/SourceSansPro-Regular.ttf",
    "/system/fonts/Roboto-Regular.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    "/usr/share/fonts/TTF/DejaVuSans.ttf",
    "/System/Library/Fonts/Helvetica.ttc",
    "C:/Windows/Fonts/segoeui.ttf",
    "C:/Windows/Fonts/arial.ttf",
]
FONT_MONO_CANDS = [
    "/usr/share/fonts/TTF/DejaVuSansMono.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf",
    "/system/fonts/DroidSansMono.ttf",
    "/System/Library/Fonts/Menlo.ttc",
    "C:/Windows/Fonts/consola.ttf",
]
FONT_MONO_BOLD_CANDS = [
    "/usr/share/fonts/TTF/DejaVuSansMono-Bold.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSansMono-Bold.ttf",
    "/system/fonts/DroidSansMono.ttf",
    "/System/Library/Fonts/Menlo.ttc",
    "C:/Windows/Fonts/consolab.ttf",
]
FONT_MONO_ITAL_CANDS = [
    "/usr/share/fonts/TTF/DejaVuSansMono-Oblique.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSansMono-Oblique.ttf",
    "/system/fonts/DroidSansMono.ttf",
    "/System/Library/Fonts/Menlo.ttc",
    "C:/Windows/Fonts/consolai.ttf",
]


def _smoothstep(edge0: float, edge1: float, x: float | np.ndarray) -> float | np.ndarray:
    t = np.clip((x - edge0) / max(edge1 - edge0, 1e-6), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def _aces_tonemap(hdr: np.ndarray) -> np.ndarray:
    """ACES Filmic curve mapping linear HDR [0..inf] to sRGB [0..1]."""
    x = np.maximum(hdr, 0.0)
    a, b, c, d, e = 2.51, 0.03, 2.43, 0.59, 0.14
    mapped = np.clip((x * (a * x + b)) / (x * (c * x + d) + e), 0.0, 1.0)
    # Linear to approximate sRGB gamma
    return np.where(mapped <= 0.0031308, mapped * 12.92, 1.055 * np.power(mapped, 1.0 / 2.4) - 0.055)


def _make_sakura_icon(size: int) -> Image.Image:
    """Render a crisp 4x-supersampled lush rounded 5-petal sakura blossom icon."""
    ss = size * 4
    img = Image.new("RGBA", (ss, ss), (0, 0, 0, 0))
    d = ImageDraw.Draw(img)
    cx, cy = ss * 0.5, ss * 0.5
    outer_r = ss * 0.45
    for k in range(5):
        a0 = -math.pi * 0.5 + k * (2.0 * math.pi / 5.0)
        pts = []
        for s in range(36):
            u = s / 35.0
            ang = a0 + (u - 0.5) * 1.12
            t = abs(u - 0.5) * 2.0
            notch = 0.80 + 0.20 * math.sin(min(1.0, t / 0.30) * math.pi * 0.5) if t < 0.30 else 1.0
            env = math.sin(u * math.pi) ** 0.36
            r = outer_r * env * notch
            pts.append((cx + math.cos(ang) * r, cy + math.sin(ang) * r))
        d.polygon(pts, fill=(255, 166, 202, 255))
        pts_in = []
        for s in range(26):
            u = s / 25.0
            ang = a0 + (u - 0.5) * 0.86
            env = math.sin(u * math.pi) ** 0.55
            r = outer_r * 0.72 * env
            pts_in.append((cx + math.cos(ang) * r, cy + math.sin(ang) * r))
        d.polygon(pts_in, fill=(255, 222, 236, 220))
    d.ellipse([cx - ss * 0.085, cy - ss * 0.085, cx + ss * 0.085, cy + ss * 0.085], fill=(214, 66, 120, 255))
    for k in range(10):
        ang = k * (2.0 * math.pi / 10.0) + 0.15
        rl = ss * (0.165 if k % 2 == 0 else 0.125)
        x2, y2 = cx + math.cos(ang) * rl, cy + math.sin(ang) * rl
        d.line([(cx, cy), (x2, y2)], fill=(255, 214, 228, 230), width=max(2, ss // 64))
        d.ellipse([x2 - ss * 0.022, y2 - ss * 0.022, x2 + ss * 0.022, y2 + ss * 0.022], fill=(255, 228, 148, 255))
    return img.resize((size, size), Image.Resampling.LANCZOS)


def _make_sprite_bank() -> Dict[str, List[np.ndarray]]:
    """Build anti-aliased float32 alpha sprites for 5-petal flowers, tufts & tumbling petals."""
    bank: Dict[str, List[np.ndarray]] = {"flower": [], "tuft": [], "petal": [], "disc": []}

    # 5-petal notched sakura flower (greyscale mask + slight center shade) at 6 rotations
    for rot_i in range(6):
        sz = 64
        img = Image.new("RGBA", (sz, sz), (0, 0, 0, 0))
        d = ImageDraw.Draw(img)
        cx, cy = sz * 0.5, sz * 0.5
        a_off = rot_i * (2.0 * math.pi / 30.0)
        for k in range(5):
            a0 = a_off + k * (2.0 * math.pi / 5.0)
            pts = []
            for s in range(22):
                u = s / 21.0
                ang = a0 + (u - 0.5) * 0.94
                t = abs(u - 0.5) * 2.0
                notch = 0.72 + 0.28 * (t / 0.36) if t < 0.36 else 1.0
                r = 28.0 * (math.sin(u * math.pi) ** 0.58) * notch
                pts.append((cx + math.cos(ang) * r, cy + math.sin(ang) * r))
            d.polygon(pts, fill=(255, 255, 255, 235))
        # Subtle darker stamen pinpoint so flowers read distinctly!
        d.ellipse([cx - 4.5, cy - 4.5, cx + 4.5, cy + 4.5], fill=(205, 110, 145, 255))
        arr = np.array(img, dtype=np.float32) / 255.0
        # RGB tint multiplier + alpha
        bank["flower"].append(arr)

    # Soft painterly tuft (overlapping 3 soft petals)
    for rot_i in range(4):
        sz = 48
        img = Image.new("L", (sz, sz), 0)
        d = ImageDraw.Draw(img)
        cx, cy = sz * 0.5, sz * 0.5
        a_off = rot_i * 0.8
        for k in range(3):
            a = a_off + k * 2.094
            ox, oy = cx + math.cos(a) * 6.0, cy + math.sin(a) * 6.0
            d.ellipse([ox - 13, oy - 13, ox + 13, oy + 13], fill=195)
        img = img.filter(ImageFilter.GaussianBlur(2.2))
        bank["tuft"].append(np.array(img, dtype=np.float32) / 255.0)

    # Curved notched falling single petal at 12 foreshortened tumble shapes
    for k in range(12):
        sz = 44
        img = Image.new("L", (sz, sz), 0)
        d = ImageDraw.Draw(img)
        cx, cy = sz * 0.5, sz * 0.5
        ang = k * math.pi / 6.0
        aspect = 0.34 + 0.54 * abs(math.cos(k * 1.13))  # 3D tilt illusion!
        pts = []
        for s in range(26):
            u = s / 25.0
            th = u * 2.0 * math.pi
            # Teardrop with notched tip
            px = math.cos(th) * 15.0
            py = math.sin(th) * 15.0 * aspect
            if px > 6.0:
                py *= 0.86
                if abs(th) < 0.35 or abs(th - 2 * math.pi) < 0.35:
                    px -= 2.8
            rx = px * math.cos(ang) - py * math.sin(ang)
            ry = px * math.sin(ang) + py * math.cos(ang)
            pts.append((cx + rx, cy + ry))
        d.polygon(pts, fill=245)
        img = img.filter(ImageFilter.GaussianBlur(0.5))
        bank["petal"].append(np.array(img, dtype=np.float32) / 255.0)

    # Soft bokeh/glow disc
    yy, xx = np.mgrid[-16:16, -16:16].astype(np.float32) / 15.0
    rr = np.sqrt(xx * xx + yy * yy)
    disc = np.clip(1.0 - rr, 0.0, 1.0) ** 1.8
    bokeh = np.clip(1.0 - np.abs(rr - 0.55) / 0.45, 0.0, 1.0) * 0.32 + np.clip(1.0 - rr, 0.0, 1.0) ** 1.2 * 0.68
    bank["disc"] = [disc.astype(np.float32), bokeh.astype(np.float32)]
    return bank


def _splat_alpha_rgb(
    canvas: np.ndarray,
    cx: int,
    cy: int,
    sprite: np.ndarray,
    color: np.ndarray,
    alpha_scale: float,
    additive: bool = False,
) -> None:
    """Fast clipped numpy splat for 2D alpha mask or 4ch RGBA tint sprite."""
    ch, cw, _ = canvas.shape
    sh, sw = sprite.shape[:2]
    hh, hw = sh // 2, sw // 2
    x0, y0 = cx - hw, cy - hh
    x1, y1 = x0 + sw, y0 + sh
    if x1 <= 0 or y1 <= 0 or x0 >= cw or y0 >= ch:
        return
    sx0 = max(0, -x0)
    sy0 = max(0, -y0)
    sx1 = sw - max(0, x1 - cw)
    sy1 = sh - max(0, y1 - ch)
    dx0, dy0 = max(0, x0), max(0, y0)
    dx1, dy1 = min(cw, x1), min(ch, y1)

    roi = canvas[dy0:dy1, dx0:dx1]
    if sprite.ndim == 3:
        a = sprite[sy0:sy1, sx0:sx1, 3:4] * alpha_scale
        src = sprite[sy0:sy1, sx0:sx1, :3] * color[None, None, :]
    else:
        a = sprite[sy0:sy1, sx0:sx1, None] * alpha_scale
        src = color[None, None, :]
    if additive:
        roi += src * a
    else:
        roi[:] = roi * (1.0 - a) + src * a


def _draw_rounded_border(draw: ImageDraw.ImageDraw, box: Tuple[int, int, int, int], r: int, fill, outline, width: int = 1) -> None:
    draw.rounded_rectangle(box, radius=r, fill=fill, outline=outline, width=width)


class SakuraRenderer:
    def __init__(self, scene: SakuraSceneData):
        self.scene = scene
        self.fonts = {
            "title": _resolve_font(FONT_SANS_SEMI_CANDS, 23),
            "title_sm": _resolve_font(FONT_SANS_REG_CANDS, 19),
            "caption": _resolve_font(FONT_SANS_BOLD_CANDS, 46),
            "foot": _resolve_font(FONT_SANS_SEMI_CANDS, 19),
            "foot_mono": _resolve_font(FONT_MONO_CANDS, 18),
            "tab": _resolve_font(FONT_SANS_SEMI_CANDS, 20),
            "exp_hdr": _resolve_font(FONT_SANS_SEMI_CANDS, 15),
            "exp_item": _resolve_font(FONT_SANS_REG_CANDS, 19),
            "code": _resolve_font(FONT_MONO_CANDS, 19),
            "code_bold": _resolve_font(FONT_MONO_BOLD_CANDS, 19),
            "code_ital": _resolve_font(FONT_MONO_ITAL_CANDS, 19),
            "ln": _resolve_font(FONT_MONO_CANDS, 17),
            "stat": _resolve_font(FONT_MONO_CANDS, 16),
        }
        self.sakura_icon = _make_sakura_icon(46)
        self.sprites = _make_sprite_bank()

        # Precompute scaled sprite mip cache to make 19k blossoms ultra fast!
        self._flower_mips: Dict[Tuple[int, int], np.ndarray] = {}
        self._tuft_mips: Dict[Tuple[int, int], np.ndarray] = {}
        self._petal_mips: Dict[Tuple[int, int], np.ndarray] = {}
        self._disc_mips: Dict[Tuple[int, int], np.ndarray] = {}
        for sz in (6, 8, 10, 12, 15, 18, 22, 26, 32):
            for ri, sp in enumerate(self.sprites["flower"]):
                im = Image.fromarray((np.clip(sp, 0, 1) * 255).astype(np.uint8), mode="RGBA").resize((sz, sz), Image.Resampling.BILINEAR)
                self._flower_mips[(ri, sz)] = np.array(im, dtype=np.float32) / 255.0
            for ri, sp in enumerate(self.sprites["tuft"]):
                im = Image.fromarray((np.clip(sp, 0, 1) * 255).astype(np.uint8), mode="L").resize((sz, sz), Image.Resampling.BILINEAR)
                self._tuft_mips[(ri, sz)] = np.array(im, dtype=np.float32) / 255.0
        for sz in (6, 8, 10, 12, 15, 18, 22, 28, 36, 48):
            for ri, sp in enumerate(self.sprites["petal"]):
                im = Image.fromarray((np.clip(sp, 0, 1) * 255).astype(np.uint8), mode="L").resize((sz, sz), Image.Resampling.BILINEAR)
                self._petal_mips[(ri, sz)] = np.array(im, dtype=np.float32) / 255.0
        for sz in (8, 12, 18, 26, 36, 52):
            for di, sp in enumerate(self.sprites["disc"]):
                im = Image.fromarray((np.clip(sp, 0, 1) * 255).astype(np.uint8), mode="L").resize((sz, sz), Image.Resampling.BILINEAR)
                self._disc_mips[(di, sz)] = np.array(im, dtype=np.float32) / 255.0

        # Precompute static tokenized lines for all 3 files
        self.tokenized: Dict[str, List[List[Tuple[str, str]]]] = {
            fname: [tokenize_line(fname, ln) for ln in content.split("\n")]
            for fname, content in FILES.items()
        }

        # Precompute background base frame (dark OLED obsidian gradient + window shells + caption)
        self.base_frame = self._build_base_frame()
        # Precompute rounded-corner mask for viewport paste
        vp_mask = Image.new("L", (VP_W, VP_H), 255)
        self.vp_mask = vp_mask
        # Precompute subtle film grain pattern (re-shifted per frame)
        g_rng = np.random.default_rng(4242)
        self._grain = g_rng.normal(0.0, 0.0045, size=(VP_H, VP_W, 1)).astype(np.float32)
        # Precompute viewport coordinate grids for curved horizon / sky / reflection vignette
        yy, xx = np.mgrid[0:VP_H, 0:VP_W].astype(np.float32)
        self._u = (xx - VP_W * 0.5) / (VP_W * 0.5)
        self._v = (yy - VP_H * 0.5) / (VP_H * 0.5)
        self._yy = yy

        # Precompute branch local orthonormal frames for 3D cylindrical wireframe rings!
        n_b = len(scene.branches)
        self._b_u = np.zeros((n_b, 3), dtype=np.float32)
        self._b_v = np.zeros((n_b, 3), dtype=np.float32)
        for i in range(n_b):
            d = scene.branch_p1[i] - scene.branch_p0[i]
            dn = np.linalg.norm(d)
            d = d / max(dn, 1e-6)
            ref = np.array([1.0, 0.0, 0.0], dtype=np.float32) if abs(d[0]) < 0.8 else np.array([0.0, 0.0, 1.0], dtype=np.float32)
            u = np.cross(d, ref)
            u /= max(np.linalg.norm(u), 1e-6)
            v = np.cross(d, u)
            v /= max(np.linalg.norm(v), 1e-6)
            self._b_u[i] = u
            self._b_v[i] = v

    def _build_base_frame(self) -> Image.Image:
        # Subtle radial dark obsidian background (no flat banding)
        yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
        nx = (xx - W * 0.5) / (W * 0.6)
        ny = (yy - H * 0.42) / (H * 0.6)
        rad = np.sqrt(nx * nx + ny * ny)
        vig = np.clip(1.0 - 0.55 * rad, 0.0, 1.0)
        bg = np.zeros((H, W, 3), dtype=np.float32)
        bg[..., 0] = 5.0 + 7.5 * vig
        bg[..., 1] = 5.0 + 6.5 * vig
        bg[..., 2] = 8.0 + 11.5 * vig
        img = Image.fromarray(np.clip(bg, 0, 255).astype(np.uint8), mode="RGB").convert("RGBA")

        # Soft outer drop shadows behind both windows
        shadow = Image.new("RGBA", (W, H), (0, 0, 0, 0))
        sd = ImageDraw.Draw(shadow)
        sd.rounded_rectangle([WIN_X - 4, PREV_Y + 8, WIN_X + WIN_W + 4, PREV_Y + PREV_H + 14], radius=26, fill=(0, 0, 0, 165))
        sd.rounded_rectangle([WIN_X - 4, ED_Y + 8, WIN_X + WIN_W + 4, ED_Y + ED_H + 14], radius=26, fill=(0, 0, 0, 165))
        shadow = shadow.filter(ImageFilter.GaussianBlur(18))
        img = Image.alpha_composite(img, shadow)

        d = ImageDraw.Draw(img)

        # --- Top Preview Window Shell ---
        _draw_rounded_border(d, (WIN_X, PREV_Y, WIN_X + WIN_W, PREV_Y + PREV_H), 22, (11, 12, 18, 255), (255, 255, 255, 26), width=2)
        # Subtle divider under title bar & above footer
        d.line([(WIN_X + 2, PREV_Y + PREV_TITLE_H), (WIN_X + WIN_W - 2, PREV_Y + PREV_TITLE_H)], fill=(255, 255, 255, 18), width=1)
        d.line([(WIN_X + 2, PREV_Y + PREV_H - PREV_FOOT_H), (WIN_X + WIN_W - 2, PREV_Y + PREV_H - PREV_FOOT_H)], fill=(255, 255, 255, 18), width=1)
        # Black preview canvas backdrop
        d.rectangle([VP_X, VP_Y, VP_X + VP_W, VP_Y + VP_H], fill=(2, 2, 5, 255))

        # macOS traffic lights (preview)
        for i, col in enumerate([(255, 95, 87), (254, 188, 46), (40, 200, 64)]):
            cx = WIN_X + 30 + i * 26
            cy = PREV_Y + PREV_TITLE_H // 2
            d.ellipse([cx - 8, cy - 8, cx + 8, cy + 8], fill=col)

        # Right-side localhost label
        f_sm = self.fonts["title_sm"]
        lh_txt = "localhost:5173"
        tw = d.textlength(lh_txt, font=f_sm)
        d.text((WIN_X + WIN_W - 24 - tw, PREV_Y + 14), lh_txt, font=f_sm, fill=(108, 114, 134, 255))

        # --- Middle Caption ("POV: your imagination grows a sakura / out of code. 🌸") ---
        f_cap = self.fonts["caption"]
        l1 = "POV: your imagination grows a sakura"
        l2 = "out of code."
        w1 = d.textlength(l1, font=f_cap)
        d.text(((W - w1) * 0.5, 1152), l1, font=f_cap, fill=(247, 248, 252, 255))

        w2 = d.textlength(l2, font=f_cap)
        gap = 12
        tot_w = w2 + gap + self.sakura_icon.width
        x2 = (W - tot_w) * 0.5
        y2 = 1212
        d.text((x2, y2), l2, font=f_cap, fill=(247, 248, 252, 255))
        # Subtle glow under sakura icon
        icon_x = int(x2 + w2 + gap)
        icon_y = int(y2 + 6)
        glow_layer = Image.new("RGBA", (W, H), (0, 0, 0, 0))
        gd = ImageDraw.Draw(glow_layer)
        gd.ellipse([icon_x - 8, icon_y - 8, icon_x + 54, icon_y + 54], fill=(255, 150, 195, 75))
        glow_layer = glow_layer.filter(ImageFilter.GaussianBlur(12))
        img = Image.alpha_composite(img, glow_layer)
        img.alpha_composite(self.sakura_icon, (icon_x, icon_y))

        # --- Bottom VS Code Editor Window Shell ---
        d = ImageDraw.Draw(img)
        _draw_rounded_border(d, (WIN_X, ED_Y, WIN_X + WIN_W, ED_Y + ED_H), 22, (16, 17, 26, 255), (255, 255, 255, 28), width=2)
        # Tab bar background
        d.rounded_rectangle([WIN_X + 2, ED_Y + 2, WIN_X + WIN_W - 2, ED_Y + ED_TAB_H], radius=20, fill=(13, 14, 21, 255))
        d.rectangle([WIN_X + 2, ED_Y + 24, WIN_X + WIN_W - 2, ED_Y + ED_TAB_H], fill=(13, 14, 21, 255))
        d.line([(WIN_X + 2, ED_Y + ED_TAB_H), (WIN_X + WIN_W - 2, ED_Y + ED_TAB_H)], fill=(255, 255, 255, 20), width=1)
        # Explorer sidebar background
        d.rectangle([WIN_X + 2, ED_Y + ED_TAB_H + 1, WIN_X + ED_SIDE_W, ED_Y + ED_H - ED_STAT_H], fill=(11, 12, 18, 255))
        d.line([(WIN_X + ED_SIDE_W, ED_Y + ED_TAB_H), (WIN_X + ED_SIDE_W, ED_Y + ED_H - ED_STAT_H)], fill=(255, 255, 255, 18), width=1)
        # Status bar background
        d.line([(WIN_X + 2, ED_Y + ED_H - ED_STAT_H), (WIN_X + WIN_W - 2, ED_Y + ED_H - ED_STAT_H)], fill=(255, 255, 255, 18), width=1)
        d.rectangle([WIN_X + 2, ED_Y + ED_H - ED_STAT_H + 1, WIN_X + WIN_W - 2, ED_Y + ED_H - 18], fill=(11, 12, 18, 255))
        d.rounded_rectangle([WIN_X + 2, ED_Y + ED_H - ED_STAT_H + 1, WIN_X + WIN_W - 2, ED_Y + ED_H - 2], radius=20, fill=(11, 12, 18, 255))
        # macOS traffic lights (editor)
        for i, col in enumerate([(255, 95, 87), (254, 188, 46), (40, 200, 64)]):
            cx = WIN_X + 28 + i * 24
            cy = ED_Y + ED_TAB_H // 2
            d.ellipse([cx - 7, cy - 7, cx + 7, cy + 7], fill=col)

        # Sidebar EXPLORER header
        d.text((WIN_X + 20, ED_Y + ED_TAB_H + 18), "EXPLORER", font=self.fonts["exp_hdr"], fill=(116, 124, 150, 255))
        return img

    def _camera(self, t: float) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, float]:
        """Smooth cinematic camera choreography framing seed -> wide wireframe -> full dome -> petal vortex."""
        g_pull = _smoothstep(0.0, 6.2, t)
        g_fin = _smoothstep(15.2, 21.6, t)
        dist = 10.8 + 3.6 * g_pull + 1.45 * _smoothstep(7.0, 14.0, t) + 0.75 * g_fin
        look_y = 1.25 + 1.68 * g_pull + 0.28 * _smoothstep(8.0, 14.0, t) - 0.10 * g_fin

        az = -0.28 + 0.064 * t + 0.12 * math.sin(t * 0.24)
        el = 0.20 - 0.065 * g_pull + 0.028 * math.sin(t * 0.31)
        target = np.array([0.0, look_y, 0.0], dtype=np.float32)
        cam_pos = np.array([
            dist * math.cos(el) * math.sin(az),
            look_y + dist * math.sin(el) + 0.15,
            dist * math.cos(el) * math.cos(az),
        ], dtype=np.float32)

        fwd = target - cam_pos
        fwd /= max(np.linalg.norm(fwd), 1e-6)
        up_w = np.array([0.0, 1.0, 0.0], dtype=np.float32)
        right = np.cross(fwd, up_w)
        right /= max(np.linalg.norm(right), 1e-6)
        up = np.cross(right, fwd)
        fov_deg = 42.0
        focal = (VP_H * 0.5) / math.tan(math.radians(fov_deg * 0.5))
        return cam_pos, fwd, right, up, target, focal

    def _project(
        self,
        pts: np.ndarray,
        cam_pos: np.ndarray,
        fwd: np.ndarray,
        right: np.ndarray,
        up: np.ndarray,
        focal: float,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        rel = pts - cam_pos[None, :]
        cz = rel @ fwd
        cx = rel @ right
        cy = rel @ up
        safe_z = np.maximum(cz, 0.15)
        sx = VP_W * 0.5 + (cx / safe_z) * focal
        sy = VP_H * 0.5 - (cy / safe_z) * focal
        return sx, sy, cz

    def _render_3d_viewport(self, t: float) -> Image.Image:
        """Render the 996x930 HDR linear 3D scene with glow, reflections, bark, blossoms & petals."""
        sc = self.scene
        cam_pos, fwd, right, up, _, focal = self._camera(t)

        # Phase timing controls (22.0s total)
        skel_p = float(np.clip((t - 0.15) / 6.35, 0.0, 1.0))          # 0.15 -> 6.50s skeleton grows!
        wood_wave = float(_smoothstep(7.25, 10.15, t))                # 7.25 -> 10.15s upward solid wave (-0.05..1.18)
        wood_y_norm = -0.10 + 1.28 * wood_wave
        bloom_wave = float(_smoothstep(11.15, 14.85, t))              # 11.15 -> 14.85s radial bloom eruption!
        buds_vis = float(_smoothstep(9.55, 11.05, t) * (1.0 - _smoothstep(11.9, 13.6, t)))
        petal_storm = float(_smoothstep(15.3, 17.5, t))
        sky_mix = float(_smoothstep(6.9, 9.6, t))
        pink_ambient = float(_smoothstep(11.1, 14.4, t))
        wire_fade = float(1.0 - _smoothstep(8.2, 10.5, t))
        ring_fade = float(1.0 - _smoothstep(6.9, 8.6, t))

        # --- 1. Curved Night Sky & Horizon Dome ---
        hdr = np.zeros((VP_H, VP_W, 3), dtype=np.float32)
        # Subtle curved horizon matching the reference's planet-like dark ground arc!
        ground_y_center = VP_H * 0.72 + 25.0 * (cam_pos[1] - 2.65)
        horiz_curve = ground_y_center + 44.0 * (self._u ** 2)
        is_ground = self._yy > horiz_curve

        # Sky subtle deep indigo/plum tint emerging in Act II–IV
        sky_grad = np.clip(1.0 - self._yy / max(ground_y_center, 1.0), 0.0, 1.0)
        hdr[..., 0] = 0.002 + sky_mix * (0.003 + 0.012 * (1.0 - sky_grad) ** 2.2) + pink_ambient * 0.022 * np.exp(-((self._u) ** 2) * 1.4 - ((self._yy - horiz_curve) / 240.0) ** 2)
        hdr[..., 1] = 0.002 + sky_mix * (0.003 + 0.006 * (1.0 - sky_grad) ** 2.5) + pink_ambient * 0.005 * np.exp(-((self._u) ** 2) * 1.4 - ((self._yy - horiz_curve) / 240.0) ** 2)
        hdr[..., 2] = 0.004 + sky_mix * (0.007 + 0.013 * (1.0 - sky_grad) ** 2.0) + pink_ambient * 0.012 * np.exp(-((self._u) ** 2) * 1.4 - ((self._yy - horiz_curve) / 240.0) ** 2)

        # Ground subtle obsidian warmth emerging in Act II–IV
        g_depth = np.clip((self._yy - horiz_curve) / 260.0, 0.0, 1.0)
        g_rad = np.exp(-0.5 * (self._u ** 2) * 2.2)
        g_col_r = (0.012 + 0.010 * pink_ambient) * sky_mix * (1.0 - 0.55 * g_depth) * (0.45 + 0.55 * g_rad)
        g_col_g = (0.007 + 0.003 * pink_ambient) * sky_mix * (1.0 - 0.55 * g_depth) * (0.45 + 0.55 * g_rad)
        g_col_b = (0.008 + 0.008 * pink_ambient) * sky_mix * (1.0 - 0.55 * g_depth) * (0.45 + 0.55 * g_rad)
        hdr[is_ground, 0] = g_col_r[is_ground]
        hdr[is_ground, 1] = g_col_g[is_ground]
        hdr[is_ground, 2] = g_col_b[is_ground]

        # Soft emerald atmospheric aura during Skeleton phase
        em_aura = float(_smoothstep(0.15, 3.0, t) * (1.0 - _smoothstep(6.2, 9.2, t)))
        if em_aura > 0.01:
            e_dist2 = (self._u * 1.05) ** 2 + ((self._v + 0.05) * 1.05) ** 2
            halo = np.exp(-e_dist2 * 2.5) * em_aura * 0.040
            hdr[..., 0] += halo * 0.14
            hdr[..., 1] += halo * 0.92
            hdr[..., 2] += halo * 0.48

        # Twinkling stars in sky dome (Act II–IV)
        if sky_mix > 0.02:
            s_pts = cam_pos[None, :] + sc.star_dir * 45.0
            sx, sy, sz = self._project(s_pts, cam_pos, fwd, right, up, focal)
            vis = (sz > 1.0) & (sx >= 2) & (sx < VP_W - 2) & (sy >= 2) & (sy < VP_H - 2)
            for idx in np.nonzero(vis)[0]:
                px, py = int(sx[idx]), int(sy[idx])
                if py >= horiz_curve[py, px]:
                    continue
                tw = 0.55 + 0.45 * math.sin(t * 2.4 + float(sc.star_phase[idx]))
                br = float(sc.star_bright[idx]) * sky_mix * tw * 0.85
                col_s = np.array([br * 0.95, br * 0.92, br * 1.05], dtype=np.float32)
                hdr[py, px] += col_s
                if br > 0.42:
                    hdr[py - 1:py + 2, px - 1:px + 2] += col_s * 0.25

        # Separate tree/particle HDR buffer so we can create a **mirror-glossy ground reflection**!
        tree_hdr = np.zeros((VP_H, VP_W, 3), dtype=np.float32)
        wire_img = Image.new("RGB", (VP_W, VP_H), (0, 0, 0))
        wd = ImageDraw.Draw(wire_img)
        bark_img = Image.new("RGBA", (VP_W, VP_H), (0, 0, 0, 0))
        bd = ImageDraw.Draw(bark_img)

        # --- 2. Ground Magic Ring + Sprout Seed Core (Act I) ---
        if ring_fade > 0.01:
            ring_p = float(_smoothstep(0.0, 1.1, t))
            n_seg = 96
            n_draw = max(2, int(n_seg * ring_p))
            angs = np.linspace(0.0, 2.0 * math.pi * ring_p, n_draw, dtype=np.float32)
            ring_pts = np.stack([np.cos(angs) * 2.85, np.full_like(angs, 0.02), np.sin(angs) * 2.85], axis=1)
            rx, ry, rz = self._project(ring_pts, cam_pos, fwd, right, up, focal)
            g_ring = int(np.clip(225 * ring_fade, 0, 255))
            pts_2d = [(float(rx[i]), float(ry[i])) for i in range(n_draw) if rz[i] > 0.2]
            if len(pts_2d) > 2:
                wd.line(pts_2d, fill=(int(95 * ring_fade), g_ring, int(145 * ring_fade)), width=2)
            # Subtle outer astrolabe tick marks rotating slowly (holographic code feel!)
            if ring_p > 0.25:
                n_ticks = 36
                t_a = np.linspace(0.0, 2.0 * math.pi, n_ticks, endpoint=False, dtype=np.float32) + t * 0.12
                r_in = 2.94
                r_out = np.where((np.arange(n_ticks) % 3) == 0, 3.16, 3.04).astype(np.float32)
                p_in = np.stack([np.cos(t_a) * r_in, np.full_like(t_a, 0.02), np.sin(t_a) * r_in], axis=1)
                p_out = np.stack([np.cos(t_a) * r_out, np.full_like(t_a, 0.02), np.sin(t_a) * r_out], axis=1)
                ix, iy, iz = self._project(p_in, cam_pos, fwd, right, up, focal)
                ox, oy, oz = self._project(p_out, cam_pos, fwd, right, up, focal)
                t_alpha = ring_fade * _smoothstep(0.25, 0.95, ring_p) * 0.65
                tcol = (int(80 * t_alpha), int(230 * t_alpha), int(145 * t_alpha))
                for ti in range(n_ticks):
                    if iz[ti] > 0.2 and oz[ti] > 0.2:
                        wd.line([(float(ix[ti]), float(iy[ti])), (float(ox[ti]), float(oy[ti]))], fill=tcol, width=1)
            # Subtle inner pulse ring
            if t < 3.4:
                pr = 0.2 + ((t * 1.15) % 2.4)
                p_fade = max(0.0, 1.0 - pr / 2.6) * ring_fade
                pa = np.linspace(0.0, 2.0 * math.pi, 64, dtype=np.float32)
                p_pts = np.stack([np.cos(pa) * pr, np.full_like(pa, 0.02), np.sin(pa) * pr], axis=1)
                px, py, pz = self._project(p_pts, cam_pos, fwd, right, up, focal)
                pl = [(float(px[i]), float(py[i])) for i in range(64) if pz[i] > 0.2]
                if len(pl) > 2:
                    wd.line(pl, fill=(int(70 * p_fade), int(235 * p_fade), int(140 * p_fade)), width=1)

            # Luminous seed sprout pulsing at root center before trunk bursts up!
            seed_glow = float(_smoothstep(0.05, 0.5, t) * (1.0 - _smoothstep(1.6, 2.8, t)))
            if seed_glow > 0.02:
                sp0 = np.array([[0.0, 0.20 + 0.14 * math.sin(t * 3.0), 0.0]], dtype=np.float32)
                spx, spy, spz = self._project(sp0, cam_pos, fwd, right, up, focal)
                if spz[0] > 0.2:
                    scol = np.array([0.45, 1.8, 0.95], dtype=np.float32) * seed_glow
                    _splat_alpha_rgb(tree_hdr, int(spx[0]), int(spy[0]), self._disc_mips[(0, 52)], scol, 0.95, additive=True)
                    _splat_alpha_rgb(tree_hdr, int(spx[0]), int(spy[0]), self._disc_mips[(0, 18)], scol * 1.4, 1.0, additive=True)

        # --- 3. Rocks (wireframe in Act I -> faceted basalt stone in Act II–IV) ---
        rock_order_entries = []
        for rk in sc.rocks:
            d_cam = float(np.linalg.norm(rk.center - cam_pos))
            rock_order_entries.append((d_cam, rk))
        rock_order_entries.sort(key=lambda x: -x[0])

        for _, rk in rock_order_entries:
            rvx, rvy, rvz = self._project(rk.verts, cam_pos, fwd, right, up, focal)
            rock_vis = float(_smoothstep(0.18 + rk.dist_norm * 0.45, 0.55 + rk.dist_norm * 0.45, t))
            if rock_vis <= 0.02:
                continue
            rock_solid = float(_smoothstep(0.0 + rk.dist_norm * 0.12, 0.16 + rk.dist_norm * 0.12, wood_wave))
            # Wireframe edges
            if rock_solid < 0.98 or wire_fade > 0.02:
                wa = rock_vis * (1.0 - rock_solid * 0.85) * max(wire_fade, 1.0 - rock_solid)
                c_r = int(np.clip(85 * wa, 0, 255))
                c_g = int(np.clip(235 * wa, 0, 255))
                c_b = int(np.clip(145 * wa, 0, 255))
                if c_g > 6:
                    for u_i, v_i in rk.edges:
                        if rvz[u_i] > 0.2 and rvz[v_i] > 0.2:
                            wd.line([(float(rvx[u_i]), float(rvy[u_i])), (float(rvx[v_i]), float(rvy[v_i]))], fill=(c_r, c_g, c_b), width=1)
            # Solid faceted basalt rock faces
            if rock_solid > 0.02:
                light_dir = np.array([0.32, 0.82, 0.45], dtype=np.float32)
                light_dir /= np.linalg.norm(light_dir)
                # Back-face sort & draw
                f_depths = []
                for fi, (a, b, c) in enumerate(rk.faces):
                    fc = (rk.verts[a] + rk.verts[b] + rk.verts[c]) / 3.0
                    if np.dot(rk.normals[fi], cam_pos - fc) < -0.05:
                        continue
                    fd = float(np.mean(rvz[[a, b, c]]))
                    f_depths.append((fd, fi, a, b, c))
                f_depths.sort(key=lambda x: -x[0])
                alpha_rk = int(np.clip(rock_solid * 255, 0, 255))
                for _, fi, a, b, c in f_depths:
                    nrm = rk.normals[fi]
                    ndl = max(0.0, float(np.dot(nrm, light_dir)))
                    rim = max(0.0, float(nrm[1])) * 0.45
                    # Cool slate stone picking up subtle sakura rose bounce light!
                    base_lum = 0.14 + 0.34 * ndl + 0.12 * rim + rk.shade_bias * 0.25
                    rr = base_lum * (1.02 + 0.48 * pink_ambient * rim)
                    gg = base_lum * (0.94 + 0.12 * pink_ambient * rim)
                    bb = base_lum * (1.06 + 0.30 * pink_ambient * rim)
                    col_f = (
                        int(np.clip(rr * 210, 0, 255)),
                        int(np.clip(gg * 200, 0, 255)),
                        int(np.clip(bb * 222, 0, 255)),
                        alpha_rk,
                    )
                    bd.polygon([
                        (float(rvx[a]), float(rvy[a])),
                        (float(rvx[b]), float(rvy[b])),
                        (float(rvx[c]), float(rvy[c])),
                    ], fill=col_f)

        # --- 4. Tree Branches: 3D Wireframe Lattice + Shaded Solid Cherry Bark ---
        p0x, p0y, p0z = self._project(sc.branch_p0, cam_pos, fwd, right, up, focal)
        p1x, p1y, p1z = self._project(sc.branch_p1, cam_pos, fwd, right, up, focal)
        mid_z = 0.5 * (p0z + p1z)
        order_b = np.argsort(-mid_z)

        # Gentle breeze sway on upper outer limbs during Bloom & Petals!
        sway_amp = (0.045 * bloom_wave + 0.065 * petal_storm) * math.sin(t * 1.15)
        sun_l = np.array([0.32, 0.78, 0.52], dtype=np.float32)
        sun_l /= np.linalg.norm(sun_l)

        active_tips_x: List[int] = []
        active_tips_y: List[int] = []

        for bi in order_b:
            gs = float(sc.branch_gs[bi])
            ge = float(sc.branch_ge[bi])
            if skel_p < gs:
                continue
            grow_u = float(np.clip((skel_p - gs) / max(ge - gs, 1e-4), 0.0, 1.0))
            if mid_z[bi] < 0.35:
                continue

            depth = int(sc.branch_depth[bi])
            hn = float(sc.branch_hn[bi])
            p0 = sc.branch_p0[bi].copy()
            p1 = sc.branch_p1[bi].copy()
            if sway_amp != 0.0 and depth in (2, 3, 4):
                w0 = max(0.0, p0[1] - 2.3) * 0.06
                w1 = max(0.0, p1[1] - 2.3) * 0.06
                p0[0] += sway_amp * w0 * (1.0 + 0.4 * math.sin(t * 0.9 + sc.branch_seed[bi]))
                p1[0] += sway_amp * w1 * (1.0 + 0.4 * math.sin(t * 0.9 + sc.branch_seed[bi]))

            p1_cur = p0 + (p1 - p0) * grow_u
            r0 = float(sc.branch_r0[bi])
            r1 = float(sc.branch_r0[bi] + (sc.branch_r1[bi] - sc.branch_r0[bi]) * grow_u)

            # Solidification wave factor [0=wireframe, 1=solid wood]
            solid_f = float(_smoothstep(hn - 0.08, hn + 0.06, wood_y_norm))

            # Project endpoints
            pts2 = np.stack([p0, p1_cur], axis=0)
            sx, sy, sz = self._project(pts2, cam_pos, fwd, right, up, focal)
            x0, y0, z0 = float(sx[0]), float(sy[0]), float(sz[0])
            x1, y1, z1 = float(sx[1]), float(sy[1]), float(sz[1])
            if z0 < 0.3 or z1 < 0.3:
                continue

            # Track luminous growing tip sparks during Skeleton!
            if 0.05 < grow_u < 0.99 and depth <= 3 and t < 7.1:
                active_tips_x.append(int(x1))
                active_tips_y.append(int(y1))

            # --- Wireframe Cylinder Mesh (trunk, roots & primary/secondary boughs) ---
            if solid_f < 0.96:
                wf_a = (1.0 - solid_f)
                # Seam highlight right where wood solidification wave crosses!
                wave_spark = math.exp(-((hn - wood_y_norm) / 0.045) ** 2) if 0.01 < wood_wave < 0.99 else 0.0
                if depth in (0, 1, 5) or (depth == 2 and r0 > 0.04):
                    n_rings = 3 if depth == 0 else 2
                    n_merid = 10 if depth == 0 else (8 if depth == 1 else 6)
                    u_ax = self._b_u[bi]
                    v_ax = self._b_v[bi]
                    ang_m = np.linspace(0.0, 2.0 * math.pi, n_merid, endpoint=False, dtype=np.float32)
                    ca = np.cos(ang_m)[:, None]
                    sa = np.sin(ang_m)[:, None]
                    ring_dir = ca * u_ax[None, :] + sa * v_ax[None, :]

                    c_r = int(np.clip((105 + 150 * wave_spark) * wf_a, 0, 255))
                    c_g = int(np.clip((242 + 13 * wave_spark) * wf_a, 0, 255))
                    c_b = int(np.clip((158 + 80 * wave_spark) * wf_a, 0, 255))

                    ring0_pts = p0[None, :] + ring_dir * r0
                    ring1_pts = p1_cur[None, :] + ring_dir * r1
                    r0x, r0y, r0z = self._project(ring0_pts, cam_pos, fwd, right, up, focal)
                    r1x, r1y, r1z = self._project(ring1_pts, cam_pos, fwd, right, up, focal)

                    # Meridians
                    for m in range(n_merid):
                        if r0z[m] > 0.25 and r1z[m] > 0.25:
                            wd.line([(float(r0x[m]), float(r0y[m])), (float(r1x[m]), float(r1y[m]))], fill=(c_r, c_g, c_b), width=1)
                    # Cross rings
                    for ri in range(n_rings):
                        frac = ri / max(n_rings - 1, 1)
                        rrx = r0x * (1.0 - frac) + r1x * frac
                        rry = r0y * (1.0 - frac) + r1y * frac
                        loop = [(float(rrx[m]), float(rry[m])) for m in range(n_merid)] + [(float(rrx[0]), float(rry[0]))]
                        wd.line(loop, fill=(c_r, c_g, c_b), width=1)
                else:
                    # Delicate glowing emerald filigree twigs!
                    g_val = int(np.clip((185 + 70 * (depth == 4) + 70 * wave_spark) * wf_a, 0, 255))
                    r_val = int(np.clip((92 + 150 * wave_spark + 45 * (depth == 4)) * wf_a, 0, 255))
                    b_val = int(np.clip((132 + 90 * wave_spark + 45 * (depth == 4)) * wf_a, 0, 255))
                    wd.line([(x0, y0), (x1, y1)], fill=(r_val, g_val, b_val), width=1)

            # --- Solid Shaded Cylindrical Cherry Bark ---
            if solid_f > 0.02:
                dx = x1 - x0
                dy = y1 - y0
                d2 = math.hypot(dx, dy)
                if d2 < 0.25:
                    continue
                nx, ny = -dy / d2, dx / d2
                pr0 = max(0.7, (r0 / z0) * focal)
                pr1 = max(0.55, (r1 / z1) * focal)

                # Rich moody dark cherry bark (#2f1b15) + subtle cool moonlight rim + delicate rose bounce!
                seg_dir = (p1_cur - p0)
                seg_dir /= max(np.linalg.norm(seg_dir), 1e-6)
                perp_n = np.array([seg_dir[2], 0.35, -seg_dir[0]], dtype=np.float32)
                perp_n /= max(np.linalg.norm(perp_n), 1e-6)
                rim = abs(float(np.dot(perp_n, sun_l)))
                tw_rose = 1.0 if depth >= 3 else (0.35 if depth == 2 else 0.08)
                grain_var = 0.88 + 0.22 * math.sin(float(sc.branch_seed[bi]) * 3.1)

                # Darker roots tucked harmoniously between basalt stones!
                root_dim = 0.52 if depth == 5 else 1.0
                up_bounce = pink_ambient * (0.20 + 0.45 * hn) * (0.25 + 0.60 * tw_rose)
                br = (40 + 28 * rim + 56 * tw_rose * (1.0 - 0.35 * pink_ambient) + 84 * up_bounce) * grain_var * root_dim
                bg = (24 + 17 * rim + 36 * tw_rose * (1.0 - 0.35 * pink_ambient) + 32 * up_bounce) * grain_var * root_dim
                bb = (21 + 16 * rim + 34 * tw_rose * (1.0 - 0.35 * pink_ambient) + 46 * up_bounce) * grain_var * root_dim

                if depth == 4:
                    br = br * 0.60 + (116 + 40 * pink_ambient) * 0.40
                    bg = bg * 0.60 + (78 - 8 * pink_ambient) * 0.40
                    bb = bb * 0.60 + (78 + 20 * pink_ambient) * 0.40

                alpha_b = int(np.clip(solid_f * 255, 0, 255))
                if pr0 >= 1.35:
                    dark_col = (int(np.clip(br * 0.62, 0, 255)), int(np.clip(bg * 0.58, 0, 255)), int(np.clip(bb * 0.60, 0, 255)), alpha_b)
                    lit_col = (int(np.clip(br * 1.10, 0, 255)), int(np.clip(bg * 1.03, 0, 255)), int(np.clip(bb * 1.03, 0, 255)), alpha_b)
                    # Draw dark silhouette + round joint caps FIRST so lit highlight flows seamlessly!
                    bd.ellipse([x0 - pr0 * 0.96, y0 - pr0 * 0.96, x0 + pr0 * 0.96, y0 + pr0 * 0.96], fill=dark_col)
                    bd.ellipse([x1 - pr1 * 0.96, y1 - pr1 * 0.96, x1 + pr1 * 0.96, y1 + pr1 * 0.96], fill=dark_col)
                    bd.polygon([
                        (x0 + nx * pr0, y0 + ny * pr0),
                        (x0 - nx * pr0, y0 - ny * pr0),
                        (x1 - nx * pr1, y1 - ny * pr1),
                        (x1 + nx * pr1, y1 + ny * pr1),
                    ], fill=dark_col)
                    # Soft lit side highlight strip + matching smooth joint arc
                    bd.ellipse([x0 + nx * pr0 * 0.25 - pr0 * 0.62, y0 + ny * pr0 * 0.25 - pr0 * 0.62,
                                x0 + nx * pr0 * 0.25 + pr0 * 0.62, y0 + ny * pr0 * 0.25 + pr0 * 0.62], fill=lit_col)
                    bd.polygon([
                        (x0 + nx * pr0 * 0.86, y0 + ny * pr0 * 0.86),
                        (x0 - nx * pr0 * 0.14, y0 - ny * pr0 * 0.14),
                        (x1 - nx * pr1 * 0.14, y1 - ny * pr1 * 0.14),
                        (x1 + nx * pr1 * 0.86, y1 + ny * pr1 * 0.86),
                    ], fill=lit_col)
                    if depth <= 1 and pink_ambient > 0.05:
                        bd.line([
                            (x0 + nx * pr0 * 0.84, y0 + ny * pr0 * 0.84),
                            (x1 + nx * pr1 * 0.84, y1 + ny * pr1 * 0.84),
                        ], fill=(int(np.clip(br * 1.25 + 48 * pink_ambient, 0, 255)),
                                 int(np.clip(bg * 1.1 + 18 * pink_ambient, 0, 255)),
                                 int(np.clip(bb * 1.1 + 30 * pink_ambient, 0, 255)),
                                 int(alpha_b * 0.65)), width=1)
                else:
                    wd_px = max(1, int(round(pr0 * 2.0)))
                    bd.line([(x0, y0), (x1, y1)], fill=(int(np.clip(br, 0, 255)), int(np.clip(bg, 0, 255)), int(np.clip(bb, 0, 255)), int(alpha_b * 0.86)), width=wd_px)

        # Composite wireframe & bark into linear HDR tree buffer
        wire_arr = np.array(wire_img, dtype=np.float32) / 255.0
        # Slight inverse gamma -> crisp radiant emerald neon energy!
        wire_lin = np.power(wire_arr, 1.45) * (1.55 if wire_fade > 0.3 else 1.2)
        tree_hdr += wire_lin

        # Growing tip luminous emerald orbs during Skeleton growth
        if active_tips_x:
            tip_col = np.array([0.65, 2.25, 1.25], dtype=np.float32)
            for tx, ty in zip(active_tips_x[::2], active_tips_y[::2]):
                _splat_alpha_rgb(tree_hdr, tx, ty, self._disc_mips[(0, 18)], tip_col, 0.85, additive=True)

        # Bark RGBA alpha-composite cleanly over wireframe
        bark_arr = np.array(bark_img, dtype=np.float32) / 255.0
        ba = bark_arr[..., 3:4]
        bark_lin = np.power(bark_arr[..., :3], 2.2)
        tree_hdr = tree_hdr * (1.0 - ba) + bark_lin * ba

        # --- 5. Pearlescent Pre-Bloom Buds (9.55s - 13.0s) ---
        if buds_vis > 0.02:
            bud_idx = np.arange(0, len(sc.blossom_pos), 7)
            bx, by, bz = self._project(sc.blossom_pos[bud_idx], cam_pos, fwd, right, up, focal)
            b_ok = (bz > 1.0) & (bx >= 2) & (bx < VP_W - 2) & (by >= 2) & (by < VP_H - 2)
            bud_col = np.array([1.25, 0.56, 0.78], dtype=np.float32)
            for ii in np.nonzero(b_ok)[0]:
                px, py = int(bx[ii]), int(by[ii])
                tw = 0.6 + 0.4 * math.sin(t * 4.0 + ii * 0.7)
                a = buds_vis * tw * 0.65
                tree_hdr[py, px] += bud_col * a
                tree_hdr[py - 1:py + 2, px - 1:px + 2] += bud_col * (a * 0.35)

        # --- 6. Lush Full Sakura Blossom Canopy (~19,000 layered flowers & tufts!) ---
        if bloom_wave > 0.005:
            # Radial blooming wave sweeps outward across the full wide crown
            b_ord = sc.blossom_order
            active_mask = b_ord <= (bloom_wave * 1.18)
            a_idx = np.nonzero(active_mask)[0]
            if len(a_idx) > 0:
                bpos = sc.blossom_pos[a_idx].copy()
                # Soft organic breathing breeze sway on canopy clusters!
                sw = sc.blossom_sway[a_idx]
                sw_wave = (0.075 + 0.065 * petal_storm) * np.sin(t * 1.12 + bpos[:, 0] * 0.65 + bpos[:, 2] * 0.45)
                bpos[:, 0] += sw_wave * sw
                bpos[:, 1] += 0.025 * np.sin(t * 1.55 + bpos[:, 2] * 0.9) * sw

                bx, by, bz = self._project(bpos, cam_pos, fwd, right, up, focal)
                in_view = (bz > 1.0) & (bx >= -32) & (bx < VP_W + 32) & (by >= -32) & (by < VP_H + 32)
                a_idx = a_idx[in_view]
                bx = bx[in_view]
                by = by[in_view]
                bz = bz[in_view]

                # Back-to-front painter's sort for volumetric depth layering!
                z_order = np.argsort(-bz)
                a_idx = a_idx[z_order]
                bx = bx[z_order]
                by = by[z_order]
                bz = bz[z_order]

                # Per-blossom blooming pop scale (0 -> slight 1.12 pop -> 1.0!)
                u_pop = np.clip((bloom_wave * 1.18 - sc.blossom_order[a_idx]) / 0.16, 0.0, 1.0)
                pop_scale = np.where(u_pop < 0.72, (u_pop / 0.72) ** 0.6 * 1.12, 1.12 - 0.12 * ((u_pop - 0.72) / 0.28))

                sizes_px = (sc.blossom_size[a_idx] * pop_scale / bz) * focal * 1.85
                cols = sc.blossom_color[a_idx]
                kinds = sc.blossom_kind[a_idx]
                rots = (sc.blossom_angle[a_idx] * 0.95).astype(np.int32)

                # Quantize sizes & inline slice splat for maximum speed!
                f_mips = self._flower_mips
                t_mips = self._tuft_mips
                for k_i in range(len(a_idx)):
                    kind = int(kinds[k_i])
                    px_f = float(sizes_px[k_i])
                    cx, cy = int(bx[k_i]), int(by[k_i])
                    col = cols[k_i]
                    u_p = float(u_pop[k_i])
                    if kind == 2:
                        if 2 <= cx < VP_W - 2 and 2 <= cy < VP_H - 2:
                            tw = 0.65 + 0.35 * math.sin(t * 3.8 + k_i * 0.37)
                            tree_hdr[cy - 1:cy + 2, cx - 1:cx + 2] += col * (u_p * tw * 0.65)
                        continue
                    if kind == 0:
                        q_sz = 6 if px_f < 7 else (8 if px_f < 9 else (10 if px_f < 11 else (12 if px_f < 14 else (15 if px_f < 17 else (18 if px_f < 20 else 22)))))
                        sp = f_mips[(int(rots[k_i]) % 6, q_sz)]
                        a_sc = 0.90 * u_p
                    else:
                        q_sz = 8 if px_f < 9 else (10 if px_f < 11 else (12 if px_f < 14 else (15 if px_f < 17 else (18 if px_f < 21 else (22 if px_f < 25 else 26)))))
                        sp = t_mips[(int(rots[k_i]) % 4, q_sz)]
                        a_sc = 0.62 * u_p
                    hh = q_sz >> 1
                    x0, y0 = cx - hh, cy - hh
                    x1, y1 = x0 + q_sz, y0 + q_sz
                    if x1 <= 0 or y1 <= 0 or x0 >= VP_W or y0 >= VP_H:
                        continue
                    sx0 = -x0 if x0 < 0 else 0
                    sy0 = -y0 if y0 < 0 else 0
                    sx1 = q_sz - (x1 - VP_W) if x1 > VP_W else q_sz
                    sy1 = q_sz - (y1 - VP_H) if y1 > VP_H else q_sz
                    dx0 = 0 if x0 < 0 else x0
                    dy0 = 0 if y0 < 0 else y0
                    dx1 = VP_W if x1 > VP_W else x1
                    dy1 = VP_H if y1 > VP_H else y1
                    roi = tree_hdr[dy0:dy1, dx0:dx1]
                    if kind == 0:
                        a = sp[sy0:sy1, sx0:sx1, 3:4] * a_sc
                        roi[:] = roi * (1.0 - a) + (sp[sy0:sy1, sx0:sx1, :3] * col) * a
                    else:
                        a = sp[sy0:sy1, sx0:sx1, None] * a_sc
                        roi[:] = roi * (1.0 - a) + col * a

        # --- 7. Glossy Obsidian Ground Reflection of the Tree + Canopy Glow! ---
        g0_pts = np.array([[0.0, 0.0, 0.0]], dtype=np.float32)
        _, g0_y, _ = self._project(g0_pts, cam_pos, fwd, right, up, focal)
        refl_line = int(np.clip(g0_y[0] + 10, int(VP_H * 0.56), VP_H - 96))
        refl_h = VP_H - refl_line
        if refl_h > 20 and (pink_ambient > 0.02 or sky_mix > 0.05):
            # Sample slightly taller source slice compressed vertically for wide canopy mirror reflection!
            src_h = min(refl_line, int(refl_h * 1.45))
            src_strip = tree_hdr[refl_line - src_h:refl_line, :, :]
            flipped = src_strip[::-1, :, :]
            # Vertical perspective squash so the rounded blossom dome glows across the dark obsidian floor!
            y_idx = np.linspace(0, src_h - 1, refl_h).astype(np.int32)
            flipped = flipped[y_idx, :, :]
            flipped_blur = np.stack([
                gaussian_filter(flipped[..., c], sigma=(2.6, 1.5))
                for c in range(3)
            ], axis=-1)
            ys = np.arange(refl_h, dtype=np.float32)
            ripple = (np.sin(ys * 0.22 + t * 2.0) * 1.8).astype(np.int32)
            for ry in range(0, refl_h, 2):
                sh = ripple[ry]
                if sh != 0:
                    flipped_blur[ry:ry + 2] = np.roll(flipped_blur[ry:ry + 2], sh, axis=1)
            fres = (np.linspace(1.0, 0.08, refl_h, dtype=np.float32) ** 1.18)[:, None, None]
            refl_gain = (0.16 + 0.38 * pink_ambient) * fres
            hdr[refl_line:refl_line + refl_h, :, :] += flipped_blur * refl_gain

        # Composite tree over sky/horizon/reflection
        hdr += tree_hdr

        # --- 8. Swirling 3D Falling Petals, Foreground Bokeh & Fallen Ground Petals ---
        if t > 13.2:
            active_p = np.nonzero(t >= sc.petal_t0)[0]
            if len(active_p) > 0:
                p_pos = np.zeros((len(active_p), 3), dtype=np.float32)
                p_alpha = np.ones(len(active_p), dtype=np.float32)
                p_ang_idx = np.zeros(len(active_p), dtype=np.int32)
                p_kind = sc.petal_kind[active_p]
                dt = t - sc.petal_t0[active_p]

                # Air swirling petals (kind 0)
                m_air = p_kind == 0
                if np.any(m_air):
                    idx_a = active_p[m_air]
                    dta = dt[m_air]
                    orig = sc.petal_origin[idx_a]
                    ph = sc.petal_phase[idx_a]
                    spd = sc.petal_speed[idx_a]
                    swr = sc.petal_swirl_r[idx_a]
                    # Loop gracefully downward, sweeping diagonally with balanced left/right curling eddies!
                    y_raw = orig[:, 1] - spd * dta
                    y_loop = np.where(y_raw < 0.08, 0.08 + np.mod(y_raw - 0.08, 4.8), y_raw)
                    # Gentle balanced breeze so petals stream across both sides without piling onto the trunk
                    drift_x = -0.14 * dta + np.sin(dta * 1.30 + ph) * swr * 0.72 + np.cos(dta * 0.65 + ph * 0.5) * 0.68
                    drift_z = np.cos(dta * 1.15 + ph) * swr * 0.55 + 0.10 * dta
                    wrap_x = orig[:, 0] + drift_x
                    wrap_x = np.where(wrap_x < -5.8, wrap_x + 11.4, wrap_x)
                    wrap_x = np.where(wrap_x > 5.8, wrap_x - 11.4, wrap_x)
                    p_pos[m_air, 0] = wrap_x
                    p_pos[m_air, 1] = y_loop
                    p_pos[m_air, 2] = orig[:, 2] + drift_z
                    p_alpha[m_air] = np.clip(dta / 0.38, 0.0, 1.0) * 0.90
                    p_ang_idx[m_air] = (np.abs(dta * 4.2 + ph * 3.0).astype(np.int32)) % 12

                # Foreground bokeh lens petals (kind 1)
                m_bk = p_kind == 1
                if np.any(m_bk):
                    idx_b = active_p[m_bk]
                    dtb = dt[m_bk]
                    orig = sc.petal_origin[idx_b]
                    ph = sc.petal_phase[idx_b]
                    p_pos[m_bk, 0] = orig[:, 0] - 0.58 * dtb + np.sin(dtb * 1.1 + ph) * 0.45
                    p_pos[m_bk, 1] = orig[:, 1] - 0.48 * dtb
                    p_pos[m_bk, 2] = orig[:, 2]
                    p_alpha[m_bk] = np.clip(dtb / 0.4, 0.0, 1.0) * np.clip(1.0 - dtb / 5.5, 0.0, 1.0) * 0.46
                    p_ang_idx[m_bk] = (np.abs(dtb * 2.5 + ph * 2.0).astype(np.int32)) % 12

                # Ground resting petals (kind 2)
                m_gr = p_kind == 2
                if np.any(m_gr):
                    idx_g = active_p[m_gr]
                    dtg = dt[m_gr]
                    p_pos[m_gr] = sc.petal_origin[idx_g]
                    p_alpha[m_gr] = np.clip(dtg / 0.65, 0.0, 1.0) * 0.78
                    p_ang_idx[m_gr] = (idx_g * 5) % 12

                px, py, pz = self._project(p_pos, cam_pos, fwd, right, up, focal)
                vis = (pz > 0.45) & (px >= -40) & (px < VP_W + 40) & (py >= -40) & (py < VP_H + 40)
                v_idx = np.nonzero(vis)[0]
                if len(v_idx) > 0:
                    zo = np.argsort(-pz[v_idx])
                    for ii in v_idx[zo]:
                        kind = int(p_kind[ii])
                        sz_p = (sc.petal_size[active_p[ii]] / pz[ii]) * focal * 2.3
                        col = sc.petal_color[active_p[ii]]
                        a = float(p_alpha[ii])
                        cx, cy = int(px[ii]), int(py[ii])
                        if kind == 1:
                            q_sz = 18 if sz_p < 22 else (26 if sz_p < 32 else (36 if sz_p < 44 else 52))
                            _splat_alpha_rgb(hdr, cx, cy, self._disc_mips[(1, q_sz)], col, a * 0.85, additive=True)
                        else:
                            q_sz = 6 if sz_p < 7 else (8 if sz_p < 9 else (10 if sz_p < 11 else (12 if sz_p < 14 else (15 if sz_p < 17 else (18 if sz_p < 21 else (22 if sz_p < 26 else 28))))))
                            sp = self._petal_mips[(int(p_ang_idx[ii]), q_sz)]
                            _splat_alpha_rgb(hdr, cx, cy, sp, col, a, additive=(kind == 0))
                            # Soft glossy reflection dot beneath fallen ground petals!
                            if kind == 2 and cy + 4 < VP_H:
                                _splat_alpha_rgb(hdr, cx, cy + 3, sp, col * 0.42, a * 0.45, additive=True)

        # --- 9. Subtle Rising Emerald / Rose Firefly Motes ---
        m_pos = sc.mote_base.copy()
        m_pos[:, 1] = np.mod(m_pos[:, 1] + t * sc.mote_speed, 5.6) + 0.15
        m_pos[:, 0] += 0.25 * np.sin(t * 0.9 + sc.mote_phase)
        mx, my, mz = self._project(m_pos, cam_pos, fwd, right, up, focal)
        m_ok = (mz > 1.0) & (mx >= 4) & (mx < VP_W - 4) & (my >= 4) & (my < VP_H - 4)
        m_em = np.array([0.35, 1.35, 0.72], dtype=np.float32)
        m_pk = np.array([1.25, 0.58, 0.85], dtype=np.float32)
        m_col = m_em * (1.0 - pink_ambient) + m_pk * pink_ambient
        for ii in np.nonzero(m_ok)[0]:
            tw = 0.45 + 0.55 * math.sin(t * 2.2 + float(sc.mote_phase[ii]))
            if tw > 0.35:
                _splat_alpha_rgb(hdr, int(mx[ii]), int(my[ii]), self._disc_mips[(0, 8)], m_col, tw * 0.38, additive=True)

        # --- 10. Multi-Scale HDR Separable Gaussian Bloom! ---
        bloom_thresh = np.maximum(hdr - (0.34 if wire_fade > 0.4 else 0.52), 0.0)
        b_half = bloom_thresh[::2, ::2, :]
        b_tight = np.stack([gaussian_filter(b_half[..., c], sigma=3.6) for c in range(3)], axis=-1)
        b_quart = b_half[::2, ::2, :]
        b_wide = np.stack([gaussian_filter(b_quart[..., c], sigma=7.2) for c in range(3)], axis=-1)

        tight_img = Image.fromarray(np.clip(b_tight * 255.0 / 2.2, 0, 255).astype(np.uint8), mode="RGB").resize((VP_W, VP_H), Image.Resampling.BILINEAR)
        wide_img = Image.fromarray(np.clip(b_wide * 255.0 / 2.2, 0, 255).astype(np.uint8), mode="RGB").resize((VP_W, VP_H), Image.Resampling.BILINEAR)
        bloom_t = np.array(tight_img, dtype=np.float32) * (2.2 / 255.0)
        bloom_w = np.array(wide_img, dtype=np.float32) * (2.2 / 255.0)

        bloom_strength = 0.72 * (1.0 - 0.30 * pink_ambient) + 0.16 * em_aura + 0.18 * math.exp(-((t - 11.45) / 0.85) ** 2)
        hdr += bloom_t * (bloom_strength * 0.78) + bloom_w * (bloom_strength * 0.50)

        vig = np.clip(1.0 - 0.24 * (self._u ** 2 + self._v ** 2), 0.70, 1.0)[..., None]
        hdr *= vig * 1.04
        srgb = _aces_tonemap(hdr)
        srgb = np.clip(srgb + np.roll(self._grain, int(t * 97), axis=0), 0.0, 1.0)
        return Image.fromarray((srgb * 255.0 + 0.5).astype(np.uint8), mode="RGB")

    def render_frame(self, state: EditorState, t: float) -> np.ndarray:
        """Render the complete 1080x1920 RGB uint8 frame at timestamp t."""
        frame = self.base_frame.copy()
        vp_img = self._render_3d_viewport(t)
        frame.paste(vp_img, (VP_X, VP_Y))

        # Separate RGBA translucent overlay so highlights NEVER overwrite opaque pixels!
        overlay = Image.new("RGBA", (W, H), (0, 0, 0, 0))
        od = ImageDraw.Draw(overlay)
        d = ImageDraw.Draw(frame)

        # --- Top Preview Title Bar active language highlight ---
        f_title = self.fonts["title"]
        parts = [
            ("Code_Sakura  —  ", (228, 232, 245, 255)),
            ("HTML", FILE_ACCENT["index.html"] + (255,) if state.filename == "index.html" else (128, 102, 110, 255)),
            (" · ", (100, 106, 126, 255)),
            ("CSS", FILE_ACCENT["style.css"] + (255,) if state.filename == "style.css" else (96, 120, 146, 255)),
            (" · ", (100, 106, 126, 255)),
            ("JS", FILE_ACCENT["sakura.js"] + (255,) if state.filename == "sakura.js" else (142, 128, 92, 255)),
        ]
        tot_t = sum(d.textlength(txt, font=f_title) for txt, _ in parts)
        tx = WIN_X + (WIN_W - tot_t) * 0.5
        for txt, col in parts:
            d.text((tx, PREV_Y + 12), txt, font=f_title, fill=col)
            tx += d.textlength(txt, font=f_title)

        # --- Preview Footer Progress Bar, 4 Phase Dots & Timestamp ---
        foot_y = PREV_Y + PREV_H - PREV_FOOT_H
        prog = float(np.clip(t / 22.0, 0.0, 1.0))
        bar_w = int((WIN_W - 4) * prog)
        if bar_w > 2:
            if t < 7.3:
                bc = (72, 232, 148, 255)
            elif t < 11.1:
                u = (t - 7.3) / 3.8
                bc = (int(72 + 168 * u), int(232 - 82 * u), int(148 + 42 * u), 255)
            else:
                bc = (255, 148, 192, 255)
            d.rectangle([WIN_X + 2, foot_y, WIN_X + 2 + bar_w, foot_y + 3], fill=bc)

        phases = [
            ("Skeleton", 0.0, 7.25, (72, 232, 148)),
            ("Wood", 7.25, 11.15, (218, 168, 128)),
            ("Blossoms", 11.15, 15.6, (255, 148, 192)),
            ("Petals", 15.6, 22.5, (255, 196, 220)),
        ]
        # Compute highlight geometry onto translucent overlay FIRST!
        px = WIN_X + 28
        f_foot = self.fonts["foot"]
        phase_draw = []
        for name, t0, t1, pcol in phases:
            active = t0 <= t < t1
            done = t >= t1
            cy = foot_y + 31
            if active:
                pulse = 0.50 + 0.50 * math.sin(t * 5.0)
                od.ellipse([px - 11, cy - 11, px + 11, cy + 11], fill=pcol + (int(88 * pulse),))
            phase_draw.append((px, cy, name, active, done, pcol))
            px += int(d.textlength(name, font=f_foot)) + 48

        # Explorer active translucent bar onto overlay
        ey_start = ED_Y + ED_TAB_H + 48
        for idx, fn in enumerate(FILE_ORDER):
            ey = ey_start + idx * 36
            if fn == state.filename:
                od.rectangle([WIN_X + 6, ey - 5, WIN_X + ED_SIDE_W - 6, ey + 28], fill=(255, 255, 255, 18))

        # Active code line translucent band onto overlay
        code_x0 = WIN_X + ED_SIDE_W + ED_GUTTER_W
        code_y0 = ED_Y + ED_TAB_H + 16
        vis_lines = 13
        typed_lines = state.text.split("\n")
        cur_line_idx = len(typed_lines) - 1
        scroll_target = max(0, cur_line_idx - (vis_lines - 3))
        total_file_lines = len(self.tokenized[state.filename])
        start_ln = min(scroll_target, max(0, total_file_lines - vis_lines))
        hl_col = (72, 232, 148, 24) if t < 7.3 else ((218, 168, 128, 24) if t < 11.1 else (255, 154, 198, 26))
        caret_col = (95, 245, 168, 255) if t < 7.3 else ((255, 206, 152, 255) if t < 11.1 else (255, 162, 206, 255))

        cur_slot = cur_line_idx - start_ln
        if 0 <= cur_slot < vis_lines:
            y_hl = code_y0 + cur_slot * ED_LINE_H
            od.rectangle([WIN_X + ED_SIDE_W + 2, y_hl - 3, WIN_X + WIN_W - 4, y_hl + ED_LINE_H - 4], fill=hl_col)

        # Alpha-composite translucent highlights cleanly BEFORE drawing crisp text/dots!
        frame = Image.alpha_composite(frame, overlay)
        d = ImageDraw.Draw(frame)

        # Footer phase dots & labels
        for px_i, cy_i, name, active, done, pcol in phase_draw:
            dot_col = pcol + (255,) if (active or done) else (78, 84, 102, 255)
            txt_col = (242, 245, 252, 255) if active else ((182, 190, 208, 255) if done else (94, 100, 120, 255))
            dr = 6 if active else 5
            d.ellipse([px_i - dr, cy_i - dr, px_i + dr, cy_i + dr], fill=dot_col)
            d.text((px_i + 14, foot_y + 18), name, font=f_foot, fill=txt_col)

        clock_txt = f"00:{min(22, int(t)):02d}"
        cw = d.textlength(clock_txt, font=self.fonts["foot_mono"])
        d.text((WIN_X + WIN_W - 26 - cw, foot_y + 19), clock_txt, font=self.fonts["foot_mono"], fill=(142, 148, 170, 255))

        # --- Bottom VS Code Tabs ---
        tab_x = WIN_X + ED_SIDE_W
        tab_w = 148
        f_tab = self.fonts["tab"]
        for fn in FILE_ORDER:
            is_act = fn == state.filename
            accent = FILE_ACCENT[fn]
            if is_act:
                d.rectangle([tab_x, ED_Y + 2, tab_x + tab_w, ED_Y + ED_TAB_H + 1], fill=(16, 17, 26, 255))
                d.rectangle([tab_x, ED_Y + 2, tab_x + tab_w, ED_Y + 5], fill=accent + (255,))
            d.line([(tab_x + tab_w, ED_Y + 6), (tab_x + tab_w, ED_Y + ED_TAB_H)], fill=(255, 255, 255, 14), width=1)
            tw = d.textlength(fn, font=f_tab)
            tcol = (244, 246, 252, 255) if is_act else (118, 124, 148, 255)
            d.text((tab_x + (tab_w - tw) * 0.5, ED_Y + 11), fn, font=f_tab, fill=tcol)
            tab_x += tab_w

        # --- Explorer File List (razor-sharp text over translucent active bar!) ---
        f_exp = self.fonts["exp_item"]
        for idx, fn in enumerate(FILE_ORDER):
            ey = ey_start + idx * 36
            is_act = fn == state.filename
            accent = FILE_ACCENT[fn]
            if is_act:
                d.rectangle([WIN_X + 6, ey - 5, WIN_X + 9, ey + 28], fill=accent + (255,))
            d.ellipse([WIN_X + 20, ey + 7, WIN_X + 28, ey + 15], fill=accent + (255 if is_act else 155,))
            d.text((WIN_X + 38, ey), fn, font=f_exp, fill=(246, 248, 255, 255) if is_act else (130, 136, 162, 255))

        # --- Syntax-Highlighted Code Area ---
        f_code = self.fonts["code"]
        f_ital = self.fonts["code_ital"]
        f_ln = self.fonts["ln"]
        cursor_px = (code_x0, code_y0)
        for row_slot in range(vis_lines):
            li = start_ln + row_slot
            if li >= len(typed_lines):
                break
            y_row = code_y0 + row_slot * ED_LINE_H
            is_cur = li == cur_line_idx

            ln_txt = str(li + 1)
            lw = d.textlength(ln_txt, font=f_ln)
            d.text(
                (WIN_X + ED_SIDE_W + ED_GUTTER_W - 16 - lw, y_row + 2),
                ln_txt,
                font=f_ln,
                fill=(196, 204, 224, 255) if is_cur else (78, 84, 108, 255),
            )

            chars_left = len(typed_lines[li])
            x_cur = float(code_x0)
            for tok_txt, tok_kind in self.tokenized[state.filename][li]:
                if chars_left <= 0:
                    break
                piece = tok_txt[:chars_left]
                chars_left -= len(piece)
                use_font = f_ital if tok_kind == "comment" else f_code
                d.text((x_cur, y_row), piece, font=use_font, fill=TOKEN_COLORS[tok_kind] + (255,))
                x_cur += d.textlength(piece, font=use_font)

            if is_cur:
                cursor_px = (int(x_cur) + 1, int(y_row))

        # Crisp blinking caret with proper alpha-composited halation!
        idle_s = t - state.last_key_t
        blink_on = idle_s < 0.45 or (math.sin(t * 7.2) > -0.15)
        if blink_on:
            cx, cy = cursor_px
            c_ov = Image.new("RGBA", (W, H), (0, 0, 0, 0))
            cd = ImageDraw.Draw(c_ov)
            cd.rectangle([cx - 3, cy - 1, cx + 5, cy + 25], fill=caret_col[:3] + (68,))
            frame = Image.alpha_composite(frame, c_ov)
            d = ImageDraw.Draw(frame)
            d.rectangle([cx, cy + 1, cx + 2, cy + 23], fill=caret_col)

        # --- Editor Bottom Status Bar ---
        sy_bar = ED_Y + ED_H - ED_STAT_H + 8
        f_stat = self.fonts["stat"]
        d.ellipse([WIN_X + 20, sy_bar + 5, WIN_X + 28, sy_bar + 13], fill=(72, 224, 144, 255))
        left_stat = f"live   {FILE_LANG[state.filename]}   UTF-8   Ln {state.line_num}, Col {state.col_num}"
        d.text((WIN_X + 36, sy_bar), left_stat, font=f_stat, fill=(134, 144, 168, 255))
        right_stat = "Spaces: 2   Prettier ✓"
        rw = d.textlength(right_stat, font=f_stat)
        d.text((WIN_X + WIN_W - 24 - rw, sy_bar), right_stat, font=f_stat, fill=(104, 112, 136, 255))

        return np.array(frame.convert("RGB"), dtype=np.uint8)
