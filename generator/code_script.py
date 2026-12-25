"""Clean real HTML/CSS/JS source files, syntax highlighter, and deterministic typing timeline."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Tuple

ROOT = Path(__file__).resolve().parent

FILES: Dict[str, str] = {
    "index.html": "\n".join([
        '<!DOCTYPE html>',
        '<html lang="en">',
        '  <head>',
        '    <meta charset="UTF-8" />',
        '    <title>Code Sakura</title>',
        '    <link rel="stylesheet" href="style.css" />',
        '  </head>',
        '  <body>',
        '    <canvas id="sakura"></canvas>',
        '    <script type="module" src="sakura.js"></script>',
        '  </body>',
        '</html>',
    ]),
    "style.css": "\n".join([
        'html, body {',
        '  margin: 0;',
        '  background: #050509;',
        '  overflow: hidden;',
        '}',
        '',
        '#sakura {',
        '  width: 100vw;',
        '  height: 100vh;',
        '  display: block;',
        '  filter: drop-shadow(0 0 28px #ff9ebb55);',
        '}',
    ]),
    "sakura.js": "\n".join([
        "import * as THREE from 'three';",
        "import { SAKURA_PINKS, bend, root } from './flora.js';",
        "",
        "function grow(pos, dir, len, r, depth = 0) {",
        "  const end = pos.clone().addScaledVector(dir, len);",
        "  branches.push({ pos, end, r, depth });",
        "  if (depth >= 5) return crown.push(end);",
        "  const forks = depth < 2 ? 4 : 2 + (depth % 2);",
        "  for (let i = 0; i < forks; i++) {",
        "    const spread = depth === 0 ? 0.82 : 0.54;",
        "    grow(end, bend(dir, i, forks, spread),",
        "         len * 0.74, r * 0.66, depth + 1);",
        "  }",
        "}",
        "",
        "grow(root, UP, 2.35, 0.38);     // full crown",
        "tree.wood({ bark: '#3b261f', moss: true });",
        "tree.bloom({ pinks: SAKURA_PINKS, n: 42000 });",
        "wind.scatter(petals, { swirl: 0.85, fall: true });",
        "scene.render({ reflection: 0.72, bloom: 1.4 });",
    ]),
}

FILE_ORDER = ["index.html", "style.css", "sakura.js"]
FILE_LANG = {
    "index.html": "HTML",
    "style.css": "CSS",
    "sakura.js": "JavaScript",
}
FILE_ACCENT = {
    "index.html": (240, 113, 120),
    "style.css": (100, 181, 246),
    "sakura.js": (255, 209, 102),
}

# Syntax palette (Tokyo Night / Catppuccin inspired, high contrast on #11121a)
TOKEN_COLORS: Dict[str, Tuple[int, int, int]] = {
    "plain": (222, 226, 242),
    "kw": (199, 146, 234),       # purple keywords
    "fn": (130, 170, 255),       # sky-blue functions
    "str": (195, 232, 141),      # soft matcha strings
    "hex": (255, 174, 204),      # sakura pink hex/color tokens
    "num": (247, 140, 108),      # warm peach numbers
    "tag": (240, 113, 120),      # coral HTML tags
    "attr": (255, 203, 107),     # gold attributes / properties
    "punct": (137, 221, 255),    # cyan punctuation
    "comment": (110, 122, 152),  # slate italic comments
    "const": (255, 183, 213),    # blush sakura constants
    "type": (128, 226, 203),     # mint classes / units
    "sel": (130, 170, 255),      # CSS selector
}

JS_KEYWORDS = {
    "import", "from", "function", "const", "let", "if", "return", "for", "new",
    "true", "false",
}
JS_CONSTS = {"THREE", "UP", "SAKURA_PINKS"}
JS_FUNCS = {"grow", "clone", "addScaledVector", "push", "bend", "wood", "bloom", "scatter", "render"}
CSS_PROPS = {"margin", "background", "overflow", "width", "height", "display", "filter"}


def tokenize_line(filename: str, line: str) -> List[Tuple[str, str]]:
    """Return list of (text, token_kind) tuples for clean bug-free syntax highlighting."""
    if not line:
        return []
    tokens: List[Tuple[str, str]] = []
    n = len(line)
    i = 0

    if filename == "index.html":
        while i < n:
            if line[i] == "<":
                j = i + 1
                is_close = j < n and line[j] == "/"
                if is_close:
                    tokens.append(("</", "punct"))
                    j += 1
                else:
                    tokens.append(("<", "punct"))
                if j < n and line[j] == "!":
                    k = line.find(">", j)
                    k = n if k < 0 else k
                    tokens.append((line[j:k], "kw"))
                    if k < n:
                        tokens.append((">", "punct"))
                        i = k + 1
                    else:
                        i = k
                    continue
                k = j
                while k < n and (line[k].isalnum() or line[k] in "-_"):
                    k += 1
                if k > j:
                    tokens.append((line[j:k], "tag"))
                i = k
                # attributes inside tag
                while i < n and line[i] != ">":
                    if line[i].isspace():
                        j = i
                        while j < n and line[j].isspace():
                            j += 1
                        tokens.append((line[i:j], "plain"))
                        i = j
                    elif line[i:i + 2] == "/>":
                        tokens.append(("/>", "punct"))
                        i += 2
                        break
                    elif line[i] == "=":
                        tokens.append(("=", "punct"))
                        i += 1
                    elif line[i] == '"':
                        k = line.find('"', i + 1)
                        k = n - 1 if k < 0 else k
                        tokens.append((line[i:k + 1], "str"))
                        i = k + 1
                    else:
                        k = i
                        while k < n and line[k] not in ' =>/"':
                            k += 1
                        tokens.append((line[i:k], "attr"))
                        i = k
                if i < n and line[i] == ">":
                    tokens.append((">", "punct"))
                    i += 1
            else:
                k = line.find("<", i)
                k = n if k < 0 else k
                tokens.append((line[i:k], "plain"))
                i = k
        return tokens

    if filename == "style.css":
        stripped = line.strip()
        if ":" in line and not stripped.startswith("#") and not stripped.startswith("html"):
            colon = line.find(":")
            left = line[:colon]
            ws_len = len(left) - len(left.lstrip())
            if ws_len:
                tokens.append((left[:ws_len], "plain"))
            prop = left.strip()
            tokens.append((prop, "attr" if prop in CSS_PROPS else "plain"))
            tokens.append((":", "punct"))
            i = colon + 1
            while i < n:
                ch = line[i]
                if ch == "#":
                    k = i + 1
                    while k < n and line[k] in "0123456789abcdefABCDEF":
                        k += 1
                    tok = line[i:k]
                    tokens.append((tok, "hex" if tok.lower().startswith("#ff") else "num"))
                    i = k
                elif ch.isdigit():
                    k = i
                    while k < n and (line[k].isdigit() or line[k] == "."):
                        k += 1
                    tokens.append((line[i:k], "num"))
                    i = k
                    u = i
                    while u < n and line[u].isalpha():
                        u += 1
                    if u > i:
                        tokens.append((line[i:u], "type"))
                        i = u
                elif ch in "();,":
                    tokens.append((ch, "punct"))
                    i += 1
                elif ch.isalpha() or ch == "-":
                    k = i
                    while k < n and (line[k].isalnum() or line[k] == "-"):
                        k += 1
                    w = line[i:k]
                    tokens.append((w, "fn" if k < n and line[k] == "(" else "str" if w in {"hidden", "block"} else "plain"))
                    i = k
                else:
                    tokens.append((ch, "plain"))
                    i += 1
            return tokens
        while i < n:
            ch = line[i]
            if ch in "{},":
                tokens.append((ch, "punct"))
                i += 1
            elif ch == "#":
                k = i + 1
                while k < n and (line[k].isalnum() or line[k] in "-_"):
                    k += 1
                tokens.append((line[i:k], "hex"))
                i = k
            elif ch.isalpha():
                k = i
                while k < n and (line[k].isalnum() or line[k] in "-_"):
                    k += 1
                tokens.append((line[i:k], "sel"))
                i = k
            else:
                tokens.append((ch, "plain"))
                i += 1
        return tokens

    # JavaScript tokenizer
    while i < n:
        ch = line[i]
        if line[i:i + 2] == "//":
            tokens.append((line[i:], "comment"))
            break
        if ch in "'\"":
            q = ch
            k = i + 1
            while k < n and line[k] != q:
                k += 1
            end = min(n, k + 1)
            tok = line[i:end]
            kind = "hex" if tok.startswith("'#") or tok.startswith('"#') else "str"
            tokens.append((tok, kind))
            i = end
            continue
        if ch.isdigit() or (ch == "." and i + 1 < n and line[i + 1].isdigit()):
            k = i
            while k < n and (line[k].isdigit() or line[k] == "."):
                k += 1
            tokens.append((line[i:k], "num"))
            i = k
            continue
        if ch.isalpha() or ch in "_$":
            k = i
            while k < n and (line[k].isalnum() or line[k] in "_$"):
                k += 1
            w = line[i:k]
            if w in JS_KEYWORDS:
                kind = "kw"
            elif w in JS_CONSTS:
                kind = "const"
            elif w in JS_FUNCS or (k < n and line[k] == "("):
                kind = "fn"
            elif i > 0 and line[i - 1] == ".":
                kind = "attr"
            else:
                kind = "plain"
            tokens.append((w, kind))
            i = k
            continue
        if ch in "{}()[];,.:=<>+-*/&|?":
            tokens.append((ch, "punct"))
            i += 1
            continue
        tokens.append((ch, "plain"))
        i += 1
    return tokens


@dataclass
class KeyEvent:
    t: float
    filename: str
    char_count: int
    kind: str  # "key", "space", "enter", "tab"


@dataclass
class EditorState:
    filename: str
    text: str
    line_num: int
    col_num: int
    last_key_t: float


def _schedule_file(
    events: List[KeyEvent],
    filename: str,
    t_start: float,
    t_end: float,
    line_pauses: Dict[int, float] | None = None,
) -> None:
    """Distribute typing of `filename` organically between t_start and t_end."""
    text = FILES[filename]
    n = len(text)
    line_pauses = line_pauses or {}
    events.append(KeyEvent(t=t_start - 0.08 if t_start > 0.1 else 0.0, filename=filename, char_count=0, kind="tab"))

    weights: List[float] = []
    line_idx = 0
    for idx, ch in enumerate(text):
        w = 1.0
        if ch == "\n":
            w = 2.6 + line_pauses.get(line_idx, 0.0)
            line_idx += 1
        elif ch == " ":
            w = 0.65
        elif ch in ";{}()":
            w = 1.35
        else:
            # Slight organic rhythm variation
            w = 0.85 + 0.30 * (((idx * 37) % 11) / 10.0)
        weights.append(w)

    total_w = sum(weights)
    acc = 0.0
    for idx, ch in enumerate(text):
        acc += weights[idx]
        t = t_start + (t_end - t_start) * (acc / total_w)
        kind = "enter" if ch == "\n" else "space" if ch == " " else "key"
        # Skip leading auto-indent spaces sound spam
        if ch == " " and idx > 0 and text[idx - 1] in (" ", "\n"):
            kind = "silent"
        events.append(KeyEvent(t=t, filename=filename, char_count=idx + 1, kind=kind))


def build_timeline() -> List[KeyEvent]:
    """Build full 22s typing choreography synced tightly to the 4 growth stages."""
    events: List[KeyEvent] = []
    # Act I: index.html -> style.css -> start of sakura.js (grow function)
    _schedule_file(events, "index.html", 0.18, 3.05)
    _schedule_file(events, "style.css", 3.30, 5.20)

    # sakura.js split cleanly across exact visual milestones!
    js_lines = FILES["sakura.js"].split("\n")
    events.append(KeyEvent(t=5.38, filename="sakura.js", char_count=0, kind="tab"))

    def emit_range(start_line: int, end_line: int, t0: float, t1: float, include_trailing_nl: bool = True) -> None:
        prefix = "\n".join(js_lines[:start_line])
        base_len = len(prefix) + (1 if start_line > 0 else 0)
        chunk = "\n".join(js_lines[start_line:end_line])
        if include_trailing_nl:
            chunk += "\n"
        # Compute weights
        weights = []
        for idx, ch in enumerate(chunk):
            if ch == "\n":
                w = 2.4
            elif ch == " ":
                w = 0.55
            else:
                w = 0.86 + 0.28 * (((idx * 29 + start_line * 7) % 13) / 12.0)
            weights.append(w)
        total = sum(weights)
        acc = 0.0
        for idx, ch in enumerate(chunk):
            acc += weights[idx]
            t = t0 + (t1 - t0) * (acc / total)
            kind = "enter" if ch == "\n" else "space" if ch == " " else "key"
            if ch == " " and idx > 0 and chunk[idx - 1] in (" ", "\n"):
                kind = "silent"
            events.append(KeyEvent(t=t, filename="sakura.js", char_count=base_len + idx + 1, kind=kind))

    # 5.50 - 7.35: imports + function grow() skeleton (lines 0..15)
    emit_range(0, 15, 5.50, 7.32, include_trailing_nl=True)
    # 7.45 - 8.45: grow(root, UP, ...) triggers wood wave
    emit_range(15, 16, 7.45, 8.45, include_trailing_nl=True)
    # 8.55 - 10.10: tree.wood({ bark: '#3b261f', moss: true });
    emit_range(16, 17, 8.55, 10.10, include_trailing_nl=True)
    # 10.90 - 12.85: tree.bloom({ pinks: SAKURA_PINKS, n: 42000 });
    emit_range(17, 18, 10.90, 12.85, include_trailing_nl=True)
    # 15.65 - 17.85: wind.scatter(petals, { swirl: 0.85, fall: true });
    emit_range(18, 19, 15.65, 17.85, include_trailing_nl=True)
    # 18.25 - 20.15: scene.render({ reflection: 0.72, bloom: 1.4 });
    emit_range(19, 20, 18.25, 20.15, include_trailing_nl=False)

    events.sort(key=lambda e: e.t)
    return events


def state_at_time(events: List[KeyEvent], t: float) -> EditorState:
    cur_file = "index.html"
    cur_count = 0
    last_t = -1.0
    for ev in events:
        if ev.t <= t:
            cur_file = ev.filename
            cur_count = ev.char_count
            if ev.kind != "silent":
                last_t = ev.t
        else:
            break
    text = FILES[cur_file][:cur_count]
    lines = text.split("\n")
    return EditorState(
        filename=cur_file,
        text=text,
        line_num=len(lines),
        col_num=len(lines[-1]) + 1,
        last_key_t=last_t,
    )


def export_clean_source() -> None:
    """Save actual runnable clean reference files inside src/."""
    src_dir = ROOT / "src"
    src_dir.mkdir(parents=True, exist_ok=True)
    for name, content in FILES.items():
        (src_dir / name).write_text(content + "\n", encoding="utf-8")


if __name__ == "__main__":
    export_clean_source()
    evs = build_timeline()
    print(f"Exported clean source files to {ROOT/'src'}, total key events={len(evs)}")
    for name, content in FILES.items():
        max_len = max(len(l) for l in content.splitlines())
        print(f"  {name}: {len(content.splitlines())} lines, max width={max_len} chars")
