"""Original 22s serene Japanese-pentatonic felt piano, shimmer pad, wind chimes, breeze & creamy typing SFX."""
from __future__ import annotations

import math
import subprocess
import wave
from pathlib import Path
from typing import List

import numpy as np
from scipy.signal import butter, filtfilt

from code_script import KeyEvent

SR = 44100
DURATION = 22.0


def _note_hz(midi: float) -> float:
    return 440.0 * (2.0 ** ((midi - 69.0) / 12.0))


def _lp(sig: np.ndarray, cutoff: float) -> np.ndarray:
    wn = min(0.95, max(0.002, cutoff / (SR * 0.5)))
    b, a = butter(2, wn, btype="low")
    return filtfilt(b, a, sig).astype(np.float32)


def _bp(sig: np.ndarray, lo: float, hi: float) -> np.ndarray:
    r0 = min(0.92, max(0.002, lo / (SR * 0.5)))
    r1 = min(0.96, max(r0 + 0.006, hi / (SR * 0.5)))
    b, a = butter(2, [r0, r1], btype="band")
    return filtfilt(b, a, sig).astype(np.float32)


def _add_stereo(buf: np.ndarray, mono: np.ndarray, start_s: float, gain: float, pan: float = 0.0) -> None:
    i0 = int(start_s * SR)
    if i0 >= buf.shape[0]:
        return
    if i0 < 0:
        mono = mono[-i0:]
        i0 = 0
    end = min(buf.shape[0], i0 + len(mono))
    chunk = mono[:end - i0]
    g_l = gain * math.cos((pan + 1.0) * math.pi * 0.25)
    g_r = gain * math.sin((pan + 1.0) * math.pi * 0.25)
    buf[i0:end, 0] += chunk * g_l
    buf[i0:end, 1] += chunk * g_r


def _felt_piano(freq: float, dur: float, vel: float, rng: np.random.Generator) -> np.ndarray:
    n = int(dur * SR)
    t = np.arange(n, dtype=np.float32) / SR
    # Soft felt attack + warm harmonic decay (stronger fundamental, faster upper partials)
    att = 1.0 - np.exp(-t * 140.0)
    f = freq
    sig = (
        1.00 * np.sin(2.0 * np.pi * f * t) * np.exp(-t * 1.15)
        + 0.36 * np.sin(2.0 * np.pi * f * 2.001 * t) * np.exp(-t * 2.15)
        + 0.14 * np.sin(2.0 * np.pi * f * 3.004 * t) * np.exp(-t * 3.55)
        + 0.06 * np.sin(2.0 * np.pi * f * 4.010 * t) * np.exp(-t * 5.20)
        + 0.025 * np.sin(2.0 * np.pi * f * 0.9985 * t) * np.exp(-t * 1.05)  # subtle warm unison chorus
    )
    # Tiny delicate felt hammer thump
    hammer = _lp(rng.normal(0.0, 1.0, n).astype(np.float32), 680.0) * np.exp(-t * 95.0) * 0.045
    fade_tail = np.clip((dur - t) / 0.12, 0.0, 1.0)
    return ((sig * att + hammer) * fade_tail * vel).astype(np.float32)


def _wind_chime(freq: float, dur: float, vel: float) -> np.ndarray:
    """Sparkling glass/metal Japanese furin wind chime."""
    n = int(dur * SR)
    t = np.arange(n, dtype=np.float32) / SR
    att = 1.0 - np.exp(-t * 420.0)
    sig = (
        0.72 * np.sin(2.0 * np.pi * freq * t) * np.exp(-t * 1.55)
        + 0.32 * np.sin(2.0 * np.pi * freq * 2.756 * t) * np.exp(-t * 3.8)
        + 0.16 * np.sin(2.0 * np.pi * freq * 5.404 * t) * np.exp(-t * 7.2)
    )
    fade_tail = np.clip((dur - t) / 0.18, 0.0, 1.0)
    return (sig * att * fade_tail * vel).astype(np.float32)


def _pad_chord(midis: List[float], dur: float, vel: float, fade_in: float = 0.85, fade_out: float = 1.2) -> np.ndarray:
    n = int(dur * SR)
    t = np.arange(n, dtype=np.float32) / SR
    env = np.clip(t / fade_in, 0.0, 1.0) ** 1.4
    env *= np.clip((dur - t) / fade_out, 0.0, 1.0) ** 1.3
    out_l = np.zeros(n, dtype=np.float32)
    out_r = np.zeros(n, dtype=np.float32)
    for k, m in enumerate(midis):
        f = _note_hz(m)
        # Slow shimmer chorus between L and R
        lfo = 0.5 + 0.5 * np.sin(2.0 * np.pi * (0.14 + 0.03 * k) * t + k * 1.1)
        s_l = np.sin(2.0 * np.pi * (f * 0.9985) * t) + 0.22 * np.sin(2.0 * np.pi * (f * 2.0) * t) * (0.5 + 0.5 * lfo)
        s_r = np.sin(2.0 * np.pi * (f * 1.0015) * t) + 0.22 * np.sin(2.0 * np.pi * (f * 2.0) * t) * (1.0 - 0.5 * lfo)
        gain = 1.0 / math.sqrt(len(midis))
        out_l += s_l * gain * (0.85 if k % 2 == 0 else 1.0)
        out_r += s_r * gain * (1.0 if k % 2 == 0 else 0.85)
    out_l = _lp(out_l, 1500.0) * env * vel
    out_r = _lp(out_r, 1500.0) * env * vel
    return np.stack([out_l, out_r], axis=1)


def _key_sound(rng: np.random.Generator, kind: str) -> np.ndarray:
    """Warm lubed creamy mechanical keyboard switch (ASMR, gentle behind music)."""
    if kind == "space":
        dur = 0.040
        n = int(SR * dur)
        t = np.arange(n, dtype=np.float32) / SR
        noise = rng.normal(0.0, 1.0, n).astype(np.float32)
        click = _bp(noise, 680, 2100) * np.exp(-t * 145.0)
        thock = np.sin(2.0 * np.pi * (145.0 * rng.uniform(0.95, 1.05)) * t * (1.0 + 0.20 * np.exp(-t * 95.0))) * np.exp(-t * 92.0)
        return ((click * 0.26 + thock * 0.72) * 0.34).astype(np.float32)
    if kind == "enter":
        dur = 0.052
        n = int(SR * dur)
        t = np.arange(n, dtype=np.float32) / SR
        noise = rng.normal(0.0, 1.0, n).astype(np.float32)
        click = _bp(noise, 820, 2800) * np.exp(-t * 125.0)
        thock = np.sin(2.0 * np.pi * 158.0 * t * (1.0 + 0.24 * np.exp(-t * 80.0))) * np.exp(-t * 78.0)
        return ((click * 0.32 + thock * 0.76) * 0.42).astype(np.float32)
    if kind == "tab":
        dur = 0.065
        n = int(SR * dur)
        t = np.arange(n, dtype=np.float32) / SR
        sig = np.sin(2.0 * np.pi * 580.0 * t) * np.exp(-t * 68.0) * 0.16
        return sig.astype(np.float32)
    dur = 0.028
    n = int(SR * dur)
    t = np.arange(n, dtype=np.float32) / SR
    noise = rng.normal(0.0, 1.0, n).astype(np.float32)
    pitch = float(rng.uniform(185.0, 245.0))
    click = _bp(noise, 1050, 3200) * np.exp(-t * 195.0)
    thock = np.sin(2.0 * np.pi * pitch * t * (1.0 + 0.16 * np.exp(-t * 110.0))) * np.exp(-t * 118.0)
    return ((click * 0.28 + thock * 0.68) * 0.26).astype(np.float32)


def _stereo_reverb(sig: np.ndarray, wet: float = 0.38) -> np.ndarray:
    """Lush, clean multi-tap stereo feedback-free hall impulse tail."""
    n = sig.shape[0]
    wet_l = np.zeros(n, dtype=np.float32)
    wet_r = np.zeros(n, dtype=np.float32)
    # Prime-spaced lush early reflections & smooth diffuse tail
    taps = [
        (0.037, 0.42, -0.35), (0.061, 0.35, 0.42), (0.097, 0.31, -0.58),
        (0.149, 0.27, 0.52),  (0.211, 0.24, -0.25), (0.293, 0.20, 0.30),
        (0.389, 0.17, -0.45), (0.503, 0.14, 0.48),  (0.641, 0.11, -0.22),
        (0.809, 0.085, 0.28), (0.997, 0.065, -0.30), (1.23, 0.048, 0.35),
        (1.52, 0.032, -0.18),
    ]
    mono_sum = 0.5 * (sig[:, 0] + sig[:, 1])
    for delay_s, g, p in taps:
        d = int(delay_s * SR)
        if d >= n:
            continue
        gl = g * math.cos((p + 1.0) * math.pi * 0.25)
        gr = g * math.sin((p + 1.0) * math.pi * 0.25)
        wet_l[d:] += mono_sum[:n - d] * gl
        wet_r[d:] += mono_sum[:n - d] * gr
    wet_l = _lp(wet_l, 4200.0)
    wet_r = _lp(wet_r, 4200.0)
    out = sig * (1.0 - wet * 0.35) + np.stack([wet_l, wet_r], axis=1) * wet
    return out.astype(np.float32)


def build_sakura_audio(events: List[KeyEvent], out_raw: Path, out_master: Path) -> None:
    """Synthesize and master 22.0s serene stereo soundtrack + synced typing SFX."""
    rng = np.random.default_rng(7711)
    n = int(DURATION * SR)
    music = np.zeros((n, 2), dtype=np.float32)
    sfx = np.zeros((n, 2), dtype=np.float32)

    # --- 1. Evolving Ambient Shimmer Pad (Dmaj9 -> Bm11 -> Gmaj9 -> A6add9 -> Dmaj9) ---
    chords = [
        (0.0,  7.6, [50, 57, 62, 66, 69], 0.14, 1.3, 1.8),    # Dmaj (seed/skeleton - pure & open)
        (7.1,  4.4, [47, 54, 59, 62, 66], 0.18, 0.9, 1.1),    # Bm11 (wood - grounded warmth)
        (10.8, 5.4, [43, 50, 55, 59, 62, 66], 0.28, 0.55, 1.6),  # Gmaj9 (BLOOM eruption!)
        (15.6, 3.8, [45, 52, 57, 61, 64, 66], 0.24, 0.7, 1.4),   # A6add9 (petal swirl!)
        (18.5, 3.5, [50, 57, 62, 64, 66, 69], 0.22, 0.8, 1.5),   # Dmaj9 (grand resolve!)
    ]
    for t0, dur, midis, vel, fi, fo in chords:
        pad = _pad_chord(midis, dur, vel, fade_in=fi, fade_out=fo)
        i0 = int(t0 * SR)
        end = min(n, i0 + pad.shape[0])
        music[i0:end] += pad[:end - i0]

    # --- 2. Felt Piano Sakura Melody (D major pentatonic + warm 9ths: D E F# A B) ---
    # Act I: Crystalline awakening droplets (0.2s - 7.3s)
    mel_act1 = [
        (0.35, 74, 0.22, -0.25), (1.05, 78, 0.19, 0.25), (1.75, 81, 0.24, -0.15),
        (2.55, 76, 0.20, 0.20),  (3.25, 74, 0.21, -0.30), (3.95, 69, 0.22, 0.10),
        (4.60, 74, 0.24, -0.20), (5.15, 76, 0.25, 0.18),  (5.70, 78, 0.27, -0.10),
        (6.30, 81, 0.29, 0.22),  (6.95, 78, 0.23, -0.18),
    ]
    for t, m, v, p in mel_act1:
        _add_stereo(music, _felt_piano(_note_hz(m), 3.1, v, rng), t, 1.0, p)

    # Act II: Grounded warm living wood chords + delicate breath before bloom (7.5s - 10.8s)
    mel_act2 = [
        (7.50, 59, 0.26, -0.35), (7.54, 66, 0.22, 0.15), (7.58, 71, 0.24, 0.30),
        (8.25, 74, 0.25, -0.15), (8.95, 76, 0.27, 0.20),
        (9.55, 78, 0.24, -0.20), (10.10, 81, 0.20, 0.18),
        # Suspended shimmering anticipation note at 10.65s!
        (10.68, 73, 0.22, 0.0), (10.72, 85, 0.15, 0.25),
    ]
    for t, m, v, p in mel_act2:
        _add_stereo(music, _felt_piano(_note_hz(m), 3.2, v, rng), t, 1.0, p)

    # Act III: FULL BLOOM WAVE (11.20s - 16.0s) — lush cascading arpeggio!
    bloom_arp = [
        # Deep blooming root chord
        (11.20, 43, 0.34, -0.35), (11.22, 55, 0.26, -0.15), (11.25, 62, 0.25, 0.10),
        (11.30, 66, 0.28, 0.25),  (11.42, 71, 0.29, -0.22), (11.55, 74, 0.31, 0.18),
        (11.72, 78, 0.32, -0.10), (11.92, 81, 0.30, 0.28),  (12.16, 86, 0.26, 0.0),
        # Flowing secondary wave
        (12.75, 74, 0.26, -0.25), (13.10, 78, 0.27, 0.15),  (13.48, 81, 0.29, -0.18),
        (13.86, 83, 0.26, 0.24),  (14.28, 81, 0.28, -0.10), (14.68, 78, 0.26, 0.22),
        (15.10, 76, 0.25, -0.22), (15.55, 74, 0.24, 0.10),
    ]
    for t, m, v, p in bloom_arp:
        _add_stereo(music, _felt_piano(_note_hz(m), 3.6, v, rng), t, 1.0, p)

    # Act IV: Swirling petals & serene full-tree finale (16.0s - 22.0s)
    mel_act4 = [
        (16.00, 45, 0.30, -0.30), (16.05, 57, 0.24, 0.15), (16.12, 64, 0.25, -0.12),
        (16.25, 69, 0.26, 0.22),  (16.52, 73, 0.25, -0.18), (16.84, 76, 0.27, 0.12),
        (17.18, 78, 0.28, -0.20), (17.56, 81, 0.27, 0.26),  (17.98, 76, 0.24, -0.14),
        # Grand warm resolving Dmaj9 chord
        (18.60, 50, 0.32, -0.32), (18.64, 57, 0.24, 0.20), (18.69, 62, 0.24, -0.15),
        (18.75, 66, 0.26, 0.18),  (18.84, 69, 0.25, -0.10), (18.96, 76, 0.24, 0.24),
        (19.12, 78, 0.25, -0.22), (19.35, 86, 0.20, 0.08),
    ]
    for t, m, v, p in mel_act4:
        _add_stereo(music, _felt_piano(_note_hz(m), 3.9, v, rng), t, 1.0, p)

    # --- 3. Japanese Wind Chimes (sparkling high pentatonic bells!) ---
    chime_notes = [
        (7.48, 86, 0.06, -0.45), (7.66, 90, 0.05, 0.42),
        (11.20, 86, 0.11, -0.55), (11.34, 90, 0.10, 0.50), (11.50, 93, 0.095, -0.25),
        (11.72, 95, 0.085, 0.45), (12.05, 98, 0.075, -0.35), (12.42, 93, 0.065, 0.30),
        (16.02, 90, 0.085, -0.52), (16.22, 93, 0.080, 0.48), (16.46, 95, 0.075, -0.20),
        (16.78, 98, 0.070, 0.35), (17.30, 93, 0.055, -0.40), (18.72, 90, 0.065, 0.28),
        (19.15, 98, 0.055, -0.22), (19.85, 93, 0.045, 0.18),
    ]
    for t, m, v, p in chime_notes:
        _add_stereo(music, _wind_chime(_note_hz(m), 2.5, v), t, 1.0, p)

    # --- 4. Soft Organic Breeze & Transition Swells ---
    t_axis = np.arange(n, dtype=np.float32) / SR
    noise_l = rng.normal(0.0, 1.0, n).astype(np.float32)
    noise_r = rng.normal(0.0, 1.0, n).astype(np.float32)
    wind_l = _bp(noise_l, 220, 1250)
    wind_r = _bp(noise_r, 240, 1320)
    # Gentle breeze enters around bloom (11.0s) and swells during petal vortex (15.8s..20.5s)
    breeze_env = (
        0.012 * np.clip((t_axis - 10.6) / 1.8, 0.0, 1.0)
        + 0.032 * np.exp(-0.5 * ((t_axis - 11.45) / 0.65) ** 2)
        + 0.038 * np.exp(-0.5 * ((t_axis - 16.55) / 1.15) ** 2)
        + 0.018 * np.exp(-0.5 * ((t_axis - 7.45) / 0.50) ** 2)
    )
    breeze_env *= np.clip((DURATION - t_axis) / 1.6, 0.0, 1.0)
    pan_wave = 0.5 + 0.32 * np.sin(2.0 * np.pi * 0.22 * t_axis)
    music[:, 0] += wind_l * breeze_env * pan_wave
    music[:, 1] += wind_r * breeze_env * (1.0 - pan_wave)

    # Lush stereo hall reverb on music bed
    music = _stereo_reverb(music, wet=0.40)

    # --- 5. Sample-accurate Creamy Mechanical Keyboard SFX ---
    for ev in events:
        if ev.kind == "silent":
            continue
        k_sig = _key_sound(rng, ev.kind)
        pan = float(rng.uniform(-0.22, 0.22))
        _add_stereo(sfx, k_sig, ev.t, 0.52, pan)

    # Blend music + gentle tactile typing SFX
    mix = music * 0.88 + sfx * 0.34
    # Gentle fade in (0.18s) & smooth fade out (0.85s tail)
    fade_in = np.clip(t_axis / 0.18, 0.0, 1.0)
    fade_out = np.clip((DURATION - t_axis) / 0.85, 0.0, 1.0) ** 1.3
    mix *= (fade_in * fade_out)[:, None]

    # Soft safety normalization before writing WAV
    peak = float(np.max(np.abs(mix)))
    if peak > 0.01:
        mix = mix / max(peak, 1.0) * 0.90

    out_raw.parent.mkdir(parents=True, exist_ok=True)
    pcm = np.clip(mix * 32767.0, -32767, 32767).astype(np.int16)
    with wave.open(str(out_raw), "wb") as wf:
        wf.setnchannels(2)
        wf.setsampwidth(2)
        wf.setframerate(SR)
        wf.writeframes(pcm.tobytes())

    # Two-step precision master targeting -14.0 LUFS integrated, <= -1.5 dBTP
    tmp_norm = out_master.with_name(out_master.stem + "_tmp.wav")
    subprocess.run([
        "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
        "-i", str(out_raw),
        "-af", "loudnorm=I=-14.0:TP=-1.5:LRA=9.0,alimiter=limit=0.84:level=disabled",
        "-ar", "48000", "-ac", "2",
        str(tmp_norm),
    ], check=True)
    # Measure exact integrated loudness and trim cleanly to -14.0 LUFS
    res = subprocess.run(
        ["ffmpeg", "-i", str(tmp_norm), "-af", "ebur128", "-f", "null", "-"],
        capture_output=True, text=True, check=True,
    )
    trim_db = 0.0
    for line in res.stderr.splitlines():
        if line.strip().startswith("I:") and "LUFS" in line:
            try:
                cur_lufs = float(line.split("I:")[1].split("LUFS")[0].strip())
                trim_db = -14.0 - cur_lufs
            except ValueError:
                pass
    subprocess.run([
        "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
        "-i", str(tmp_norm),
        "-af", f"volume={trim_db:.2f}dB,alimiter=limit=0.84:level=disabled",
        "-ar", "48000", "-ac", "2",
        str(out_master),
    ], check=True)
    tmp_norm.unlink(missing_ok=True)


if __name__ == "__main__":
    from code_script import build_timeline
    out_dir = Path(__file__).resolve().parent / "out"
    evs = build_timeline()
    build_sakura_audio(evs, out_dir / "audio_raw.wav", out_dir / "audio_master.wav")
    print("Audio built successfully:", out_dir / "audio_master.wav")
