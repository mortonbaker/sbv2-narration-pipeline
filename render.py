"""Chunked SBV2 render: reconciled text → one stitched wav.

Paragraph-unit synthesis so the model shapes intra-paragraph prosody;
deliberate stitched gaps at paragraph boundaries; per-chunk silence trim and
loudness normalization so a long chapter doesn't drift.
"""

import io
import os
import re
import urllib.parse
import urllib.request
import wave

import numpy as np

GAP_INTRA = 0.35   # s between chunks of one paragraph
GAP_PARA = 1.2     # s between paragraphs (jittered per paragraph)
MAX_CHARS = 120    # SBV2 quality degrades on very long inputs
TARGET_RMS = 0.06  # per-chunk loudness normalization
API = os.environ.get("SBV2_API", "http://127.0.0.1:5000/voice")


def chunks(body: str):
    """[(text, trailing_gap_seconds), …] — sentence-boundary splits."""
    out = []
    paras = [p.strip() for p in body.split("\n") if p.strip()]
    for pi, para in enumerate(paras):
        if len(para) <= MAX_CHARS:
            pieces = [para]
        else:
            sents = [s for s in re.split(r"(?<=[。!?」])", para) if s.strip()]
            pieces, buf = [], ""
            for s in sents:
                if buf and len(buf) + len(s) > MAX_CHARS:
                    pieces.append(buf)
                    buf = s
                else:
                    buf += s
            if buf:
                pieces.append(buf)
        for i, piece in enumerate(pieces):
            last = i == len(pieces) - 1
            if not last:
                gap = GAP_INTRA
            elif pi < len(paras) - 1:
                gap = GAP_PARA * (0.85 + 0.3 * ((pi * 2654435761) % 100) / 100)
            else:
                gap = 0.0
            out.append((piece, gap))
    return out


def tts(text, model, speed=1.0, style="Neutral", style_weight=2.0):
    q = urllib.parse.urlencode({
        "text": text,
        "model_name": model,
        "speaker_id": 0,
        "language": "JP",
        "length": 1.0 / speed,
        "style": style,
        "style_weight": style_weight,
    })
    raw = urllib.request.urlopen(f"{API}?{q}", timeout=600).read()
    with wave.open(io.BytesIO(raw)) as w:
        sr = w.getframerate()
        x = np.frombuffer(w.readframes(w.getnframes()), dtype="<i2").astype("float32") / 32767
    return x, sr


def render(body, model, out_path, speed=1.0, style="Neutral", style_weight=2.0):
    pieces, sr = [], 44100
    for i, (text, gap) in enumerate(chunks(body), 1):
        x, sr = tts(text, model, speed, style, style_weight)
        loud = np.abs(x) > 0.006
        if loud.any():
            s, e = int(np.argmax(loud)), len(loud) - int(np.argmax(loud[::-1]))
            m = int(sr * 0.15)
            x = x[max(0, s - m):min(len(x), e + m)]
        rms = float(np.sqrt(np.mean(x**2))) if len(x) else 0.0
        if rms > 1e-4:
            x = np.clip(x * (TARGET_RMS / rms), -1.0, 1.0)
        print(f"[render] chunk {i}: {len(x)/sr:.1f}s rms={rms:.3f}", flush=True)
        pieces.append(x)
        if gap:
            pieces.append(np.zeros(int(sr * gap), dtype=x.dtype))

    audio = np.concatenate(pieces)
    pcm = (np.clip(audio, -1, 1) * 32767).astype("<i2")
    with wave.open(out_path, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(sr)
        w.writeframes(pcm.tobytes())
    print(f"[render] wrote {out_path} ({len(audio)/sr:.1f}s)", flush=True)
    return out_path
