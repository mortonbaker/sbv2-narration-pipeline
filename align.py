"""Word-level timestamps for a rendered chapter via faster-whisper.

Emits [{"w": word, "s": start_sec, "e": end_sec}, …]. Whisper's transcript
will not match your text exactly — that's fine; map_timing.py aligns by
character with difflib and interpolates the gaps.
"""

import argparse
import json

from faster_whisper import WhisperModel


def align(audio_path, lang="ja", model="medium"):
    m = WhisperModel(model, device="auto")
    segments, _ = m.transcribe(audio_path, language=lang, word_timestamps=True)
    words = []
    for seg in segments:
        for w in seg.words or []:
            words.append({"w": w.word, "s": round(w.start, 3), "e": round(w.end, 3)})
    return words


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--audio", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--lang", default="ja")
    ap.add_argument("--model", default="medium")
    a = ap.parse_args()
    words = align(a.audio, a.lang, a.model)
    with open(a.out, "w") as f:
        json.dump(words, f, ensure_ascii=False)
    print(f"[align] {len(words)} words -> {a.out}")
