"""Map whisper word timestamps onto your token stream → per-token [start, end].

Char-level alignment with difflib: whisper's transcription won't match the
source text exactly (different kanji/kana choices, mishearings), but enough
characters match to anchor the timeline; unmatched chars interpolate between
neighbors. Tokens with no content chars (punctuation) get null.
"""

import difflib

PUNCT = set("、。「」!?…・()『』〈〉―ー─  \n\t.,\"'—–;:")


def content_chars(s):
    return [c for c in s if c not in PUNCT and not c.isspace()]


def map_timing(paras, whisper_words):
    """paras: [[{"s": …}, …], …]; whisper_words: [{"w","s","e"}, …]
    → flat per-token list of [start, end] or None, in token order."""
    body_chars = []
    for para in paras:
        for t in para:
            body_chars.extend(content_chars(t["s"]))
    wh_chars, wh_times = [], []
    for w in whisper_words:
        chs = content_chars(w["w"])
        if not chs:
            continue
        dur = (w["e"] - w["s"]) / len(chs)
        for i, c in enumerate(chs):
            wh_chars.append(c)
            wh_times.append((w["s"] + i * dur, w["s"] + (i + 1) * dur))

    char_times = [None] * len(body_chars)
    sm = difflib.SequenceMatcher(None, body_chars, wh_chars, autojunk=False)
    for a, b, size in sm.get_matching_blocks():
        for k in range(size):
            char_times[a + k] = wh_times[b + k]
    last = None
    for i in range(len(char_times)):
        if char_times[i] is None and last is not None:
            char_times[i] = last
        elif char_times[i] is not None:
            last = char_times[i]
    for i in range(len(char_times) - 1, -1, -1):
        if char_times[i] is None:
            char_times[i] = char_times[i + 1] if i + 1 < len(char_times) else (0, 0)

    timing, pos = [], 0
    for para in paras:
        for t in para:
            n = len(content_chars(t["s"]))
            if n == 0:
                timing.append(None)
            else:
                timing.append([round(char_times[pos][0], 3), round(char_times[pos + n - 1][1], 3)])
                pos += n
    return timing
