"""Reading reconciliation against Style-Bert-VITS2's real text frontend.

Keep kanji where the synthesizer's own frontend (normalize_text +
text_to_sep_kata) reads a token the way your trusted reading says it should
be read — pitch accent preserved — and rewrite the word in kana where it
doesn't, forcing the correct pronunciation.

The oracle matters: raw pyopenjtalk on the raw text is NOT what SBV2 speaks.
SBV2 normalizes first (、 becomes an ASCII comma, …) and then runs its own
G2P, which can parse differently: 「その時、頭の上」 is あたま in raw
pyopenjtalk and トー in SBV2's frontend. Validate against the real one.

Requires the Style-Bert-VITS2 repo importable — set SBV2_PATH.
"""

import difflib
import os
import sys

_SBV2_FE = None


def _sbv2_frontend():
    global _SBV2_FE
    if _SBV2_FE is None:
        path = os.environ.get("SBV2_PATH", "./Style-Bert-VITS2")
        if path not in sys.path:
            sys.path.insert(0, path)
        from style_bert_vits2.nlp.japanese.g2p import text_to_sep_kata
        from style_bert_vits2.nlp.japanese.normalizer import normalize_text

        _SBV2_FE = (normalize_text, text_to_sep_kata)
    return _SBV2_FE


def kata_to_hira(s: str) -> str:
    return "".join(chr(ord(c) - 0x60) if "ァ" <= c <= "ヶ" else c for c in s)


_VOWEL = {}
for _row, _v in (
    ("あかがさざただなはばぱまやらわゃ", "あ"),
    ("いきぎしじちぢにひびぴみり", "い"),
    ("うくぐすずつづぬふぶぷむゆるゅ", "う"),
    ("えけげせぜてでねへべぺめれ", "え"),
    ("おこごそぞとどのほぼぽもよろをょ", "お"),
):
    for _c in _row:
        _VOWEL[_c] = _v


def canon(reading: str) -> str:
    """Comparison form: hira, ー expanded to the preceding vowel, long-vowel
    spellings unified (とう/とー/とお compare equal — same pronunciation)."""
    h = kata_to_hira(reading)
    out = []
    for c in h:
        prev_v = _VOWEL.get(out[-1], out[-1]) if out else ""
        if c == "ー":
            out.append(prev_v or "ー")
        elif c == "う" and prev_v == "お":
            out.append("お")
        elif c == "い" and prev_v == "え":
            out.append("え")
        else:
            out.append(c)
    return "".join(out)


def frontend_spans(text: str):
    """(normalized_text, [(start, end, katakana), …]) via SBV2's frontend."""
    normalize_text, text_to_sep_kata = _sbv2_frontend()
    norm = normalize_text(text)
    sep_text, sep_kata = text_to_sep_kata(norm, raise_yomi_error=False)
    spans, pos = [], 0
    for surf, kata in zip(sep_text, sep_kata):
        idx = norm.find(surf, pos) if surf else -1
        if idx < 0:
            idx = pos
        spans.append((idx, idx + len(surf), kata))
        pos = idx + len(surf)
    return norm, spans


def raw_to_norm_map(text: str, norm: str):
    """Char-position map raw text → normalized text, via difflib."""
    m = list(range(len(text) + 1))
    sm = difflib.SequenceMatcher(None, text, norm, autojunk=False)
    for _tag, i1, i2, j1, j2 in sm.get_opcodes():
        for k in range(i1, i2 + 1):
            m[k] = min(j1 + (k - i1), j2)
    m[len(text)] = len(norm)
    return m


def has_kanji(s: str) -> bool:
    return any("一" <= c <= "鿿" for c in s)


def reconcile_paragraph(tokens):
    """tokens: [{"s": surface, "r": reading-or-None}, …] → SBV2 input text."""
    text = "".join(t.get("s", "") for t in tokens)
    if not text.strip():
        return text
    try:
        norm, spans = frontend_spans(text)
    except Exception:
        return text  # frontend unavailable → raw text, SBV2 reads it as-is
    raw2norm = raw_to_norm_map(text, norm)

    out, tpos = [], 0
    for t in tokens:
        s, r = t.get("s", ""), t.get("r")
        tstart, tend = raw2norm[tpos], raw2norm[tpos + len(s)]
        tpos += len(s)
        if not r or not has_kanji(s):
            out.append(s)
            continue
        inside = [sp for sp in spans if sp[0] >= tstart and sp[1] <= tend]
        crossing = any(
            sp[0] < tend and sp[1] > tstart and (sp[0] < tstart or sp[1] > tend) for sp in spans
        )
        if crossing:
            # frontend fused this token into a larger word (一+匹 → いっぴき):
            # the fused sandhi reading is right, keep the kanji
            out.append(s)
            continue
        if sum(sp[1] - sp[0] for sp in inside) != (tend - tstart):
            out.append(r)  # alignment gap → kana (safe: your reading)
            continue
        fe_read = "".join(sp[2] for sp in inside)
        out.append(s if (not fe_read or canon(fe_read) == canon(r)) else r)
    return "".join(out)
