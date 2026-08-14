#!/usr/bin/env python3
"""Find live misreadings in chapters rendered before the real-frontend check.

A token is a LIVE misreading iff the old check (raw pyopenjtalk on raw text)
agreed with your reading — so the kanji was kept — but SBV2's real frontend
reads it differently. Tokens the old check already forced to kana are fine
on disk.

  python audit.py corpus/*.tokens.json
"""

import json
import sys

import pyopenjtalk

from reconcile import canon, frontend_spans, has_kanji, kata_to_hira, raw_to_norm_map


def pj_spans(text):
    spans, pos = [], 0
    for w in pyopenjtalk.run_frontend(text):
        surf = w.get("string", "")
        idx = text.find(surf, pos) if surf else pos
        if idx < 0:
            idx = pos
        spans.append((idx, idx + len(surf), w.get("pron") or w.get("read") or ""))
        pos = idx + len(surf)
    return spans


def audit_paragraph(tokens):
    text = "".join(t.get("s", "") for t in tokens)
    if not text.strip():
        return []
    try:
        norm, fe = frontend_spans(text)
        pj = pj_spans(text)
    except Exception:
        return []
    raw2norm = raw_to_norm_map(text, norm)
    bad, tpos = [], 0
    for t in tokens:
        s, r = t.get("s", ""), t.get("r")
        a, b = tpos, tpos + len(s)
        tpos = b
        if not r or not has_kanji(s):
            continue
        pin = [sp for sp in pj if sp[0] >= a and sp[1] <= b]
        pcross = any(sp[0] < b and sp[1] > a and (sp[0] < a or sp[1] > b) for sp in pj)
        if pcross or sum(sp[1] - sp[0] for sp in pin) != len(s):
            continue
        old = "".join(sp[2] for sp in pin)
        if old and kata_to_hira(old) != r:
            continue  # old check already forced kana — audio is correct
        na, nb = raw2norm[a], raw2norm[b]
        fin = [sp for sp in fe if sp[0] >= na and sp[1] <= nb]
        fcross = any(sp[0] < nb and sp[1] > na and (sp[0] < na or sp[1] > nb) for sp in fe)
        if fcross or sum(sp[1] - sp[0] for sp in fin) != (nb - na):
            continue
        fe_read = "".join(sp[2] for sp in fin)
        if fe_read and canon(fe_read) != canon(r):
            bad.append(f"{s}({r}→{kata_to_hira(fe_read)})")
    return bad


def main():
    total = 0
    for path in sys.argv[1:]:
        paras = json.load(open(path))
        bad = [x for p in paras for x in audit_paragraph(p)]
        if bad:
            total += 1
            print(f"{path}: {len(bad)}  {' '.join(bad[:8])}")
    print(f"files with live misreadings: {total}")


if __name__ == "__main__":
    main()
