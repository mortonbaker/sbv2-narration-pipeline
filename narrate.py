#!/usr/bin/env python3
"""End to end: tokens JSON → reconciled text → wav → per-token timing JSON.

  python narrate.py --tokens chapter.tokens.json --model your-model \
      --out chapter.wav --timing chapter.timing.json

Env: SBV2_API (default http://127.0.0.1:5000/voice)
     SBV2_PATH (default ./Style-Bert-VITS2, for the frontend check)
"""

import argparse
import json

from align import align
from map_timing import map_timing
from reconcile import reconcile_paragraph
from render import render


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tokens", required=True, help="[[{s, r}, …], …] paragraphs")
    ap.add_argument("--model", required=True, help="SBV2 model name")
    ap.add_argument("--out", required=True, help="output wav")
    ap.add_argument("--timing", help="output per-token timing JSON")
    ap.add_argument("--speed", type=float, default=1.0)
    ap.add_argument("--style", default="Neutral")
    ap.add_argument("--style-weight", type=float, default=2.0)
    ap.add_argument("--whisper-model", default="medium")
    a = ap.parse_args()

    paras = json.load(open(a.tokens))
    body = "\n".join(reconcile_paragraph(p) for p in paras)
    render(body, a.model, a.out, a.speed, a.style, a.style_weight)
    if a.timing:
        words = align(a.out, lang="ja", model=a.whisper_model)
        timing = map_timing(paras, words)
        with open(a.timing, "w") as f:
            json.dump(timing, f)
        print(f"[narrate] timing for {len(timing)} tokens -> {a.timing}")


if __name__ == "__main__":
    main()
