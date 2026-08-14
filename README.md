# sbv2-narration-pipeline

Long-form Japanese narration with [Style-Bert-VITS2](https://github.com/litagin02/Style-Bert-VITS2),
with two things most pipelines get wrong:

1. **Reading correction that validates against the synthesizer's real frontend** —
   not against a lookalike parser that reads the text differently.
2. **Word-level karaoke timing** for read-along highlighting, produced by
   aligning a faster-whisper transcript back onto your token stream.

Built for a family language-learning app that narrates generated and imported
stories (Aozora Bunko etc.) with per-word highlight sync. Extracted here
because the core bug it fixes affects anyone narrating long Japanese text
with SBV2.

## The bug this exists to fix

Our narrator read 「その時、**頭**の上で…」 as ソノトキ、**トー**ノウエ —
*tou* instead of *atama*. The pipeline *had* a reading check: run pyopenjtalk
over the paragraph, compare against trusted readings (Sudachi +
[yomikata](https://github.com/passaglia/yomikata) BERT heteronym
disambiguation), and rewrite any disagreeing word in kana.

The check passed. Raw pyopenjtalk on the raw text reads あたま. But SBV2
doesn't synthesize the raw text: it runs `normalize_text` first (「、」
becomes an ASCII comma, among other changes) and then its own G2P — which
parses the normalized sentence differently:

```
raw pyopenjtalk("その時、頭の上")            → その[ソノ] 時[トキ] 頭[アタマ] …
SBV2 text_to_sep_kata(normalize("同上"))    → その[ソノ] 時[トキ] ,[,] 頭[トー] …
```

**Checking against any oracle other than the one that actually speaks
validates nothing.** An audit of our full corpus (~200 narrated chapters)
found 19 chapters with live misreadings, all the same shape: single-kanji
nouns falling back to on'yomi in specific punctuation/context environments —
頭→トー, 店→テン, 戸→コ, 紙→シ, 話→ワ, 中→チュー, 首→シュ.

`reconcile.py` therefore uses SBV2's own `normalize_text` +
`text_to_sep_kata` as the reference frontend, char-span-aligned through the
normalizer with difflib.

## Why not just write everything in kana?

Because kanji is what disambiguates **pitch accent** between homophones
(0 = low, 1 = high per mora, via SBV2's own G2P):

| input | accent | |
|---|---|---|
| 紙を切る / 髪を切る | カ0ミ1… | rises — paper / hair |
| 神を切る | **カ1ミ0**… | falls — god |
| かみを切る | カ0ミ1… | kana always picks one; wrong whenever you meant 神 |
| 橋を渡る | ハ0シ1 | bridge |
| はしを渡る | **ハ1シ0** | read with *chopsticks* accent |

All-kana input also degrades SBV2's prosody in a second way: the model is
conditioned on BERT embeddings of the input text, and a char-level Japanese
BERT extracts far more signal from 頭 than from あたま.

So the policy is: **keep kanji wherever the synthesizer provably reads it
correctly; force kana only where it provably doesn't.** Readings that differ
only in long-vowel spelling (とう/とー/とお) count as agreement. Words the
frontend fuses into larger units (一+匹 → いっぴき) keep their kanji — the
fused sandhi reading is right and the split citation reading is wrong.

## Pipeline

```
text + trusted per-token readings          [[{"s":"頭","r":"あたま"},…],…]
        │
        ▼
reconcile.py     validate vs SBV2's real frontend → mixed kanji/kana text
        ▼
render.py        sentence-boundary chunks ≤120 chars → SBV2 HTTP API
                 → silence-trim, RMS-normalize, stitch with paragraph gaps
        ▼
align.py         faster-whisper word timestamps over the finished audio
        ▼
map_timing.py    difflib char alignment transcript ⇄ tokens
                 → per-token [start, end] for karaoke highlight
```

Readings can come from any morphological analyzer. We use SudachiPy
normalized forms with a BERT heteronym-correction pass; the pipeline only
cares that `r` is the reading you want spoken.

## Usage

```bash
# assumes: SBV2 server running (server_fastapi.py), SBV2 repo importable
export SBV2_PATH=/path/to/Style-Bert-VITS2   # for the frontend check
export SBV2_API=http://127.0.0.1:5000/voice

python narrate.py --tokens chapter.tokens.json --model your-model \
    --out chapter.wav --timing chapter.timing.json

python audit.py corpus/*.tokens.json   # find live misreadings in old renders
```

Token format: JSON, paragraphs of tokens, each `{"s": surface, "r": reading
or null}`. Punctuation has `"r": null`. See `examples/`.

## License

AGPL-3.0 — `reconcile.py` imports Style-Bert-VITS2's NLP modules, and this
repo follows its license. No voice models are included or distributed;
bring your own.
