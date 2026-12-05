"""Translate the same lines through every available MT backend, side by side.

Why this exists: "the translation is bad" is not actionable until you can see
which stage is bad. This runs ONLY the translation stage, on text you type, so
there is no microphone, no VAD, no recognizer and no browser in the picture. If
the output here is good and your captions are not, the problem is upstream. If
the output here is bad, you are looking at the thing to fix.

    python -m tools.compare_mt
    python -m tools.compare_mt --target hi
    python -m tools.compare_mt --text "कल का मीटिंग कैंसिल हो गया"

Loading both backends downloads whichever models are not already cached and
holds them in memory together, so run it when nothing else is using the GPU.
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.config import MTConfig  # noqa: E402
from app.pipeline.translate import (  # noqa: E402
    IndicTrans2Backend,
    NLLBBackend,
    OpusMTBackend,
    Translator,
)

# Real captions from a live call, kept verbatim. The first is the one that
# exposed the problem: opus-mt renders कैंसिल as an invented proper noun.
SAMPLES = [
    "भाई कल का मीटिंग कैंसिल हो गया हमारा तो कल आराम से सो",
    "हेलो भाई, आप कैसे हो आज",
    "ऐसे सिर्फ नॉर्मल एक छोटा सा चेंज करना है",
    "कल का deadline slip हो गया है",
    "मैंने वो फाइल अपलोड कर दी है, तुम चेक कर लेना",
]


def build(name: str, cfg: MTConfig):
    cls = {"indictrans2": IndicTrans2Backend, "nllb": NLLBBackend, "opus": OpusMTBackend}[name]
    t0 = time.perf_counter()
    backend = cls(cfg)
    return Translator(backend=backend, config=cfg), time.perf_counter() - t0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--text", action="append", help="a line to translate; repeatable")
    ap.add_argument("--target", default="en", choices=["en", "hi"])
    ap.add_argument("--source", default="hinglish", choices=["auto", "hi", "en", "hinglish"])
    ap.add_argument("--beams", type=int, default=None, help="override beam width")
    ap.add_argument("--only", choices=["indictrans2", "nllb", "opus"], help="run just one backend")
    args = ap.parse_args(argv)

    lines = args.text or SAMPLES
    wanted = [args.only] if args.only else ["indictrans2", "nllb", "opus"]

    cfg = MTConfig()
    if args.beams is not None:
        cfg.num_beams = args.beams

    ready: dict[str, Translator] = {}
    for name in wanted:
        try:
            translator, secs = build(name, cfg)
            ready[name] = translator
            print(f"  {name:<12} {translator.description}  (loaded in {secs:.1f}s)", file=sys.stderr)
        except Exception as exc:
            print(f"  {name:<12} UNAVAILABLE: {type(exc).__name__}: {exc}", file=sys.stderr)

    if not ready:
        print("\nNo backend loaded. Nothing to compare.", file=sys.stderr)
        return 1

    print(f"\nbeams={cfg.num_beams}  target={args.target}\n")
    for line in lines:
        print(f"  SOURCE  {line}")
        for name, translator in ready.items():
            t0 = time.perf_counter()
            try:
                result = translator.translate_unit(line, args.target, args.source, num_beams=args.beams)
                ms = (time.perf_counter() - t0) * 1000.0
                print(f"  {name:<7} {result.text}    [{result.route}, {ms:.0f} ms]")
            except Exception as exc:
                print(f"  {name:<7} FAILED: {type(exc).__name__}: {exc}")
        print()

    if len(ready) > 1:
        print("Read the rows against each other, then set MT_BACKEND in backend/.env", file=sys.stderr)
        print("to whichever won and restart the server.", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
