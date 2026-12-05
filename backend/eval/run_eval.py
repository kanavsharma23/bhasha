"""Benchmark ASR and translation backends on your own audio.

This is what turns the project from "I built a captioning extension" into "I
measured three open Hinglish recognizers on self-collected code-mixed meeting
speech and chose one on evidence". It is also the only honest way to answer
whether swapping Whisper for a purpose-built model actually helps *your* audio,
rather than taking a model card's benchmark on faith.

Usage
-----
Build a manifest - one JSON object per line:

    {"audio": "clips/001.wav", "text": "कल का deadline slip हो गया है",
     "translation": "yesterday's deadline slipped", "target": "en"}

``audio`` and ``text`` are required. ``translation`` is optional; supply it and
the translation stage is scored too. Paths are relative to the manifest.

Then:

    python -m eval.run_eval --manifest clips/manifest.jsonl --asr whisper nemotron
    python -m eval.run_eval --manifest clips/manifest.jsonl --asr whisper --mt opus indictrans2

Output: a per-clip CSV, a markdown summary table ready to paste into a report,
and a JSON blob with everything.

Metrics
-------
``WER``/``CER``
    Strict: case folded, punctuation stripped, script preserved. Measures
    whether the model produced your reference's exact convention.

``WER-SA``
    Script-agnostic. Collapses Devanagari and Latin to a shared consonant
    skeleton, so "deadline" and "डेडलाइन" stop counting as an error. Measures
    whether the model heard the right words regardless of how either side
    wrote them. Lenient by construction, so it is a lower bound.

**Read both.** A large gap between WER and WER-SA means the model heard
correctly but transcribed in a different convention than your reference - a
data-preparation finding, not a model weakness. That distinction is the single
most useful thing this harness tells you, and it is invisible if you report one
number.

``chrF``
    Translation quality. Character-level F-score, which handles morphologically
    rich languages far better than BLEU and does not need Hindi tokenization.

``RTF``
    Realtime factor: audio seconds per wall second. Below 1.0 cannot caption
    live, whatever its WER.
"""
from __future__ import annotations

import argparse
import csv
import json
import logging
import statistics
import sys
import time
from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Optional

import numpy as np

from app.config import SAMPLE_RATE, Settings
from eval.normalize_text import (
    code_mix_ratio,
    light_normalize,
    script_agnostic_normalize,
)

logger = logging.getLogger("eval")


# ---------------------------------------------------------------- metrics

def edit_distance(ref: list, hyp: list) -> int:
    """Levenshtein distance over token lists. Plain DP, two rows."""
    if not ref:
        return len(hyp)
    if not hyp:
        return len(ref)
    previous = list(range(len(hyp) + 1))
    for i, r in enumerate(ref, start=1):
        current = [i] + [0] * len(hyp)
        for j, h in enumerate(hyp, start=1):
            current[j] = min(
                previous[j] + 1,          # deletion
                current[j - 1] + 1,       # insertion
                previous[j - 1] + (r != h),  # substitution
            )
        previous = current
    return previous[-1]


def wer(reference: str, hypothesis: str) -> float:
    ref = reference.split()
    if not ref:
        return 0.0 if not hypothesis.split() else 1.0
    return edit_distance(ref, hypothesis.split()) / len(ref)


def cer(reference: str, hypothesis: str) -> float:
    ref = list(reference.replace(" ", ""))
    if not ref:
        return 0.0 if not hypothesis.strip() else 1.0
    return edit_distance(ref, list(hypothesis.replace(" ", ""))) / len(ref)


def chrf(reference: str, hypothesis: str, max_n: int = 6, beta: float = 2.0) -> float:
    """chrF: character n-gram F-score, the standard choice for Indic MT.

    Implemented here rather than pulled from sacrebleu so the harness has no
    extra dependency and runs anywhere the backend does. Follows the standard
    formulation: average precision and recall over character n-grams up to
    ``max_n``, combined with recall weighted ``beta`` times precision.
    """
    def ngrams(text: str, n: int) -> dict:
        chars = text.replace(" ", "")
        counts: dict = {}
        for i in range(len(chars) - n + 1):
            gram = chars[i:i + n]
            counts[gram] = counts.get(gram, 0) + 1
        return counts

    precisions, recalls = [], []
    for n in range(1, max_n + 1):
        ref_grams = ngrams(reference, n)
        hyp_grams = ngrams(hypothesis, n)
        if not ref_grams and not hyp_grams:
            continue
        overlap = sum(min(c, hyp_grams.get(g, 0)) for g, c in ref_grams.items())
        hyp_total = sum(hyp_grams.values())
        ref_total = sum(ref_grams.values())
        precisions.append(overlap / hyp_total if hyp_total else 0.0)
        recalls.append(overlap / ref_total if ref_total else 0.0)

    if not precisions:
        return 0.0
    precision = statistics.mean(precisions)
    recall = statistics.mean(recalls)
    if precision + recall == 0:
        return 0.0
    beta_sq = beta ** 2
    return (1 + beta_sq) * precision * recall / (beta_sq * precision + recall)


# ---------------------------------------------------------------- data

@dataclass
class Clip:
    audio: Path
    text: str
    translation: Optional[str] = None
    target: str = "en"
    source: str = "hinglish"
    clip_id: str = ""


@dataclass
class ClipResult:
    clip_id: str
    asr_backend: str
    mt_backend: str
    reference: str
    hypothesis: str
    wer: float
    wer_sa: float
    cer: float
    audio_s: float
    asr_ms: float
    rtf: float
    code_mix: float
    reference_translation: str = ""
    hypothesis_translation: str = ""
    chrf: float = 0.0
    mt_ms: float = 0.0


def load_manifest(path: Path) -> list[Clip]:
    clips: list[Clip] = []
    base = path.parent
    with path.open(encoding="utf-8") as fh:
        for line_no, line in enumerate(fh, start=1):
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                raise SystemExit(f"{path}:{line_no}: bad JSON - {exc}")
            if "audio" not in row or "text" not in row:
                raise SystemExit(f"{path}:{line_no}: every line needs 'audio' and 'text'")
            audio = Path(row["audio"])
            if not audio.is_absolute():
                audio = base / audio
            if not audio.exists():
                raise SystemExit(f"{path}:{line_no}: no such audio file: {audio}")
            clips.append(Clip(
                audio=audio,
                text=row["text"],
                translation=row.get("translation"),
                target=row.get("target", "en"),
                source=row.get("source", "hinglish"),
                clip_id=row.get("id") or audio.stem,
            ))
    if not clips:
        raise SystemExit(f"{path}: no usable clips found")
    return clips


# ---------------------------------------------------------------- run

def evaluate(
    clips: list[Clip],
    asr_names: list[str],
    mt_names: list[str],
    settings: Settings,
    hotwords: str = "",
) -> list[ClipResult]:
    from app.pipeline.asr import build_asr
    from app.pipeline.translate import Translator
    from app.selftest import load_wav

    results: list[ClipResult] = []

    # Audio is decoded once and reused across every backend, so differences in
    # the numbers come from the models rather than from decoding variance.
    decoded = {}
    for clip in clips:
        decoded[clip.clip_id] = load_wav(clip.audio)

    for asr_name in asr_names:
        settings.asr.backend = asr_name
        try:
            asr = build_asr(settings.asr)
        except Exception as exc:
            print(f"  !! skipping ASR backend {asr_name}: {exc}")
            continue
        if hasattr(asr, "warmup"):
            asr.warmup()

        for mt_name in mt_names:
            settings.mt.backend = mt_name
            translator = Translator(config=settings.mt)
            # A cache would make the second clip of a repeated sentence free and
            # distort the timings this harness exists to measure.
            translator.cache.capacity = 0
            if hasattr(translator, "warmup"):
                translator.warmup("en")

            label = f"{asr.description} + {translator.description}"
            print(f"\n  {label}")
            print("  " + "-" * 68)

            for clip in clips:
                audio = decoded[clip.clip_id]
                from app.pipeline.asr.base import language_for_source_mode
                language = language_for_source_mode(clip.source)

                t0 = time.perf_counter()
                asr_result = asr.transcribe(
                    audio, language=language, partial=False, hotwords=hotwords or None
                )
                asr_ms = (time.perf_counter() - t0) * 1000.0
                audio_s = len(audio) / SAMPLE_RATE

                ref_strict = light_normalize(clip.text)
                hyp_strict = light_normalize(asr_result.text)
                ref_sa = script_agnostic_normalize(clip.text)
                hyp_sa = script_agnostic_normalize(asr_result.text)

                row = ClipResult(
                    clip_id=clip.clip_id,
                    asr_backend=asr.description,
                    mt_backend=translator.description,
                    reference=clip.text,
                    hypothesis=asr_result.text,
                    wer=wer(ref_strict, hyp_strict),
                    wer_sa=wer(ref_sa, hyp_sa),
                    cer=cer(ref_strict, hyp_strict),
                    audio_s=audio_s,
                    asr_ms=asr_ms,
                    rtf=(audio_s / (asr_ms / 1000.0)) if asr_ms > 0 else 0.0,
                    code_mix=code_mix_ratio(clip.text),
                )

                if clip.translation:
                    t0 = time.perf_counter()
                    mt_result = translator.translate_unit(
                        asr_result.text, clip.target, clip.source
                    )
                    row.mt_ms = (time.perf_counter() - t0) * 1000.0
                    row.reference_translation = clip.translation
                    row.hypothesis_translation = mt_result.text
                    row.chrf = chrf(
                        light_normalize(clip.translation),
                        light_normalize(mt_result.text),
                    )

                results.append(row)
                print(f"    {clip.clip_id:16} WER {row.wer:5.1%}  WER-SA {row.wer_sa:5.1%}"
                      f"  RTF {row.rtf:5.1f}x" + (f"  chrF {row.chrf:5.1%}" if clip.translation else ""))

    return results


def summarize(results: list[ClipResult]) -> list[dict]:
    groups: dict[tuple[str, str], list[ClipResult]] = {}
    for row in results:
        groups.setdefault((row.asr_backend, row.mt_backend), []).append(row)

    summary = []
    for (asr_name, mt_name), rows in groups.items():
        scored_mt = [r for r in rows if r.reference_translation]
        summary.append({
            "asr": asr_name,
            "mt": mt_name,
            "clips": len(rows),
            "wer": statistics.mean(r.wer for r in rows),
            "wer_sa": statistics.mean(r.wer_sa for r in rows),
            "cer": statistics.mean(r.cer for r in rows),
            "rtf": statistics.mean(r.rtf for r in rows),
            "asr_ms": statistics.mean(r.asr_ms for r in rows),
            "chrf": statistics.mean(r.chrf for r in scored_mt) if scored_mt else None,
            "mt_ms": statistics.mean(r.mt_ms for r in scored_mt) if scored_mt else None,
            "audio_s": sum(r.audio_s for r in rows),
        })
    summary.sort(key=lambda row: row["wer"])
    return summary


def markdown_table(summary: list[dict]) -> str:
    lines = [
        "| ASR | MT | clips | WER | WER-SA | CER | chrF | RTF | ASR ms |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in summary:
        chrf_cell = f"{row['chrf']:.1%}" if row["chrf"] is not None else "-"
        lines.append(
            f"| {row['asr']} | {row['mt']} | {row['clips']} | {row['wer']:.1%} | "
            f"{row['wer_sa']:.1%} | {row['cer']:.1%} | {chrf_cell} | "
            f"{row['rtf']:.1f}x | {row['asr_ms']:.0f} |"
        )
    return "\n".join(lines)


def main(argv: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m eval.run_eval",
        description="Score ASR and translation backends on your own clips.",
    )
    parser.add_argument("--manifest", required=True, help="JSONL manifest")
    parser.add_argument("--asr", nargs="+", default=["auto"],
                        help="backends to compare: whisper nemotron srota stub")
    parser.add_argument("--mt", nargs="+", default=["none"],
                        help="translation backends: none opus indictrans2")
    parser.add_argument("--hotwords", default="", help="domain vocabulary for every clip")
    parser.add_argument("--out", default="eval_results", help="output path prefix")
    parser.add_argument("--profile", default="quality",
                        help="latency profile; quality is right for offline scoring")
    parser.add_argument("--verbose", "-v", action="store_true")
    args = parser.parse_args(argv)

    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.WARNING,
        format="%(levelname)-7s %(name)s: %(message)s",
    )

    clips = load_manifest(Path(args.manifest))
    settings = Settings()
    settings.apply_profile(args.profile)
    settings.server.save_transcripts = False

    scored_translations = sum(1 for c in clips if c.translation)
    print("=" * 72)
    print(f"  clips        : {len(clips)} ({scored_translations} with reference translations)")
    print(f"  total audio  : {sum(1 for _ in clips)} files")
    print(f"  asr backends : {', '.join(args.asr)}")
    print(f"  mt backends  : {', '.join(args.mt)}")
    print("=" * 72)

    results = evaluate(clips, args.asr, args.mt, settings, args.hotwords)
    if not results:
        print("\n  No backend produced results. Check the skip messages above.")
        return 2

    summary = summarize(results)

    # per-clip CSV
    csv_path = Path(f"{args.out}.csv")
    with csv_path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(asdict(results[0]).keys()))
        writer.writeheader()
        for row in results:
            writer.writerow(asdict(row))

    table = markdown_table(summary)
    md_path = Path(f"{args.out}.md")
    md_path.write_text(
        "# Backend comparison\n\n" + table
        + "\n\n**WER** is strict (script preserved). **WER-SA** is script-agnostic:"
          " it collapses Devanagari and Latin to a shared consonant skeleton, so"
          " a transliteration-convention difference does not count as a"
          " recognition error. A large gap between the two means the model heard"
          " correctly but wrote in a different convention than the reference.\n"
          "\n**RTF** is the realtime factor: audio seconds per wall second."
          " Below 1.0 cannot caption live.\n",
        encoding="utf-8",
    )

    json_path = Path(f"{args.out}.json")
    json_path.write_text(
        json.dumps({"summary": summary, "clips": [asdict(r) for r in results]},
                   ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    print("\n\n  summary")
    print("  " + "=" * 68)
    print(table)
    print()
    print(f"  wrote {csv_path}, {md_path}, {json_path}")

    best = summary[0]
    print(f"\n  lowest WER: {best['asr']} at {best['wer']:.1%} "
          f"(script-agnostic {best['wer_sa']:.1%}, {best['rtf']:.1f}x realtime)")
    if best["rtf"] < 1.0:
        print("  !  that backend is slower than realtime - fine for offline"
              " transcripts, not for live captions")
    return 0


if __name__ == "__main__":
    sys.exit(main())
