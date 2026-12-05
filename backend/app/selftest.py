"""Run audio through the whole backend pipeline from the command line.

This is the first thing to run after installing, and the first thing to run
when something is broken, because it removes Chrome from the picture entirely.
If this works and the overlay does not, the problem is the extension; if this
fails, the problem is the backend - and that single bisection saves most of the
time people lose debugging a two-process system.

    # prove the wiring works with no models at all
    python -m app.selftest --asr stub --mt none

    # real pipeline on a real recording
    python -m app.selftest --audio my_clip.wav

    # compare recognizers on the same file
    python -m app.selftest --audio my_clip.wav --asr whisper
    python -m app.selftest --audio my_clip.wav --asr nemotron

It reports per-stage timings and the realtime factor, which is the number that
actually tells you whether this machine can caption live: below 1.0 means the
recognizer is slower than the speech it is transcribing.
"""
from __future__ import annotations

import argparse
import asyncio
import json
import logging
import sys
import time
import wave
from pathlib import Path
from typing import Optional

import numpy as np

from app.config import SAMPLE_RATE, Settings

logger = logging.getLogger("selftest")


def load_wav(path: Path) -> np.ndarray:
    """Read a WAV file as 16 kHz float32 mono, resampling and mixing if needed."""
    with wave.open(str(path), "rb") as wf:
        channels = wf.getnchannels()
        width = wf.getsampwidth()
        rate = wf.getframerate()
        frames = wf.readframes(wf.getnframes())

    if width == 2:
        data = np.frombuffer(frames, dtype="<i2").astype(np.float32) / 32768.0
    elif width == 4:
        data = np.frombuffer(frames, dtype="<i4").astype(np.float32) / 2147483648.0
    elif width == 1:
        data = (np.frombuffer(frames, dtype=np.uint8).astype(np.float32) - 128.0) / 128.0
    else:
        raise ValueError(f"unsupported sample width {width} bytes; convert to 16-bit PCM WAV")

    if channels > 1:
        data = data.reshape(-1, channels).mean(axis=1)

    if rate != SAMPLE_RATE:
        target_len = int(round(len(data) * SAMPLE_RATE / rate))
        data = np.interp(
            np.linspace(0, len(data) - 1, target_len, dtype=np.float64),
            np.arange(len(data)),
            data,
        ).astype(np.float32)
        logger.info("resampled %d Hz -> %d Hz", rate, SAMPLE_RATE)

    return np.ascontiguousarray(data, dtype=np.float32)


def synth_speech(seconds: float = 3.0) -> np.ndarray:
    """A speech-like test signal for when no audio file is supplied.

    Not real speech, so a real recognizer will return little or nothing - that
    is expected. The point is to prove VAD, queueing, translation routing and
    event emission all work end to end without needing a recording.
    """
    t = np.arange(int(SAMPLE_RATE * seconds), dtype=np.float32) / SAMPLE_RATE
    # Amplitude-modulated harmonic stack: triggers VAD like voiced speech does.
    envelope = 0.5 * (1 + np.sin(2 * np.pi * 3.0 * t))
    wave_ = sum(np.sin(2 * np.pi * f * t) / (i + 1) for i, f in enumerate((140, 280, 420, 560)))
    signal = (wave_ * envelope * 0.25).astype(np.float32)
    # Leading and trailing silence so the segmenter sees a clean boundary.
    pad = np.zeros(int(SAMPLE_RATE * 0.5), dtype=np.float32)
    return np.concatenate([pad, signal, pad])


async def run(args: argparse.Namespace) -> int:
    from app.pipeline.asr import build_asr
    from app.pipeline.session import CaptionSession
    from app.pipeline.translate import Translator
    from app.pipeline.vad import SileroVAD, StubVAD
    from concurrent.futures import ThreadPoolExecutor

    settings = Settings()
    if args.profile:
        settings.apply_profile(args.profile)
    if args.asr:
        settings.asr.backend = args.asr
    if args.mt:
        settings.mt.backend = args.mt
    if args.hotwords:
        settings.asr.hotwords = args.hotwords
    settings.server.save_transcripts = False

    print("=" * 72)
    print(f"  profile      : {settings.profile}")
    print(f"  asr backend  : {settings.asr.backend}")
    print(f"  mt backend   : {settings.mt.backend}")
    print(f"  source/target: {args.source} -> {args.target}")
    print("=" * 72)

    # ---- load ----
    t0 = time.perf_counter()
    try:
        vad = SileroVAD()
        vad_name = "SileroVAD"
    except Exception as exc:
        print(f"  !  Silero VAD unavailable ({exc}); using an energy gate instead.")
        vad = StubVAD()
        vad_name = "StubVAD (install torch for the real one)"

    try:
        asr = build_asr(settings.asr)
    except Exception as exc:
        print(f"\n  FAIL: no ASR backend could load.\n    {exc}")
        return 2

    translator = Translator(config=settings.mt)
    load_s = time.perf_counter() - t0

    print(f"  vad          : {vad_name}")
    print(f"  asr loaded   : {asr.description} on {asr.device}/{asr.compute_type}")
    print(f"  mt loaded    : {translator.description}")
    print(f"  load time    : {load_s:.1f}s")

    if settings.server.warmup:
        t0 = time.perf_counter()
        if hasattr(asr, "warmup"):
            asr.warmup()
        translator.warmup(args.target)
        print(f"  warmup       : {time.perf_counter() - t0:.1f}s")

    # ---- audio ----
    if args.audio:
        path = Path(args.audio)
        if not path.exists():
            print(f"\n  FAIL: no such file: {path}")
            return 2
        audio = load_wav(path)
        print(f"  audio        : {path.name}, {len(audio) / SAMPLE_RATE:.1f}s")
    else:
        audio = synth_speech(args.seconds)
        print(f"  audio        : synthetic tone, {len(audio) / SAMPLE_RATE:.1f}s")
        print("                 (a real recognizer will find little here - that is expected;")
        print("                  pass --audio yourfile.wav to test recognition quality)")

    # ---- run ----
    events: list[dict] = []

    async def emit(payload: dict) -> None:
        events.append(payload)
        kind = payload.get("type")
        if kind == "partial":
            shown = payload.get("translation") or payload.get("text")
            print(f"    ~ {shown}")
        elif kind == "final":
            print(f"    > {payload['text']}")
        elif kind == "translation":
            print(f"    = {payload['text']}")
        elif kind == "error":
            print(f"    ! {payload['msg']}")

    executor = ThreadPoolExecutor(max_workers=settings.server.inference_workers)
    session = CaptionSession(
        asr=asr, translator=translator, vad=vad, settings=settings,
        emit=emit, executor=executor,
        source=args.source, target=args.target, meeting_id="selftest",
    )
    await session.start()

    print("\n  pipeline output")
    print("  " + "-" * 70)
    started = time.perf_counter()

    # Feed in realtime-sized chunks so VAD and partials behave as they would
    # with a live call rather than seeing the whole file at once.
    chunk = int(SAMPLE_RATE * 0.064)
    pcm = (np.clip(audio, -1, 1) * 32767).astype("<i2")
    for offset in range(0, len(pcm), chunk):
        await session.push_audio(pcm[offset:offset + chunk].tobytes())
        if args.realtime:
            await asyncio.sleep(0.064)

    completed = await session.drain(timeout_ms=args.timeout * 1000)
    wall = time.perf_counter() - started
    metrics = session.metrics()
    await session.close()
    executor.shutdown(wait=False)

    # ---- report ----
    audio_s = len(audio) / SAMPLE_RATE
    print("  " + "-" * 70)
    print()
    print("  results")
    print(f"    utterances recognised : {metrics['utterances']}")
    print(f"    partials emitted      : {metrics['partials']}")
    print(f"    translations          : {metrics['translations']}")
    print(f"    avg asr               : {metrics['avg_asr_ms']} ms")
    print(f"    avg translation       : {metrics['avg_mt_ms']} ms")
    print(f"    mt cache              : {metrics['mt_cache'].get('hit_rate', 0)} hit rate")
    print(f"    audio / wall          : {audio_s:.1f}s / {wall:.1f}s")

    rtf = audio_s / wall if wall > 0 else 0.0
    verdict = "can keep up with live speech" if rtf >= 1.0 else "SLOWER THAN REALTIME"
    print(f"    realtime factor       : {rtf:.2f}x  ({verdict})")

    if metrics["dropped_utterances"] or metrics["dropped_translations"]:
        print(f"    dropped               : {metrics['dropped_utterances']} utterances, "
              f"{metrics['dropped_translations']} translations")
    if metrics["asr_timeouts"] or metrics["mt_timeouts"]:
        print(f"    timeouts              : asr={metrics['asr_timeouts']} mt={metrics['mt_timeouts']}")
    if not completed:
        print("    !  drain timed out - work was still queued when time ran out")

    if args.json:
        Path(args.json).write_text(
            json.dumps({"metrics": metrics, "events": events}, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        print(f"\n  wrote {args.json}")

    print()
    if metrics["utterances"] == 0:
        print("  No speech was recognised.")
        if not args.audio:
            print("  With synthetic audio that is normal. Try --audio with a real recording.")
        else:
            print("  Check: is the file actually speech? Is it very quiet?")
            print("  Try: --asr stub to confirm the pipeline itself runs.")
        return 1

    print("  PASS - the backend pipeline works end to end.")
    if rtf < 1.0:
        print("  But it is slower than realtime on this machine. Try a smaller")
        print("  ASR_MODEL, ASR_BACKEND=nemotron, or LATENCY_PROFILE=fast.")
    return 0


def main(argv: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m app.selftest",
        description="Run audio through the full caption pipeline without Chrome.",
    )
    parser.add_argument("--audio", help="16-bit PCM WAV file. Omitted: a synthetic tone.")
    parser.add_argument("--seconds", type=float, default=3.0, help="synthetic audio length")
    parser.add_argument("--asr", help="stub | whisper | nemotron | srota | auto")
    parser.add_argument("--mt", help="none | opus | indictrans2")
    parser.add_argument("--profile", help="fast | balanced | quality")
    parser.add_argument("--source", default="hinglish", choices=["auto", "hi", "en", "hinglish"])
    parser.add_argument("--target", default="en", choices=["hi", "en"])
    parser.add_argument("--hotwords", help="comma-separated domain vocabulary")
    parser.add_argument("--realtime", action="store_true",
                        help="feed audio at wall-clock speed, as a live call would")
    parser.add_argument("--timeout", type=int, default=120, help="drain timeout in seconds")
    parser.add_argument("--json", help="write metrics and events to this file")
    parser.add_argument("--verbose", "-v", action="store_true")
    args = parser.parse_args(argv)

    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.WARNING,
        format="%(levelname)-7s %(name)s: %(message)s",
    )
    try:
        return asyncio.run(run(args))
    except KeyboardInterrupt:
        return 130


if __name__ == "__main__":
    sys.exit(main())
