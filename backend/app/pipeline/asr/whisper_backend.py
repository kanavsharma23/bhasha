"""faster-whisper backend. The safe fallback: widely installable, no exotic deps.

Whisper is a general multilingual model, so code-mixed Hindi-English is
something it does incidentally rather than by design - published evaluations
put the relative WER penalty on code-switched speech at roughly 30-50% versus
monolingual input. It remains the default fallback because it installs
anywhere, and because having it alongside a purpose-built model is what lets
you measure that gap on your own audio instead of taking it on faith.

Two behaviours here are specifically about Hinglish:

``language`` selection: forcing ``hi`` is what makes code-mixed speech come out
as mixed-script text (Devanagari for the Hindi, Latin for the English), which is
exactly what the normalizer and the MT stage want. Auto-detect produces
per-chunk language flapping and, worse, romanized Hindi whenever it guesses
``en``.

``retry_romanized``: when auto-detect does guess ``en`` and the text comes back
looking like romanized Hindi, the utterance is recognized a second time with
``hi`` forced. One extra pass on a minority of utterances is cheap compared to
translating garbage.
"""
from __future__ import annotations

import logging
import time
from typing import Optional

import numpy as np

from app.config import ASRConfig, SAMPLE_RATE
from app.pipeline.asr.base import (
    ASRResult,
    is_hallucination,
    parse_hotwords,
    resolve_device,
    silence,
)
from app.pipeline.normalize import looks_romanized_hindi, normalize_whitespace

logger = logging.getLogger(__name__)


class WhisperASR:
    def __init__(self, config: Optional[ASRConfig] = None) -> None:
        from faster_whisper import WhisperModel

        self.cfg = config or ASRConfig()
        device, auto_compute = resolve_device(self.cfg.device)
        compute_type = self.cfg.compute_type
        if compute_type in {"auto", ""}:
            compute_type = auto_compute or ("float16" if device == "cuda" else "int8")
        # ctranslate2 has no MPS backend; Apple Silicon runs this on CPU.
        if device == "mps":
            device, compute_type = "cpu", "int8"

        self.device = device
        self.compute_type = compute_type

        t0 = time.perf_counter()
        self._model = WhisperModel(
            self.cfg.model,
            device=device,
            compute_type=compute_type,
            num_workers=self.cfg.num_workers,
        )
        logger.info(
            "faster-whisper %s loaded on %s/%s in %.1fs",
            self.cfg.model, device, compute_type, time.perf_counter() - t0,
        )

    @property
    def description(self) -> str:
        return f"faster-whisper:{self.cfg.model}"

    def warmup(self) -> None:
        try:
            self.transcribe(silence(1.0), language="hi", partial=True)
            logger.info("whisper warmup done")
        except Exception as exc:
            logger.warning(
                "whisper warmup FAILED: %s\n"
                "  The model loaded but could not transcribe. Run\n"
                "  `python -m app.selftest --asr whisper -v` for the traceback.",
                exc,
            )

    def transcribe(
        self,
        audio: np.ndarray,
        language: Optional[str] = None,
        partial: bool = False,
        hotwords: Optional[str] = None,
        context: Optional[str] = None,
    ) -> ASRResult:
        if audio is None or len(audio) == 0:
            return ASRResult(text="", backend=self.description)

        result = self._run(audio, language, partial, hotwords, context)

        # Auto-detect landed on English but the text reads as romanized Hindi:
        # recognize again with Hindi forced so we get proper Devanagari.
        if (
            not partial
            and language is None
            and result.language == "en"
            and looks_romanized_hindi(result.text)
        ):
            logger.debug("romanized-hindi leak detected, re-running as hi: %r", result.text[:80])
            retried = self._run(audio, "hi", partial, hotwords, context)
            if not retried.is_empty:
                retried.retried_as_hindi = True
                retried.elapsed_ms += result.elapsed_ms
                return retried

        return result

    def _run(
        self,
        audio: np.ndarray,
        language: Optional[str],
        partial: bool,
        hotwords: Optional[str],
        context: Optional[str],
    ) -> ASRResult:
        t0 = time.perf_counter()
        beam = self.cfg.beam_size_partial if partial else self.cfg.beam_size_final

        kwargs: dict = {
            "language": language,
            "beam_size": beam,
            # Our own VAD already gated this audio; running Whisper's too would
            # trim speech twice and cost time for nothing.
            "vad_filter": False,
            "condition_on_previous_text": self.cfg.condition_on_previous_text,
            "without_timestamps": partial,
            # Greedy-only on partials keeps them fast; finals get the full
            # temperature ladder so a bad decode can recover.
            "temperature": 0.0 if partial else [0.0, 0.2, 0.4, 0.6, 0.8, 1.0],
        }

        # Context biasing. `hotwords` is a native faster-whisper argument; the
        # previous transcript rides in as initial_prompt, bounded so the model
        # cannot start parroting it back as output.
        words = parse_hotwords(hotwords)
        if words:
            kwargs["hotwords"] = " ".join(words)
        prompt_parts = []
        if words:
            prompt_parts.append(", ".join(words))
        if context and self.cfg.context_prompt_chars > 0:
            prompt_parts.append(context[-self.cfg.context_prompt_chars:])
        if prompt_parts:
            kwargs["initial_prompt"] = " ".join(prompt_parts)

        try:
            segments_iter, info = self._model.transcribe(audio, **kwargs)
        except TypeError:
            # Older faster-whisper without `hotwords`. Drop it and retry rather
            # than failing the utterance.
            kwargs.pop("hotwords", None)
            segments_iter, info = self._model.transcribe(audio, **kwargs)

        kept: list[dict] = []
        dropped = 0
        logprob_sum = 0.0
        no_speech_max = 0.0

        for seg in segments_iter:
            text = (seg.text or "").strip()
            if not text:
                continue
            no_speech = float(getattr(seg, "no_speech_prob", 0.0) or 0.0)
            avg_lp = float(getattr(seg, "avg_logprob", 0.0) or 0.0)
            no_speech_max = max(no_speech_max, no_speech)

            if not partial:
                # Confidence gates, finals only: a partial is allowed to be
                # shaky because it is marked provisional on screen anyway.
                if no_speech > self.cfg.max_no_speech_prob:
                    dropped += 1
                    continue
                if avg_lp < self.cfg.min_avg_logprob:
                    dropped += 1
                    continue
                if is_hallucination(text):
                    dropped += 1
                    continue

            logprob_sum += avg_lp
            kept.append({
                "text": text,
                "start": float(getattr(seg, "start", 0.0) or 0.0),
                "end": float(getattr(seg, "end", 0.0) or 0.0),
                "avg_logprob": avg_lp,
                "no_speech_prob": no_speech,
            })

        text = normalize_whitespace(" ".join(s["text"] for s in kept))
        return ASRResult(
            text=text,
            language=getattr(info, "language", None),
            language_probability=float(getattr(info, "language_probability", 0.0) or 0.0),
            avg_logprob=(logprob_sum / len(kept)) if kept else 0.0,
            no_speech_prob=no_speech_max,
            duration_s=len(audio) / SAMPLE_RATE,
            elapsed_ms=(time.perf_counter() - t0) * 1000.0,
            dropped_segments=dropped,
            backend=self.description,
            segments=kept,
        )
