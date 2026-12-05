"""Srota: a Hinglish-specialised fine-tune of Qwen3-ASR-0.6B.

Included because its output format is exactly what this pipeline's translation
router was designed around: Hindi words in Devanagari, English words in Latin
("मेरा favourite festival Diwali है"), instead of flattening code-mixed speech
into all-Devanagari transliteration the way general models do. Its card reports
15.85% WER on conversational Hinglish against 24.73% for the Qwen3-ASR base
model - an 8.9 point drop on exactly the kind of speech this project targets.

Two limits make it an **evaluation and batch** backend rather than the live one:
the card recommends segments of 30 seconds or less, and it publishes no latency
figures or streaming support. Utterances here are VAD-bounded and almost always
well under 30 s, so it does work live - but Nemotron is the better live choice,
and Srota's real value is as the Hinglish-specialist number in your comparison.

Variants: ``Srota`` (union, the default), ``Srota-Conv`` (conversational),
``Srota-Tutorial`` (technical speech). Apache-2.0.
"""
from __future__ import annotations

import logging
import time
from typing import Optional

import numpy as np

from app.config import ASRConfig, SAMPLE_RATE
from app.pipeline.asr.base import (
    ASRResult,
    coerce_text,
    is_hallucination,
    resolve_device,
    silence,
)
from app.pipeline.normalize import detect_script, normalize_whitespace

logger = logging.getLogger(__name__)

# The card's documented ceiling for a single call.
MAX_SEGMENT_S = 30.0


class SrotaASR:
    def __init__(self, config: Optional[ASRConfig] = None) -> None:
        import torch
        from qwen_asr import Qwen3ASRModel

        self.cfg = config or ASRConfig()
        self._torch = torch

        device, _ = resolve_device(self.cfg.device)
        self.device = device
        # The card specifies bf16; fall back to fp32 where bf16 is unsupported.
        self.compute_type = "bfloat16" if device == "cuda" else "float32"

        t0 = time.perf_counter()
        self._model = Qwen3ASRModel.from_pretrained(
            self.cfg.srota_model,
            dtype=torch.bfloat16 if device == "cuda" else torch.float32,
        )
        try:
            self._model = self._model.to(device)
        except Exception:
            logger.debug("srota model does not expose .to(); assuming it self-places")
        logger.info(
            "srota %s loaded on %s/%s in %.1fs",
            self.cfg.srota_model, device, self.compute_type, time.perf_counter() - t0,
        )

    @property
    def description(self) -> str:
        return f"srota:{self.cfg.srota_model.split('/')[-1]}"

    def warmup(self) -> None:
        try:
            self.transcribe(silence(1.0), partial=True)
            logger.info("srota warmup done")
        except Exception as exc:
            logger.warning(
                "srota warmup FAILED: %s\n"
                "  Run `python -m app.selftest --asr srota -v` for the traceback.",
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

        t0 = time.perf_counter()
        wave = np.asarray(audio, dtype=np.float32)

        # Hard-clip rather than silently feeding past the documented limit. The
        # VAD's max_utterance_ms should keep us well under this; if it does not,
        # that is a misconfiguration worth seeing in the log.
        max_samples = int(MAX_SEGMENT_S * SAMPLE_RATE)
        if len(wave) > max_samples:
            logger.warning(
                "srota: %.1fs utterance exceeds the %.0fs limit, truncating; "
                "lower VAD_MAX_UTTERANCE_MS",
                len(wave) / SAMPLE_RATE, MAX_SEGMENT_S,
            )
            wave = wave[:max_samples]

        with self._torch.no_grad():
            # The model is Hinglish-native, so we do not pin a language: forcing
            # one is what makes general models flatten the code-mixing that this
            # checkpoint exists to preserve.
            out = self._model.transcribe(audio=wave, language=None)

        text = normalize_whitespace(coerce_text(out))

        dropped = 0
        if not partial and is_hallucination(text):
            dropped, text = 1, ""

        return ASRResult(
            text=text,
            # Report the script actually produced rather than a declared
            # language: for a Hinglish model that is the more honest signal,
            # and it is what the translation router keys off anyway.
            language={"deva": "hi", "latn": "en"}.get(detect_script(text)),
            duration_s=len(audio) / SAMPLE_RATE,
            elapsed_ms=(time.perf_counter() - t0) * 1000.0,
            dropped_segments=dropped,
            backend=self.description,
            segments=[{"text": text, "start": 0.0, "end": len(wave) / SAMPLE_RATE}] if text else [],
        )
