"""ASR backend selection.

``ASR_BACKEND=auto`` (the default) walks a preference chain and takes the first
backend that loads: Nemotron, then Whisper. That ordering is deliberate -
Nemotron is smaller, faster and built for code-switching, but it needs
``transformers>=5.13``, so on an older install the chain quietly lands on
Whisper instead of refusing to start.

"Quietly" in the sense that captions still work, not that you are left
guessing: every fallback logs at WARNING with the reason, and ``/health``
reports which backend actually loaded. Name a backend explicitly and it is
loaded or it fails - no silent substitution of something you did not ask for.
"""
from __future__ import annotations

import logging
from typing import Optional

from app.config import ASRConfig
from app.pipeline.asr.base import (
    ASRBackend,
    ASRResult,
    HALLUCINATION_BLOCKLIST,
    coerce_text,
    is_hallucination,
    language_for_source_mode,
    parse_hotwords,
    resolve_device,
    silence,
)

logger = logging.getLogger(__name__)

__all__ = [
    "ASRBackend",
    "ASRResult",
    "HALLUCINATION_BLOCKLIST",
    "AVAILABLE_BACKENDS",
    "build_asr",
    "coerce_text",
    "is_hallucination",
    "language_for_source_mode",
    "parse_hotwords",
    "resolve_device",
    "silence",
]

AVAILABLE_BACKENDS = ("auto", "nemotron", "whisper", "srota", "stub")

# Order matters: fastest and most Hinglish-capable first, most installable last.
_AUTO_CHAIN = ("nemotron", "whisper")


def _load(name: str, config: ASRConfig):
    if name == "nemotron":
        from app.pipeline.asr.nemotron_backend import NemotronASR
        return NemotronASR(config)
    if name == "whisper":
        from app.pipeline.asr.whisper_backend import WhisperASR
        return WhisperASR(config)
    if name == "srota":
        from app.pipeline.asr.srota_backend import SrotaASR
        return SrotaASR(config)
    if name == "stub":
        from app.pipeline.asr.stub_backend import StubASR
        return StubASR()
    raise ValueError(f"unknown ASR backend {name!r}; expected one of {AVAILABLE_BACKENDS}")


def build_asr(config: Optional[ASRConfig] = None):
    """Construct the configured recognizer.

    Raises only when every candidate fails, because a server with no recognizer
    has nothing to offer - that is reported as a clear 503 rather than a
    half-working pipeline.
    """
    cfg = config or ASRConfig()
    requested = (cfg.backend or "auto").lower()

    if requested != "auto":
        backend = _load(requested, cfg)
        logger.info("ASR backend: %s (explicitly requested)", backend.description)
        return backend

    errors: list[str] = []
    for name in _AUTO_CHAIN:
        try:
            backend = _load(name, cfg)
            if errors:
                logger.warning(
                    "ASR auto-select fell back to %s. Skipped: %s",
                    backend.description, "; ".join(errors),
                )
            logger.info("ASR backend: %s (auto-selected)", backend.description)
            return backend
        except Exception as exc:
            reason = f"{name}: {type(exc).__name__}: {exc}"
            errors.append(reason)
            logger.warning("ASR backend %s unavailable -> %s", name, exc)

    raise RuntimeError(
        "no ASR backend could be loaded. Tried: " + "; ".join(errors)
        + ". Install torch and faster-whisper, or set ASR_BACKEND=stub to test the wiring."
    )
