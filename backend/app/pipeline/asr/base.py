"""Shared types and helpers for every ASR backend.

The pipeline talks to recognizers through one narrow interface so swapping the
model is a config change, not a refactor. That matters here for a specific
reason: Whisper is a general multilingual model doing code-mixed Hindi-English
as a side effect, and purpose-built Hinglish models now exist. Being able to
run all of them behind one interface is also what makes an honest comparison
possible (see ``eval/run_eval.py``).

Every backend takes 16 kHz float32 mono audio and returns an ``ASRResult``.
Canonical language codes are ``"hi"``, ``"en"`` or ``None`` (auto-detect);
each backend maps those to whatever its own model expects.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Optional, Protocol, runtime_checkable

import numpy as np

logger = logging.getLogger(__name__)

# Phrases models emit on silence or music rather than admitting they heard
# nothing. Cheap to filter here; expensive to explain in a demo.
HALLUCINATION_BLOCKLIST = {
    "thank you.", "thanks for watching!", "thank you for watching.",
    "thanks for watching.", "please subscribe.", "subscribe to my channel.",
    "thank you very much.", "bye.", "okay.", "you", ".", "...",
    "अपने चैनल को सब्सक्राइब करें", "धन्यवाद", "शुक्रिया",
}


@dataclass
class ASRResult:
    text: str
    language: Optional[str] = None
    language_probability: float = 0.0
    avg_logprob: float = 0.0
    no_speech_prob: float = 0.0
    duration_s: float = 0.0
    elapsed_ms: float = 0.0
    retried_as_hindi: bool = False
    dropped_segments: int = 0
    backend: str = ""
    segments: list[dict] = field(default_factory=list)

    @property
    def is_empty(self) -> bool:
        return not self.text.strip()

    @property
    def realtime_factor(self) -> float:
        """Audio seconds processed per wall second. Above 1.0 keeps up live."""
        if self.elapsed_ms <= 0:
            return 0.0
        return self.duration_s / (self.elapsed_ms / 1000.0)


@runtime_checkable
class ASRBackend(Protocol):
    description: str
    device: str
    compute_type: str

    def transcribe(
        self,
        audio: np.ndarray,
        language: Optional[str] = None,
        partial: bool = False,
        hotwords: Optional[str] = None,
        context: Optional[str] = None,
    ) -> ASRResult:
        """Recognize one chunk of 16 kHz float32 mono audio.

        ``partial`` asks for a fast provisional pass over in-progress speech;
        backends may cut beam width or skip post-processing for it.
        ``hotwords`` is comma-separated domain vocabulary and ``context`` is the
        previous transcript - both are biasing hints a backend may ignore.
        """
        ...

    def warmup(self) -> None:
        """Run one throwaway pass so the first real utterance is not slow."""
        ...


def resolve_device(requested: str) -> tuple[str, str]:
    """Pick ``(device, compute_type)``. ``auto`` prefers CUDA with float16."""
    if requested not in {"auto", ""}:
        return requested, ""
    try:
        import torch
        if torch.cuda.is_available():
            return "cuda", "float16"
        if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
            return "mps", "float16"
    except Exception:
        pass
    return "cpu", "int8"


def language_for_source_mode(mode: str) -> Optional[str]:
    """Map the user's source selection to a canonical language code.

    ``hinglish`` deliberately maps to ``hi``. For Whisper that is what produces
    mixed-script output with the Hindi in Devanagari, which is what the
    translation router wants; for prompt-conditioned models it biases toward
    Hindi while still letting English words through. There is no "hinglish"
    language code in any of these models, and auto-detect is actively worse for
    code-mixed speech because it commits to one language per chunk.
    """
    return {"hi": "hi", "en": "en", "hinglish": "hi", "auto": None}.get(mode)


def parse_hotwords(hotwords: Optional[str]) -> list[str]:
    if not hotwords:
        return []
    return [w.strip() for w in hotwords.replace("\n", ",").split(",") if w.strip()]


def coerce_text(value) -> str:
    """Flatten whatever a tokenizer/processor returned into a single string.

    Decode APIs are inconsistent about this and the difference is invisible
    until runtime: ``decode()`` on a 1-D sequence gives ``str``, but on a
    batched ``[1, T]`` tensor the same call can return ``["..."]``. Passing that
    list on to code expecting a string fails with
    ``TypeError: normalize() argument 2 must be str, not list`` - deep in the
    pipeline, far from the cause.

    Rather than guess which shape a given model version yields, every backend
    routes its decode output through here. Tolerant by design: a plain string,
    a list of strings, a dict with a text key, or an object exposing ``.text``
    all collapse to the same result, and a library bumping its return type does
    not take recognition down.
    """
    if value is None:
        return ""
    if isinstance(value, str):
        return value
    if isinstance(value, (list, tuple)):
        return " ".join(coerce_text(item) for item in value).strip()
    if isinstance(value, dict):
        for key in ("text", "transcription", "transcript"):
            if key in value:
                return coerce_text(value[key])
        return ""
    for attr in ("text", "transcription", "transcript"):
        if hasattr(value, attr):
            return coerce_text(getattr(value, attr))
    return str(value)


def is_hallucination(text: str) -> bool:
    return text.strip().lower() in HALLUCINATION_BLOCKLIST


def silence(seconds: float = 1.0, sample_rate: int = 16_000) -> np.ndarray:
    """Audio for a warmup pass. Silence is enough to trigger lazy init."""
    return np.zeros(int(seconds * sample_rate), dtype=np.float32)
