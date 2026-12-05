"""Wire contracts between the extension and the backend.

Declared once here and imported everywhere, so the producer and consumer cannot
silently drift apart. Every server->client frame is JSON with a ``type`` field;
every client->server audio frame is raw binary.
"""
from __future__ import annotations

from typing import Literal, Optional
from pydantic import BaseModel, Field, field_validator

SourceMode = Literal["auto", "hi", "en", "hinglish"]
TargetLang = Literal["hi", "en"]


# --------------------------------------------------------------------------
# client -> server (JSON control frames; audio arrives as binary)
# --------------------------------------------------------------------------

class ConfigFrame(BaseModel):
    type: Literal["config"] = "config"
    source: SourceMode = "auto"
    target: TargetLang = "en"
    meeting_id: Optional[str] = None
    # Show the original alongside the translation in the overlay.
    show_original: bool = True
    # Domain vocabulary for this meeting: attendee names, project jargon,
    # product names. Recognition errors concentrate on proper nouns, so this is
    # the highest-value per-meeting input the user can give.
    hotwords: Optional[str] = None

    @field_validator("meeting_id")
    @classmethod
    def _clean_meeting_id(cls, v: Optional[str]) -> Optional[str]:
        if v is None:
            return None
        safe = "".join(ch for ch in v if ch.isalnum() or ch in "-_")
        return safe[:64] or None


class FlushFrame(BaseModel):
    """Force the current utterance and context buffer to finalize now."""
    type: Literal["flush"] = "flush"


class DrainFrame(BaseModel):
    """Flush, then wait until every queued stage has emitted its output."""
    type: Literal["drain"] = "drain"
    timeout_ms: int = 15_000


class PingFrame(BaseModel):
    type: Literal["ping"] = "ping"
    t: Optional[float] = None


# --------------------------------------------------------------------------
# server -> client
# --------------------------------------------------------------------------

class ReadyEvent(BaseModel):
    type: Literal["ready"] = "ready"
    asr_model: str
    asr_device: str
    translator: str
    sample_rate: int
    source: SourceMode
    target: TargetLang


class PartialEvent(BaseModel):
    """Provisional transcript for an in-progress utterance. May change.

    ``translation`` is the whole point of partials for a reader who does not
    speak the source language: without it the fast provisional caption arrives
    in a language they cannot read, so they wait the full settle time before
    understanding anything. Null when partial translation is disabled.
    """
    type: Literal["partial"] = "partial"
    utt: int
    text: str
    lang: Optional[str] = None
    translation: Optional[str] = None


class FinalEvent(BaseModel):
    """Settled transcript for one utterance. Will not change."""
    type: Literal["final"] = "final"
    utt: int
    text: str
    lang: Optional[str] = None
    t0: float = 0.0
    t1: float = 0.0


class TranslationEvent(BaseModel):
    """Translation of one context-buffer unit, keyed to the utterances it covers."""
    type: Literal["translation"] = "translation"
    utts: list[int] = Field(default_factory=list)
    source_text: str
    text: str
    target: TargetLang
    route: str = ""


class StatusEvent(BaseModel):
    type: Literal["status"] = "status"
    msg: str
    detail: Optional[str] = None


class ErrorEvent(BaseModel):
    type: Literal["error"] = "error"
    msg: str
    fatal: bool = False


class MetricsEvent(BaseModel):
    """Per-stage timings so you can see where the latency actually goes."""
    type: Literal["metrics"] = "metrics"
    utt: int
    audio_ms: float = 0.0
    asr_ms: float = 0.0
    mt_ms: float = 0.0
    end_to_end_ms: float = 0.0
    queue_depth: int = 0
    # Audio seconds processed per wall second. Below 1.0 means the recognizer
    # cannot keep up and captions will fall progressively behind.
    realtime_factor: float = 0.0
    dropped: int = 0


class PongEvent(BaseModel):
    type: Literal["pong"] = "pong"
    t: Optional[float] = None


class DrainedEvent(BaseModel):
    """Sent once every queued utterance and translation has been emitted.

    The client uses this to know the tail of the meeting is fully on screen
    before it tears the session down.
    """
    type: Literal["drained"] = "drained"
    timed_out: bool = False
