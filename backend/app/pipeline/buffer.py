"""Context buffer: groups ASR finals into translatable units.

Translating each ASR chunk independently is the single most common way to make
a live-translation demo look broken. Whisper cuts on breath pauses, so a chunk
is routinely half a clause. Translated alone, "kal ka deadline" and "slip ho
gaya hai" come out as two unrelated fragments, and any pronoun whose referent
sat in the previous chunk resolves wrongly.

Grouping fixes that, and it costs latency, so the buffer is governed by three
rules racing each other. Whichever fires first flushes:

1. **Sentence end** - the text ends in ``. ? !`` or a Devanagari danda. Free
   win: a complete sentence is the ideal translation unit.
2. **Word budget** - ``max_words`` accumulated. Stops a rambling speaker who
   never lands a sentence from delaying captions indefinitely.
3. **Age** - ``max_wait_ms`` since the first segment entered. The backstop that
   bounds worst-case latency no matter what the speech looks like.

Rule 3 needs a clock tick, so ``due_for_flush`` is polled by the session loop
rather than only evaluated when new text arrives.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Optional

from app.config import BufferConfig
from app.pipeline.normalize import ends_sentence, normalize_whitespace, word_count


@dataclass
class BufferedSegment:
    utt: int
    text: str
    lang: Optional[str]
    t0: float
    t1: float
    added_at: float = field(default_factory=time.monotonic)


@dataclass
class TranslationUnit:
    """What comes out of the buffer: text to translate, plus provenance."""
    utts: list[int]
    text: str
    lang: Optional[str]
    t0: float
    t1: float
    reason: str

    @property
    def is_empty(self) -> bool:
        return not self.text.strip()


class ContextBuffer:
    def __init__(self, config: Optional[BufferConfig] = None, clock=time.monotonic) -> None:
        self.cfg = config or BufferConfig()
        self._clock = clock
        self._segments: list[BufferedSegment] = []

    # -- introspection ----------------------------------------------------
    @property
    def pending_count(self) -> int:
        return len(self._segments)

    @property
    def pending_text(self) -> str:
        return normalize_whitespace(" ".join(s.text for s in self._segments))

    @property
    def is_empty(self) -> bool:
        return not self._segments

    def age_ms(self) -> float:
        if not self._segments:
            return 0.0
        return (self._clock() - self._segments[0].added_at) * 1000.0

    # -- operations -------------------------------------------------------
    def add(
        self,
        utt: int,
        text: str,
        lang: Optional[str] = None,
        t0: float = 0.0,
        t1: float = 0.0,
    ) -> Optional[TranslationUnit]:
        """Add one ASR final. Returns a unit if this addition triggers a flush."""
        text = normalize_whitespace(text)
        if not text:
            return None

        self._segments.append(
            BufferedSegment(utt=utt, text=text, lang=lang, t0=t0, t1=t1, added_at=self._clock())
        )

        if self.cfg.flush_on_sentence_end and ends_sentence(text):
            return self.flush("sentence_end")
        if word_count(self.pending_text) >= self.cfg.max_words:
            return self.flush("word_budget")
        return None

    def due_for_flush(self) -> bool:
        """True when the age backstop has expired. Polled by the session loop."""
        return bool(self._segments) and self.age_ms() >= self.cfg.max_wait_ms

    def flush(self, reason: str = "manual") -> Optional[TranslationUnit]:
        if not self._segments:
            return None
        segs = self._segments
        self._segments = []
        unit = TranslationUnit(
            utts=[s.utt for s in segs],
            text=normalize_whitespace(" ".join(s.text for s in segs)),
            lang=next((s.lang for s in segs if s.lang), None),
            t0=segs[0].t0,
            t1=segs[-1].t1,
            reason=reason,
        )
        return None if unit.is_empty else unit

    def reset(self) -> None:
        self._segments = []
