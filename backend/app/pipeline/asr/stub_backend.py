"""Scripted backend. No models, no downloads, no GPU.

Exists for three real jobs, not just tests:
  * the test suite, which must run in under a second
  * ``python -m app.selftest --asr stub``, to prove the capture and WebSocket
    path works before committing to a 3 GB model download
  * reproducing a reported bug without needing the reporter's audio
"""
from __future__ import annotations

import time
from typing import Optional

import numpy as np

from app.config import SAMPLE_RATE
from app.pipeline.asr.base import ASRResult


class StubASR:
    description = "stub"
    device = "cpu"
    compute_type = "none"

    def __init__(self, finals=None, partials=None, delay_ms: float = 0.0) -> None:
        self.finals = list(finals or ["कल का deadline slip हो गया है"])
        self.partials = list(partials or ["कल का dead"])
        self.delay_ms = delay_ms
        self.final_calls = 0
        self.partial_calls = 0
        self.languages_seen: list[Optional[str]] = []
        self.hotwords_seen: list[Optional[str]] = []
        self.contexts_seen: list[Optional[str]] = []

    def warmup(self) -> None:
        return None

    def transcribe(
        self,
        audio: np.ndarray,
        language: Optional[str] = None,
        partial: bool = False,
        hotwords: Optional[str] = None,
        context: Optional[str] = None,
    ) -> ASRResult:
        # Mirror the real backends' empty-audio contract. A stub that behaves
        # differently from what it stands in for is worse than no stub: the
        # suite goes green on a path production does not take.
        if audio is None or len(audio) == 0:
            return ASRResult(text="", backend=self.description)

        t0 = time.perf_counter()
        if self.delay_ms:
            time.sleep(self.delay_ms / 1000.0)

        self.languages_seen.append(language)
        self.hotwords_seen.append(hotwords)
        self.contexts_seen.append(context)

        if partial:
            text = self.partials[self.partial_calls % len(self.partials)]
            self.partial_calls += 1
        else:
            text = self.finals[self.final_calls % len(self.finals)]
            self.final_calls += 1

        return ASRResult(
            text=text,
            language=language or "hi",
            duration_s=len(audio) / SAMPLE_RATE if audio is not None else 0.0,
            elapsed_ms=(time.perf_counter() - t0) * 1000.0,
            backend=self.description,
        )
