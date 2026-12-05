"""Per-connection orchestration of the caption path.

One ``CaptionSession`` exists per WebSocket. It owns all mutable state for that
meeting and runs the fast path:

    bytes -> FrameSplitter -> VAD/segmenter -> ASR -> ContextBuffer -> MT -> emit

Five design points matter more than the rest.

**Ordering.** Finals go through a single-consumer queue and translations through
another. Firing them as free-floating tasks would let utterance 7 finish before
utterance 6 on a busy GPU, and captions would appear out of order. One worker
per stage costs nothing and makes ordering structural rather than hopeful.

**Blocking work never touches the event loop.** VAD, ASR and MT are all
synchronous torch/ctranslate2 calls. Every one is dispatched to a threadpool, so
a slow decode delays the next caption but never the WebSocket itself - which is
what keeps audio frames from backing up and the connection from dying.

**Partials are droppable, and translated.** At most one provisional pass is ever
in flight; if the recognizer is still busy when the next partial is due, that
partial is skipped rather than queued, because by the time a queued partial ran
it would already be stale. Partials are also translated, which is what makes
them useful at all to someone who cannot read the source language - an
untranslated provisional caption just means waiting for the final anyway.

**Queues are bounded.** Unbounded queues turn a GPU that cannot keep up into
unbounded memory growth and captions minutes behind the conversation. Past the
cap the *oldest* pending work is dropped: in live captioning a stale caption is
worth less than a missing one.

**Recognition gets context.** Each utterance is recognized with the previous
final transcript as a bounded prompt plus the meeting's domain vocabulary. That
buys cross-sentence coherence and proper nouns without Whisper's
``condition_on_previous_text``, which is prone to runaway repetition loops.
"""
from __future__ import annotations

import asyncio
import json
import logging
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Awaitable, Callable, Optional

import numpy as np

from app.config import SAMPLE_RATE, Settings
from app.pipeline.asr import ASRResult, language_for_source_mode
from app.pipeline.buffer import ContextBuffer, TranslationUnit
from app.pipeline.vad import FrameSplitter, UtteranceSegmenter, Utterance
from app.schemas import (
    DrainedEvent,
    ErrorEvent,
    FinalEvent,
    MetricsEvent,
    PartialEvent,
    StatusEvent,
    TranslationEvent,
)

logger = logging.getLogger(__name__)

Emit = Callable[[dict], Awaitable[None]]


@dataclass
class SessionStats:
    utterances: int = 0
    partials: int = 0
    translations: int = 0
    audio_seconds: float = 0.0
    asr_ms_total: float = 0.0
    mt_ms_total: float = 0.0
    dropped_partials: int = 0
    dropped_utterances: int = 0
    dropped_translations: int = 0
    asr_timeouts: int = 0
    mt_timeouts: int = 0
    # Peak amplitude of received audio, 0.0-1.0. Without this, a stream of pure
    # silence is indistinguishable from working audio: both advance
    # audio_seconds at exactly 1.0x realtime and show zero drops. That
    # ambiguity is what made a silent-capture bug look like a healthy pipeline.
    peak_level: float = 0.0
    recent_peak: float = 0.0
    recent_peak_at: float = field(default_factory=time.monotonic)
    started_at: float = field(default_factory=time.monotonic)

    @property
    def dropped_total(self) -> int:
        return self.dropped_utterances + self.dropped_translations

    def as_dict(self) -> dict:
        wall = max(1e-6, time.monotonic() - self.started_at)
        return {
            "utterances": self.utterances,
            "partials": self.partials,
            "translations": self.translations,
            "audio_seconds": round(self.audio_seconds, 2),
            "wall_seconds": round(wall, 2),
            "realtime_factor": round(self.audio_seconds / wall, 2),
            "avg_asr_ms": round(self.asr_ms_total / self.utterances, 1) if self.utterances else 0.0,
            "avg_mt_ms": round(self.mt_ms_total / self.translations, 1) if self.translations else 0.0,
            "dropped_partials": self.dropped_partials,
            "dropped_utterances": self.dropped_utterances,
            "dropped_translations": self.dropped_translations,
            "asr_timeouts": self.asr_timeouts,
            "mt_timeouts": self.mt_timeouts,
            "peak_level": round(self.peak_level, 4),
            "recent_peak": round(self.recent_peak, 4),
            "hearing_audio": self.recent_peak >= 0.002,
        }


class CaptionSession:
    def __init__(
        self,
        *,
        asr,
        translator,
        vad,
        settings: Settings,
        emit: Emit,
        executor,
        source: str = "auto",
        target: str = "en",
        meeting_id: Optional[str] = None,
        hotwords: Optional[str] = None,
    ) -> None:
        self.asr = asr
        self.translator = translator
        self.settings = settings
        self.emit = emit
        self.executor = executor

        self.source = source
        self.target = target
        self.meeting_id = meeting_id or f"meet-{int(time.time())}"
        # Per-meeting vocabulary overrides the server-wide default.
        self.hotwords = hotwords if hotwords is not None else settings.asr.hotwords

        self.splitter = FrameSplitter()
        self.segmenter = UtteranceSegmenter(vad, settings.vad)
        self.buffer = ContextBuffer(settings.buffer)
        self.stats = SessionStats()

        self._final_q: asyncio.Queue[Optional[Utterance]] = asyncio.Queue(
            maxsize=max(1, settings.server.max_pending_utterances)
        )
        self._mt_q: asyncio.Queue[Optional[TranslationUnit]] = asyncio.Queue(
            maxsize=max(1, settings.server.max_pending_translations)
        )
        self._partial_inflight = False
        self._last_partial_text = ""
        # Rolling recognition context: the previous final transcript.
        self._context = ""
        self._tasks: list[asyncio.Task] = []
        self._closing = False
        self._transcript_path: Optional[Path] = None

        if settings.server.save_transcripts:
            directory = Path(settings.server.transcript_dir)
            directory.mkdir(parents=True, exist_ok=True)
            self._transcript_path = directory / f"{self.meeting_id}.jsonl"

    # -- lifecycle --------------------------------------------------------
    async def start(self) -> None:
        loop = asyncio.get_running_loop()
        self._tasks = [
            loop.create_task(self._final_worker(), name="final-worker"),
            loop.create_task(self._mt_worker(), name="mt-worker"),
            loop.create_task(self._ticker(), name="buffer-ticker"),
        ]
        logger.info(
            "session %s started (source=%s target=%s asr=%s mt=%s)",
            self.meeting_id, self.source, self.target,
            getattr(self.asr, "description", "?"), self.translator.description,
        )

    async def close(self) -> None:
        if self._closing:
            return
        self._closing = True

        # Drain whatever is still in flight so the tail of the meeting is not
        # lost. Short budget: the client is usually already gone by now.
        try:
            await self.drain(timeout_ms=3_000)
        except Exception:
            logger.exception("error draining session on close")

        for queue in (self._final_q, self._mt_q):
            try:
                queue.put_nowait(None)
            except asyncio.QueueFull:
                pass
        for task in self._tasks:
            task.cancel()
        await asyncio.gather(*self._tasks, return_exceptions=True)
        self._tasks = []
        logger.info("session %s closed: %s", self.meeting_id, self.stats.as_dict())

    def reconfigure(
        self,
        *,
        source: Optional[str] = None,
        target: Optional[str] = None,
        hotwords: Optional[str] = None,
    ) -> None:
        """Apply a mid-session config change from the popup."""
        if source and source != self.source:
            logger.info("session %s source %s -> %s", self.meeting_id, self.source, source)
            self.source = source
        if target and target != self.target:
            logger.info("session %s target %s -> %s", self.meeting_id, self.target, target)
            self.target = target
        if hotwords is not None and hotwords != self.hotwords:
            self.hotwords = hotwords
            logger.info("session %s vocabulary updated (%d chars)", self.meeting_id, len(hotwords))

    # -- audio ingest -----------------------------------------------------
    async def push_audio(self, chunk: bytes) -> None:
        """Entry point for one binary WebSocket frame of int16 PCM."""
        if self._closing or not chunk:
            return

        frames = self.splitter.push(chunk)
        if not frames:
            return

        self.stats.audio_seconds += len(frames) * len(frames[0]) / SAMPLE_RATE
        self._track_level(frames)

        loop = asyncio.get_running_loop()
        closed, want_partial = await loop.run_in_executor(
            self.executor, self._segment_frames, frames
        )

        for utt in closed:
            self._put_bounded(self._final_q, utt, "utterance")

        if want_partial and self.settings.asr.enable_partials:
            if self._partial_inflight:
                self.stats.dropped_partials += 1
            else:
                snapshot = self.segmenter.snapshot()
                if snapshot is not None and len(snapshot) > 0:
                    self._partial_inflight = True
                    loop.create_task(
                        self._partial_job(self.segmenter.current_utterance_index + 1, snapshot)
                    )

    def _track_level(self, frames: list[np.ndarray]) -> None:
        """Record how loud the incoming audio actually is.

        Cheap (one max per batch) and it answers the question no other metric
        can: whether the bytes arriving contain sound or silence.
        """
        peak = float(max(np.max(np.abs(f)) for f in frames)) if frames else 0.0
        self.stats.peak_level = max(self.stats.peak_level, peak)
        now = time.monotonic()
        if now - self.stats.recent_peak_at > 3.0:
            self.stats.recent_peak = peak
            self.stats.recent_peak_at = now
        else:
            self.stats.recent_peak = max(self.stats.recent_peak, peak)

    def _segment_frames(self, frames: list[np.ndarray]) -> tuple[list[Utterance], bool]:
        """Blocking: run VAD over a batch of frames. Called in the executor."""
        closed: list[Utterance] = []
        for frame in frames:
            closed.extend(self.segmenter.push(frame))
        want_partial = self.segmenter.should_emit_partial(self.settings.asr.partial_interval_ms)
        return closed, want_partial

    def _put_bounded(self, queue: asyncio.Queue, item, label: str) -> None:
        """Enqueue, dropping the OLDEST item if the queue is at capacity.

        Dropping the oldest is the right policy for live captions: the newest
        audio is what the viewer is waiting on, and a backlog that is already
        seconds stale has no value. The drop is counted and surfaced in metrics
        so it is visible rather than mysterious.
        """
        try:
            queue.put_nowait(item)
            return
        except asyncio.QueueFull:
            pass

        try:
            stale = queue.get_nowait()
            queue.task_done()
            if label == "utterance":
                self.stats.dropped_utterances += 1
            else:
                self.stats.dropped_translations += 1
            logger.warning(
                "%s queue full (%d); dropped the oldest pending item. "
                "The recognizer is not keeping up - try a smaller model or LATENCY_PROFILE=fast.",
                label, queue.maxsize,
            )
            del stale
        except asyncio.QueueEmpty:
            pass

        try:
            queue.put_nowait(item)
        except asyncio.QueueFull:
            logger.error("%s queue still full after eviction; dropping the new item", label)

    async def flush(self) -> None:
        """Force-close the current utterance and the context buffer."""
        utt = self.segmenter.flush()
        if utt is not None:
            self._put_bounded(self._final_q, utt, "utterance")
            # Let the final worker pick it up before flushing the text buffer,
            # otherwise the utterance would land after its own translation.
            await asyncio.sleep(0)
        unit = self.buffer.flush("flush")
        if unit is not None:
            self._put_bounded(self._mt_q, unit, "translation")

    async def drain(self, timeout_ms: int = 15_000) -> bool:
        """Flush, then block until every queued stage has emitted its output.

        Returns True if it completed, False if it gave up waiting. Used at
        meeting end so the last utterance is on screen before teardown, and by
        the test suite as a deterministic "everything is out" barrier.

        Finals are joined before translations because the final worker is what
        feeds the translation queue.
        """
        await self.flush()
        budget = timeout_ms / 1000.0
        try:
            started = time.monotonic()
            await asyncio.wait_for(self._final_q.join(), timeout=budget)
            remaining = max(0.1, budget - (time.monotonic() - started))
            # The finals may have pushed a partial unit into the buffer without
            # tripping a flush rule; push it through before joining MT.
            unit = self.buffer.flush("drain")
            if unit is not None:
                self._put_bounded(self._mt_q, unit, "translation")
            await asyncio.wait_for(self._mt_q.join(), timeout=remaining)
            return True
        except asyncio.TimeoutError:
            logger.warning("drain timed out after %d ms", timeout_ms)
            return False

    # -- inference dispatch ----------------------------------------------
    async def _run_blocking(self, fn, timeout_s: float, what: str):
        """Run blocking inference in the threadpool under a timeout.

        Caveat worth knowing: a thread already inside a model call cannot be
        cancelled, so the timeout unblocks the *queue*, not the worker thread,
        which runs to completion in the background. That is why the defaults are
        generous - the timeout is a guard against a wedged call stalling every
        subsequent caption, not a general-purpose cancellation mechanism.
        """
        loop = asyncio.get_running_loop()
        future = loop.run_in_executor(self.executor, fn)
        try:
            return await asyncio.wait_for(future, timeout=timeout_s)
        except asyncio.TimeoutError:
            logger.error("%s exceeded %.1fs and was abandoned", what, timeout_s)
            raise

    # -- workers ----------------------------------------------------------
    async def _final_worker(self) -> None:
        while True:
            utt = await self._final_q.get()
            if utt is None:
                self._final_q.task_done()
                return
            try:
                started = time.perf_counter()
                language = language_for_source_mode(self.source)
                context = self._context
                hotwords = self.hotwords

                result: ASRResult = await self._run_blocking(
                    lambda: self.asr.transcribe(
                        utt.audio,
                        language=language,
                        partial=False,
                        hotwords=hotwords,
                        context=context,
                    ),
                    self.settings.asr.timeout_s,
                    f"ASR for utterance {utt.index}",
                )
                if result.is_empty:
                    continue

                self.stats.utterances += 1
                self.stats.asr_ms_total += result.elapsed_ms
                # Feed this forward as recognition context for the next utterance.
                self._context = result.text

                await self.emit(
                    FinalEvent(
                        utt=utt.index,
                        text=result.text,
                        lang=result.language,
                        t0=round(utt.t0, 2),
                        t1=round(utt.t1, 2),
                    ).model_dump()
                )
                self._write_transcript({
                    "kind": "final",
                    "utt": utt.index,
                    "text": result.text,
                    "lang": result.language,
                    "t0": round(utt.t0, 3),
                    "t1": round(utt.t1, 3),
                    "asr_ms": round(result.elapsed_ms, 1),
                    "asr_backend": result.backend,
                    "rtf": round(result.realtime_factor, 2),
                    "retried_as_hindi": result.retried_as_hindi,
                })

                await self.emit(
                    MetricsEvent(
                        utt=utt.index,
                        audio_ms=round(utt.duration_s * 1000, 1),
                        asr_ms=round(result.elapsed_ms, 1),
                        end_to_end_ms=round((time.perf_counter() - started) * 1000, 1),
                        queue_depth=self._final_q.qsize(),
                        realtime_factor=round(result.realtime_factor, 2),
                        dropped=self.stats.dropped_total,
                    ).model_dump()
                )

                unit = self.buffer.add(
                    utt.index, result.text, lang=result.language, t0=utt.t0, t1=utt.t1
                )
                if unit is not None:
                    self._put_bounded(self._mt_q, unit, "translation")

            except asyncio.CancelledError:
                raise
            except asyncio.TimeoutError:
                self.stats.asr_timeouts += 1
                await self._safe_emit(ErrorEvent(
                    msg="recognition timed out; the model may be too large for this machine"
                ).model_dump())
            except Exception as exc:
                logger.exception("final ASR failed for utterance %s", utt.index)
                await self._safe_emit(ErrorEvent(msg=f"recognition failed: {exc}").model_dump())
            finally:
                # Runs on the cancel path too, so queue.join() can never wedge.
                self._final_q.task_done()

    async def _partial_job(self, utt_index: int, audio: np.ndarray) -> None:
        try:
            language = language_for_source_mode(self.source)
            hotwords = self.hotwords
            result: ASRResult = await self._run_blocking(
                lambda: self.asr.transcribe(
                    audio, language=language, partial=True, hotwords=hotwords, context=None
                ),
                self.settings.asr.timeout_s,
                "partial ASR",
            )
            if result.is_empty:
                return

            # Identical to the last provisional caption: nothing to show and
            # nothing worth translating again.
            if result.text == self._last_partial_text:
                return
            self._last_partial_text = result.text

            translation: Optional[str] = None
            if self.settings.mt.translate_partials and not self.translator.is_passthrough:
                try:
                    mt = await self._run_blocking(
                        lambda: self.translator.translate_unit(
                            result.text,
                            self.target,
                            self.source,
                            num_beams=self.settings.mt.partial_num_beams,
                        ),
                        self.settings.mt.timeout_s,
                        "partial translation",
                    )
                    translation = mt.text
                except (asyncio.TimeoutError, Exception):
                    # A provisional caption is not worth an error to the user;
                    # fall back to showing the untranslated text.
                    logger.debug("partial translation failed (non-fatal)", exc_info=True)

            self.stats.partials += 1
            await self._safe_emit(
                PartialEvent(
                    utt=utt_index,
                    text=result.text,
                    lang=result.language,
                    translation=translation,
                ).model_dump()
            )
        except asyncio.CancelledError:
            raise
        except Exception:
            logger.debug("partial pass failed (non-fatal)", exc_info=True)
        finally:
            self._partial_inflight = False

    async def _mt_worker(self) -> None:
        while True:
            unit = await self._mt_q.get()
            if unit is None:
                self._mt_q.task_done()
                return
            try:
                result = await self._run_blocking(
                    lambda: self.translator.translate_unit(unit.text, self.target, self.source),
                    self.settings.mt.timeout_s,
                    f"translation for utterances {unit.utts}",
                )
                self.stats.translations += 1
                self.stats.mt_ms_total += result.elapsed_ms
                # A settled translation supersedes any partial still on screen.
                self._last_partial_text = ""

                await self.emit(
                    TranslationEvent(
                        utts=unit.utts,
                        source_text=unit.text,
                        text=result.text,
                        target=self.target,
                        route=result.route,
                    ).model_dump()
                )
                self._write_transcript({
                    "kind": "translation",
                    "utts": unit.utts,
                    "source_text": unit.text,
                    "text": result.text,
                    "target": self.target,
                    "route": result.route,
                    "mt_ms": round(result.elapsed_ms, 1),
                    "cached": result.cached,
                    "flush_reason": unit.reason,
                })
            except asyncio.CancelledError:
                raise
            except asyncio.TimeoutError:
                self.stats.mt_timeouts += 1
                await self._safe_emit(ErrorEvent(msg="translation timed out").model_dump())
            except Exception as exc:
                logger.exception("translation failed for utts %s", unit.utts)
                await self._safe_emit(ErrorEvent(msg=f"translation failed: {exc}").model_dump())
            finally:
                self._mt_q.task_done()

    async def _ticker(self) -> None:
        """Polls the context buffer's age backstop."""
        interval = max(0.05, self.settings.buffer.max_wait_ms / 4000.0)
        try:
            while True:
                await asyncio.sleep(interval)
                if self.buffer.due_for_flush():
                    unit = self.buffer.flush("age_backstop")
                    if unit is not None:
                        self._put_bounded(self._mt_q, unit, "translation")
        except asyncio.CancelledError:
            return

    # -- helpers ----------------------------------------------------------
    async def _safe_emit(self, payload: dict) -> None:
        try:
            await self.emit(payload)
        except Exception:
            logger.debug("emit failed (client likely gone)", exc_info=True)

    def _write_transcript(self, record: dict) -> None:
        if self._transcript_path is None:
            return
        try:
            record = {"ts": round(time.time(), 3), **record}
            with self._transcript_path.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(record, ensure_ascii=False) + "\n")
        except Exception:
            logger.debug("could not append to transcript", exc_info=True)

    def metrics(self) -> dict:
        """Everything worth knowing about this session's health."""
        data = self.stats.as_dict()
        data.update({
            "meeting_id": self.meeting_id,
            "source": self.source,
            "target": self.target,
            "asr_backend": getattr(self.asr, "description", "?"),
            "mt_backend": self.translator.description,
            "queue_depth_asr": self._final_q.qsize(),
            "queue_depth_mt": self._mt_q.qsize(),
            "mt_cache": self.translator.cache.stats() if hasattr(self.translator, "cache") else {},
        })
        return data

    async def send_stats(self) -> None:
        await self._safe_emit(
            StatusEvent(msg="stats", detail=json.dumps(self.metrics())).model_dump()
        )
