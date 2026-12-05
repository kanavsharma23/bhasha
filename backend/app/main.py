"""FastAPI entrypoint: model singletons, WebSocket transport, REST status.

Models are loaded once at startup and shared by every session. Loading them per
request would re-read several hundred MB of weights per utterance, which is the
classic way to turn a 300 ms pipeline into a 30 s one.

The server binds to loopback by default. Nothing here should ever be exposed on
a public interface: there is no authentication, because the only client is a
browser extension on the same machine.
"""
from __future__ import annotations

import asyncio
import contextlib
import json
import logging
import time
from concurrent.futures import ThreadPoolExecutor
from typing import Optional

from contextlib import asynccontextmanager

from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from pydantic import ValidationError

from app.config import SAMPLE_RATE, settings
from app.pipeline.session import CaptionSession
from app.schemas import (
    ConfigFrame,
    DrainedEvent,
    ErrorEvent,
    PongEvent,
    ReadyEvent,
    StatusEvent,
)

logging.basicConfig(
    level=getattr(logging, settings.server.log_level.upper(), logging.INFO),
    format="%(asctime)s  %(levelname)-7s %(name)s: %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("bhasha")

@asynccontextmanager
async def lifespan(_: FastAPI):
    # Load off the event loop so uvicorn can bind its port immediately and
    # /health can answer 503 while the weights are still being read.
    await asyncio.get_running_loop().run_in_executor(None, models.load)
    yield
    models.shutdown()


app = FastAPI(title="BhashaCaptions backend", version="1.0.0", lifespan=lifespan)

origins = [o.strip() for o in settings.server.allow_origins.split(",") if o.strip()]
app.add_middleware(
    CORSMiddleware,
    allow_origins=origins or ["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)


class Models:
    """Startup singletons. ``load()`` is deliberately tolerant: a missing MT
    model degrades to passthrough captions rather than refusing to boot."""

    def __init__(self) -> None:
        self.asr = None
        self.translator = None
        self.vad = None
        self.executor: Optional[ThreadPoolExecutor] = None
        self.error: Optional[str] = None
        self.ready = False
        # Live sessions, for /metrics. Keyed by id() so a crashed session
        # cannot keep a reference alive.
        self.sessions: dict[int, object] = {}

    def load(self) -> None:
        from app.pipeline.asr import build_asr
        from app.pipeline.translate import Translator
        from app.pipeline.vad import SileroVAD, StubVAD

        self.executor = ThreadPoolExecutor(
            max_workers=settings.server.inference_workers,
            thread_name_prefix="infer",
        )

        changed = settings.apply_profile(settings.profile)
        if changed:
            logger.info("LATENCY_PROFILE=%s applied: %s", settings.profile, ", ".join(changed))

        try:
            self.vad = SileroVAD()
        except Exception as exc:
            logger.error("Silero VAD failed to load (%s); falling back to an energy gate. "
                         "Install torch to fix this.", exc)
            self.vad = StubVAD()

        try:
            self.asr = build_asr(settings.asr)
        except Exception as exc:
            self.error = f"ASR unavailable: {exc}"
            logger.critical("ASR failed to load: %s", exc)
            return

        self.translator = Translator(config=settings.mt)
        self.ready = True
        logger.info(
            "ready: asr=%s on %s/%s | mt=%s | vad=%s | profile=%s",
            self.asr.description, self.asr.device, self.asr.compute_type,
            self.translator.description, type(self.vad).__name__, settings.profile,
        )

        if settings.server.warmup:
            # Push one throwaway pass through both models so the first real
            # utterance does not pay lazy-init cost. Without this the opening
            # caption of a demo can take ten seconds while every later one
            # takes a few hundred milliseconds.
            t0 = time.perf_counter()
            try:
                if hasattr(self.asr, "warmup"):
                    self.asr.warmup()
                if hasattr(self.translator, "warmup"):
                    self.translator.warmup("en")
                    self.translator.warmup("hi")
                logger.info("warmup complete in %.1fs", time.perf_counter() - t0)
            except Exception:
                logger.debug("warmup failed (non-fatal)", exc_info=True)

    def shutdown(self) -> None:
        if self.executor is not None:
            self.executor.shutdown(wait=False, cancel_futures=True)


models = Models()


@app.get("/health")
async def health() -> JSONResponse:
    return JSONResponse({
        "ok": models.ready,
        "error": models.error,
        "sample_rate": SAMPLE_RATE,
        "asr": getattr(models.asr, "description", None),
        "asr_device": getattr(models.asr, "device", None),
        "asr_compute": getattr(models.asr, "compute_type", None),
        "translator": getattr(models.translator, "description", None),
        # A named translator is not a working one. Models load lazily, so a
        # gated repo or a failed download only surfaces at the first forward
        # pass - and until then /health reports a translator by name while
        # every caption comes back untranslated. See Translator.warmed.
        "translator_ok": getattr(models.translator, "warmed", None),
        "translator_error": getattr(models.translator, "warmup_error", None),
        "vad": type(models.vad).__name__ if models.vad else None,
        "profile": settings.profile,
        "translate_partials": settings.mt.translate_partials,
        "active_sessions": len(models.sessions),
    }, status_code=200 if models.ready else 503)


@app.get("/metrics")
async def metrics() -> JSONResponse:
    """Live per-session counters: latency, queue depth, drops, cache hit rate.

    This is what tells you whether the machine is keeping up. A realtime_factor
    below 1.0, a non-zero drop count or a growing queue depth all mean the same
    thing: pick a smaller model or LATENCY_PROFILE=fast.
    """
    sessions = []
    for session in list(models.sessions.values()):
        try:
            sessions.append(session.metrics())
        except Exception:
            logger.debug("could not read session metrics", exc_info=True)
    return JSONResponse({
        "ok": models.ready,
        "profile": settings.profile,
        "asr": getattr(models.asr, "description", None),
        "translator": getattr(models.translator, "description", None),
        "sessions": sessions,
    })


@app.get("/config")
async def get_config() -> JSONResponse:
    return JSONResponse(settings.as_dict())


@app.websocket("/ws/captions")
async def captions_ws(ws: WebSocket) -> None:
    """One connection per meeting tab.

    Protocol: a JSON ``config`` frame first, then raw int16 PCM binary frames.
    Further JSON frames may arrive at any time to change target language
    (``config``), force a flush (``flush``), or measure round trip (``ping``).
    """
    await ws.accept()

    if not models.ready:
        await ws.send_json(ErrorEvent(
            msg=models.error or "backend still loading models; retry in a moment",
            fatal=True,
        ).model_dump())
        await ws.close(code=1013)
        return

    session: Optional[CaptionSession] = None
    send_lock = asyncio.Lock()

    async def emit(payload: dict) -> None:
        # Serialized: two workers can finish at the same instant and concurrent
        # sends on one WebSocket are not safe.
        async with send_lock:
            await ws.send_json(payload)

    try:
        while True:
            message = await ws.receive()

            if message["type"] == "websocket.disconnect":
                break

            # ---- binary: audio ----
            if (data := message.get("bytes")) is not None:
                if session is None:
                    # Tolerate audio before config by assuming defaults, so a
                    # race in the extension does not drop the first second.
                    session = await _make_session(emit, ConfigFrame())
                    await _send_ready(ws, send_lock, session)
                await session.push_audio(data)
                continue

            # ---- text: control ----
            raw = message.get("text")
            if raw is None:
                continue
            try:
                frame = json.loads(raw)
            except json.JSONDecodeError:
                await emit(ErrorEvent(msg="control frame was not valid JSON").model_dump())
                continue

            kind = frame.get("type")

            if kind == "config":
                try:
                    cfg = ConfigFrame.model_validate(frame)
                except ValidationError as exc:
                    await emit(ErrorEvent(msg=f"invalid config: {exc.errors()[0]['msg']}").model_dump())
                    continue
                if session is None:
                    session = await _make_session(emit, cfg)
                    await _send_ready(ws, send_lock, session)
                else:
                    session.reconfigure(
                        source=cfg.source, target=cfg.target, hotwords=cfg.hotwords
                    )
                    await emit(StatusEvent(
                        msg="reconfigured",
                        detail=f"source={cfg.source} target={cfg.target}",
                    ).model_dump())

            elif kind == "flush":
                if session is not None:
                    await session.flush()

            elif kind == "drain":
                if session is None:
                    await emit(DrainedEvent().model_dump())
                else:
                    timeout_ms = int(frame.get("timeout_ms") or 15_000)
                    completed = await session.drain(timeout_ms=timeout_ms)
                    await emit(DrainedEvent(timed_out=not completed).model_dump())

            elif kind == "stats":
                if session is not None:
                    await session.send_stats()

            elif kind == "ping":
                await emit(PongEvent(t=frame.get("t")).model_dump())

            else:
                await emit(ErrorEvent(msg=f"unknown control frame {kind!r}").model_dump())

    except WebSocketDisconnect:
        logger.info("client disconnected")
    except Exception:
        logger.exception("websocket handler crashed")
        with contextlib.suppress(Exception):
            await ws.close(code=1011)
    finally:
        if session is not None:
            models.sessions.pop(id(session), None)
            await session.close()


async def _make_session(emit, cfg: ConfigFrame) -> CaptionSession:
    session = CaptionSession(
        asr=models.asr,
        translator=models.translator,
        vad=models.vad,
        settings=settings,
        emit=emit,
        executor=models.executor,
        source=cfg.source,
        target=cfg.target,
        meeting_id=cfg.meeting_id,
        hotwords=cfg.hotwords,
    )
    await session.start()
    models.sessions[id(session)] = session
    return session


async def _send_ready(ws: WebSocket, lock: asyncio.Lock, session: CaptionSession) -> None:
    async with lock:
        await ws.send_json(ReadyEvent(
            asr_model=models.asr.description,
            asr_device=f"{models.asr.device}/{models.asr.compute_type}",
            translator=models.translator.description,
            sample_rate=SAMPLE_RATE,
            source=session.source,
            target=session.target,
        ).model_dump())


def main() -> None:
    import uvicorn
    uvicorn.run(
        "app.main:app",
        host=settings.server.host,
        port=settings.server.port,
        log_level=settings.server.log_level.lower(),
        reload=False,
    )


if __name__ == "__main__":
    main()
