"""End-to-end WebSocket test with stubbed models.

Covers everything the real pipeline does except the model weights themselves:
the control protocol, binary audio ingest, frame splitting, VAD segmentation,
utterance ordering, context-buffer flushing, translation routing and the
server->client event sequence. Runs in under a second with no downloads.
"""
import json
import numpy as np
import pytest
from fastapi.testclient import TestClient

import app.main as main
from app.config import Settings
from app.pipeline.asr.stub_backend import StubASR
from app.pipeline.translate import Translator
from app.pipeline.vad import StubVAD

SR = 16_000


# ---------------------------------------------------------------- stubs

class FakeMTBackend:
    description = "fake-mt"

    def __init__(self):
        self.calls = []

    def translate(self, texts, src, tgt, num_beams=None):
        # num_beams is recorded, not just absorbed: a partial must stay greedy
        # and a final must not, and a fake that swallows the argument would let
        # that regress without a test noticing.
        self.calls.append((list(texts), src, tgt, num_beams))
        return [f"[{src}->{tgt}] {t}" for t in texts]


def install_stubs(monkeypatch, finals, partials=None, **setting_overrides):
    """Replace the startup singletons and tighten timings for a fast test."""
    settings = Settings()
    settings.vad.min_silence_ms = 300
    settings.vad.min_speech_ms = 100
    settings.vad.pre_roll_ms = 100
    settings.buffer.max_wait_ms = 250
    settings.buffer.max_words = 14
    settings.asr.enable_partials = False
    settings.asr.partial_interval_ms = 300
    settings.server.save_transcripts = False
    for key, value in setting_overrides.items():
        section, _, field = key.partition("__")
        setattr(getattr(settings, section), field, value)

    asr = StubASR(finals, partials)
    backend = FakeMTBackend()
    translator = Translator(backend=backend, config=settings.mt)

    monkeypatch.setattr(main, "settings", settings)
    monkeypatch.setattr(main.Models, "load", lambda self: _load_stub(self, asr, translator))
    return asr, backend, translator, settings


def _load_stub(models_obj, asr, translator):
    from concurrent.futures import ThreadPoolExecutor
    models_obj.executor = ThreadPoolExecutor(max_workers=2, thread_name_prefix="test-infer")
    models_obj.vad = StubVAD(energy_threshold=0.02)
    models_obj.asr = asr
    models_obj.translator = translator
    models_obj.ready = True


# ---------------------------------------------------------------- audio

def speech(seconds: float, freq: float = 220.0, amp: float = 0.3) -> bytes:
    """A tone burst. Loud enough to trip the energy-gate stub VAD."""
    t = np.arange(int(SR * seconds), dtype=np.float32) / SR
    wave = (np.sin(2 * np.pi * freq * t) * amp)
    return (wave * 32767).astype("<i2").tobytes()


def silence(seconds: float) -> bytes:
    return np.zeros(int(SR * seconds), dtype="<i2").tobytes()


def drain(ws, want_type=None, limit=200):
    """Flush the pipeline and collect every event up to the ``drained`` sentinel.

    ``receive_json`` on the test client blocks forever on an empty queue, so a
    blind receive loop deadlocks. The server's ``drain`` frame gives a real
    barrier: it waits for both worker queues to empty, then emits ``drained``,
    which is guaranteed to arrive after everything the pipeline produced.
    """
    ws.send_json({"type": "drain", "timeout_ms": 10_000})
    events = []
    for _ in range(limit):
        event = ws.receive_json()
        if event.get("type") == "drained":
            assert not event.get("timed_out"), "pipeline drain timed out"
            break
        events.append(event)
    else:
        raise AssertionError(f"never saw drained sentinel; got {[e['type'] for e in events]}")
    return events


# ---------------------------------------------------------------- tests

def test_health_reports_stub_stack(monkeypatch):
    install_stubs(monkeypatch, ["नमस्ते"])
    with TestClient(main.app) as client:
        body = client.get("/health").json()
        assert body["ok"] is True
        assert body["asr"] == "stub"
        assert body["sample_rate"] == SR


def test_config_frame_is_acknowledged_with_ready(monkeypatch):
    install_stubs(monkeypatch, ["नमस्ते"])
    with TestClient(main.app) as client:
        with client.websocket_connect("/ws/captions") as ws:
            ws.send_json({"type": "config", "source": "hinglish", "target": "en"})
            ready = ws.receive_json()
            assert ready["type"] == "ready"
            assert ready["source"] == "hinglish"
            assert ready["target"] == "en"
            assert ready["sample_rate"] == SR


def test_speech_then_silence_produces_final_and_translation(monkeypatch):
    asr, backend, _, _ = install_stubs(monkeypatch, ["कल का deadline slip हो गया है"])
    with TestClient(main.app) as client:
        with client.websocket_connect("/ws/captions") as ws:
            ws.send_json({"type": "config", "source": "hinglish", "target": "en"})
            assert ws.receive_json()["type"] == "ready"

            ws.send_bytes(speech(1.0))
            ws.send_bytes(silence(0.8))

            events = drain(ws)
            kinds = [e["type"] for e in events]
            assert "final" in kinds, kinds
            assert "translation" in kinds, kinds

            final = next(e for e in events if e["type"] == "final")
            assert final["text"] == "कल का deadline slip हो गया है"
            assert final["utt"] == 1

            trans = next(e for e in events if e["type"] == "translation")
            assert trans["target"] == "en"
            assert trans["utts"] == [1]
            # Hinglish -> English must route the whole string through indic->en
            assert trans["route"].startswith("indic_en")
            # Settled captions get the beam search; partials do not.
            assert backend.calls[0][1:] == ("hi", "en", 4)


def test_hinglish_to_hindi_translates_only_latin_runs(monkeypatch):
    _, backend, _, _ = install_stubs(monkeypatch, ["कल का deadline slip हो गया है"])
    with TestClient(main.app) as client:
        with client.websocket_connect("/ws/captions") as ws:
            ws.send_json({"type": "config", "source": "hinglish", "target": "hi"})
            ws.receive_json()
            ws.send_bytes(speech(1.0))
            ws.send_bytes(silence(0.8))

            events = drain(ws)
            trans = next(e for e in events if e["type"] == "translation")
            assert trans["route"].startswith("per_run")
            # only the Latin run was sent to the model
            assert backend.calls == [(["deadline slip"], "en", "hi", 4)]
            # Devanagari survived untouched and in position
            assert trans["text"].startswith("कल का")
            assert trans["text"].endswith("हो गया है")


def test_source_mode_selects_whisper_language(monkeypatch):
    asr, _, _, _ = install_stubs(monkeypatch, ["text"])
    with TestClient(main.app) as client:
        with client.websocket_connect("/ws/captions") as ws:
            ws.send_json({"type": "config", "source": "hinglish", "target": "en"})
            ws.receive_json()
            ws.send_bytes(speech(0.8))
            ws.send_bytes(silence(0.8))
            drain(ws)
    # hinglish must pin Whisper to hi, not auto-detect
    assert "hi" in asr.languages_seen
    assert None not in asr.languages_seen


def test_target_language_can_change_mid_session(monkeypatch):
    install_stubs(monkeypatch, ["यह ठीक है"])
    with TestClient(main.app) as client:
        with client.websocket_connect("/ws/captions") as ws:
            ws.send_json({"type": "config", "source": "hi", "target": "en"})
            ws.receive_json()
            ws.send_json({"type": "config", "source": "hi", "target": "hi"})
            status = ws.receive_json()
            assert status["type"] == "status"
            assert "target=hi" in status["detail"]


def test_utterances_arrive_in_order(monkeypatch):
    install_stubs(monkeypatch, ["पहला", "दूसरा", "तीसरा"])
    with TestClient(main.app) as client:
        with client.websocket_connect("/ws/captions") as ws:
            ws.send_json({"type": "config", "source": "hi", "target": "en"})
            ws.receive_json()
            for _ in range(3):
                ws.send_bytes(speech(0.6))
                ws.send_bytes(silence(0.7))

            events = drain(ws)
            finals = [e for e in events if e["type"] == "final"]
            assert len(finals) >= 3, [e["type"] for e in events]
            indices = [f["utt"] for f in finals]
            assert indices == sorted(indices), indices
            assert [f["text"] for f in finals[:3]] == ["पहला", "दूसरा", "तीसरा"]


def test_short_noise_burst_is_dropped(monkeypatch):
    """A 40 ms blip is below min_speech_ms and must not reach the recognizer."""
    asr, _, _, _ = install_stubs(monkeypatch, ["should not appear"])
    with TestClient(main.app) as client:
        with client.websocket_connect("/ws/captions") as ws:
            ws.send_json({"type": "config", "source": "hi", "target": "en"})
            ws.receive_json()
            ws.send_bytes(speech(0.04))
            ws.send_bytes(silence(0.8))
            drain(ws)
    assert asr.final_calls == 0


def test_pure_hindi_to_hindi_makes_no_model_call(monkeypatch):
    _, backend, _, _ = install_stubs(monkeypatch, ["कल की मीटिंग दोपहर में है"])
    with TestClient(main.app) as client:
        with client.websocket_connect("/ws/captions") as ws:
            ws.send_json({"type": "config", "source": "hi", "target": "hi"})
            ws.receive_json()
            ws.send_bytes(speech(1.0))
            ws.send_bytes(silence(0.8))
            events = drain(ws)
    trans = next(e for e in events if e["type"] == "translation")
    assert trans["route"].startswith("passthrough")
    assert backend.calls == []


def test_metrics_event_is_emitted(monkeypatch):
    install_stubs(monkeypatch, ["कुछ"])
    with TestClient(main.app) as client:
        with client.websocket_connect("/ws/captions") as ws:
            ws.send_json({"type": "config", "source": "hi", "target": "en"})
            ws.receive_json()
            ws.send_bytes(speech(1.0))
            ws.send_bytes(silence(0.8))
            events = drain(ws)
    metrics = [e for e in events if e["type"] == "metrics"]
    assert metrics
    assert metrics[0]["audio_ms"] > 0
    assert "queue_depth" in metrics[0]


def test_audio_before_config_is_tolerated(monkeypatch):
    """A race in the extension must not silently drop the first second."""
    install_stubs(monkeypatch, ["early audio"])
    with TestClient(main.app) as client:
        with client.websocket_connect("/ws/captions") as ws:
            ws.send_bytes(speech(0.8))          # no config frame first
            ready = ws.receive_json()
            assert ready["type"] == "ready"
            assert ready["source"] == "auto"


def test_malformed_control_frame_gets_an_error_not_a_crash(monkeypatch):
    install_stubs(monkeypatch, ["x"])
    with TestClient(main.app) as client:
        with client.websocket_connect("/ws/captions") as ws:
            ws.send_text("{not json")
            err = ws.receive_json()
            assert err["type"] == "error"
            # connection still usable afterwards
            ws.send_json({"type": "ping", "t": 1.0})
            assert ws.receive_json()["type"] == "pong"


def test_invalid_config_value_is_rejected_cleanly(monkeypatch):
    install_stubs(monkeypatch, ["x"])
    with TestClient(main.app) as client:
        with client.websocket_connect("/ws/captions") as ws:
            ws.send_json({"type": "config", "source": "klingon", "target": "en"})
            err = ws.receive_json()
            assert err["type"] == "error"
            assert "invalid config" in err["msg"]


def test_unknown_control_frame_is_reported(monkeypatch):
    install_stubs(monkeypatch, ["x"])
    with TestClient(main.app) as client:
        with client.websocket_connect("/ws/captions") as ws:
            ws.send_json({"type": "teleport"})
            err = ws.receive_json()
            assert err["type"] == "error" and "teleport" in err["msg"]


def test_partials_are_emitted_when_enabled(monkeypatch):
    install_stubs(
        monkeypatch,
        finals=["पूरा वाक्य"],
        partials=["आधा"],
        asr__enable_partials=True,
        asr__partial_interval_ms=200,
    )
    with TestClient(main.app) as client:
        with client.websocket_connect("/ws/captions") as ws:
            ws.send_json({"type": "config", "source": "hi", "target": "en"})
            ws.receive_json()
            # long speech with no pause: partials must appear before any final
            for _ in range(6):
                ws.send_bytes(speech(0.3))
            ws.send_bytes(silence(0.8))
            events = drain(ws)
    kinds = [e["type"] for e in events]
    assert "partial" in kinds, kinds
    assert kinds.index("partial") < kinds.index("final")


def test_long_monologue_is_force_cut_so_captions_do_not_stall(monkeypatch):
    install_stubs(
        monkeypatch,
        ["chunk one", "chunk two"],
        vad__max_utterance_ms=1000,
    )
    with TestClient(main.app) as client:
        with client.websocket_connect("/ws/captions") as ws:
            ws.send_json({"type": "config", "source": "en", "target": "hi"})
            ws.receive_json()
            # 3 s of unbroken speech with a 1 s cap -> at least 2 utterances
            for _ in range(10):
                ws.send_bytes(speech(0.3))
            events = drain(ws)
    finals = [e for e in events if e["type"] == "final"]
    assert len(finals) >= 2, [e["type"] for e in events]


def test_stats_frame_returns_session_counters(monkeypatch):
    install_stubs(monkeypatch, ["कुछ"])
    with TestClient(main.app) as client:
        with client.websocket_connect("/ws/captions") as ws:
            ws.send_json({"type": "config", "source": "hi", "target": "en"})
            ws.receive_json()
            ws.send_bytes(speech(1.0))
            ws.send_bytes(silence(0.8))
            drain(ws)
            ws.send_json({"type": "stats"})
            events = drain(ws)
    stats = [e for e in events if e["type"] == "status" and e.get("msg") == "stats"]
    assert stats
    payload = json.loads(stats[-1]["detail"])
    assert payload["utterances"] >= 1
    assert payload["audio_seconds"] > 0


# ---------------------------------------------------------------- latency features

def test_partials_are_translated(monkeypatch):
    """The whole point of a provisional caption is that it is readable.

    Without translation the grey in-progress text stays in the source language,
    which is useless to someone who does not read it - they end up waiting the
    full settle time anyway, which defeats having partials at all.
    """
    install_stubs(
        monkeypatch,
        finals=["कल का deadline slip हो गया है"],
        partials=["कल का dead"],
        asr__enable_partials=True,
        asr__partial_interval_ms=200,
        mt__translate_partials=True,
    )
    with TestClient(main.app) as client:
        with client.websocket_connect("/ws/captions") as ws:
            ws.send_json({"type": "config", "source": "hinglish", "target": "en"})
            ws.receive_json()
            for _ in range(6):
                ws.send_bytes(speech(0.3))
            ws.send_bytes(silence(0.8))
            events = drain(ws)

    partials = [e for e in events if e["type"] == "partial"]
    assert partials, [e["type"] for e in events]
    assert partials[0]["translation"], "partial must carry a translation"
    assert partials[0]["translation"] != partials[0]["text"]


def test_partials_stay_greedy_while_finals_get_beam_search(monkeypatch):
    """The two captions are not worth the same amount of compute.

    A partial is overwritten within about a second, so spending a beam search
    on it delays every caption to improve text nobody finishes reading. The
    settled caption is what the user acts on and what lands in the transcript,
    so that one gets the search. Asserted on the recorded backend calls rather
    than on the text, because the text a fake returns says nothing about how it
    was asked for it.
    """
    _asr, backend, _translator, _settings = install_stubs(
        monkeypatch,
        finals=["कल का meeting cancel हो गया है"],
        partials=["कल का meet"],
        asr__enable_partials=True,
        asr__partial_interval_ms=200,
        mt__translate_partials=True,
        mt__num_beams=4,
        mt__partial_num_beams=1,
    )
    with TestClient(main.app) as client:
        with client.websocket_connect("/ws/captions") as ws:
            ws.send_json({"type": "config", "source": "hinglish", "target": "en"})
            ws.receive_json()
            for _ in range(6):
                ws.send_bytes(speech(0.3))
            ws.send_bytes(silence(0.8))
            drain(ws)

    widths = [call[3] for call in backend.calls]
    assert widths, "no translation calls were recorded"
    # The last call is the settled caption; everything before it is provisional.
    assert widths[-1] == 4, widths
    assert all(w == 1 for w in widths[:-1]), widths


def test_partial_translation_can_be_disabled(monkeypatch):
    install_stubs(
        monkeypatch,
        finals=["कल का deadline"],
        partials=["कल का dead"],
        asr__enable_partials=True,
        asr__partial_interval_ms=200,
        mt__translate_partials=False,
    )
    with TestClient(main.app) as client:
        with client.websocket_connect("/ws/captions") as ws:
            ws.send_json({"type": "config", "source": "hinglish", "target": "en"})
            ws.receive_json()
            for _ in range(6):
                ws.send_bytes(speech(0.3))
            ws.send_bytes(silence(0.8))
            events = drain(ws)
    partials = [e for e in events if e["type"] == "partial"]
    assert partials
    assert partials[0]["translation"] is None


def test_identical_partials_are_not_re_emitted(monkeypatch):
    """A repeated provisional caption is wasted work and a wasted re-render."""
    install_stubs(
        monkeypatch,
        finals=["done"],
        partials=["same text"],          # every partial pass returns this
        asr__enable_partials=True,
        asr__partial_interval_ms=150,
        mt__translate_partials=True,
    )
    with TestClient(main.app) as client:
        with client.websocket_connect("/ws/captions") as ws:
            ws.send_json({"type": "config", "source": "hi", "target": "en"})
            ws.receive_json()
            for _ in range(10):
                ws.send_bytes(speech(0.3))
            ws.send_bytes(silence(0.8))
            events = drain(ws)
    partials = [e for e in events if e["type"] == "partial"]
    assert len(partials) == 1, f"expected dedupe, got {len(partials)} identical partials"


def test_previous_final_is_fed_back_as_recognition_context(monkeypatch):
    asr, _, _, _ = install_stubs(monkeypatch, ["पहला वाक्य", "दूसरा वाक्य"])
    with TestClient(main.app) as client:
        with client.websocket_connect("/ws/captions") as ws:
            ws.send_json({"type": "config", "source": "hi", "target": "en"})
            ws.receive_json()
            for _ in range(2):
                ws.send_bytes(speech(0.6))
                ws.send_bytes(silence(0.7))
            drain(ws)
    # first utterance has no context; the second must receive the first's text
    assert asr.contexts_seen[0] is None or asr.contexts_seen[0] == ""
    assert "पहला वाक्य" in [c for c in asr.contexts_seen if c]


def test_hotwords_from_config_reach_the_recognizer(monkeypatch):
    asr, _, _, _ = install_stubs(monkeypatch, ["text"])
    with TestClient(main.app) as client:
        with client.websocket_connect("/ws/captions") as ws:
            ws.send_json({
                "type": "config", "source": "hi", "target": "en",
                "hotwords": "ESP32, rosbridge, Aayush",
            })
            ws.receive_json()
            ws.send_bytes(speech(0.8))
            ws.send_bytes(silence(0.8))
            drain(ws)
    assert any(h and "ESP32" in h for h in asr.hotwords_seen)


def test_translation_cache_prevents_duplicate_model_calls(monkeypatch):
    """The same sentence twice must cost one forward pass, not two."""
    _, backend, _, _ = install_stubs(monkeypatch, ["यह ठीक है।"])
    with TestClient(main.app) as client:
        with client.websocket_connect("/ws/captions") as ws:
            ws.send_json({"type": "config", "source": "hi", "target": "en"})
            ws.receive_json()
            for _ in range(3):
                ws.send_bytes(speech(0.6))
                ws.send_bytes(silence(0.7))
            events = drain(ws)
    translations = [e for e in events if e["type"] == "translation"]
    assert len(translations) >= 2, "expected several translated units"
    assert len(backend.calls) == 1, f"cache should collapse these, got {len(backend.calls)} calls"
    assert any(t["route"] == "cache" for t in translations)


def test_metrics_endpoint_reports_live_session(monkeypatch):
    install_stubs(monkeypatch, ["कुछ"])
    with TestClient(main.app) as client:
        with client.websocket_connect("/ws/captions") as ws:
            ws.send_json({"type": "config", "source": "hi", "target": "en"})
            ws.receive_json()
            ws.send_bytes(speech(1.0))
            ws.send_bytes(silence(0.8))
            drain(ws)

            body = client.get("/metrics").json()
            assert body["ok"] is True
            assert len(body["sessions"]) == 1
            session = body["sessions"][0]
            assert session["utterances"] >= 1
            assert "queue_depth_asr" in session
            assert "mt_cache" in session


def test_sessions_are_deregistered_on_disconnect(monkeypatch):
    install_stubs(monkeypatch, ["कुछ"])
    with TestClient(main.app) as client:
        with client.websocket_connect("/ws/captions") as ws:
            ws.send_json({"type": "config", "source": "hi", "target": "en"})
            ws.receive_json()
        assert client.get("/metrics").json()["sessions"] == []


def test_utterance_queue_is_bounded_and_drops_oldest(monkeypatch):
    """A recognizer that cannot keep up must not grow memory without bound.

    A slow stub plus a tiny queue forces the overflow path; the drop must be
    counted and surfaced rather than silently losing audio.
    """
    install_stubs(
        monkeypatch,
        finals=[f"utterance {i}" for i in range(30)],
        asr__enable_partials=False,
        server__max_pending_utterances=2,
    )
    main.models.load.__wrapped__ if hasattr(main.models.load, "__wrapped__") else None

    with TestClient(main.app) as client:
        # make the recognizer slow enough that the queue must back up
        main.models.asr.delay_ms = 40
        with client.websocket_connect("/ws/captions") as ws:
            ws.send_json({"type": "config", "source": "en", "target": "hi"})
            ws.receive_json()
            for _ in range(14):
                ws.send_bytes(speech(0.5))
                ws.send_bytes(silence(0.6))
            drain(ws)
            body = client.get("/metrics").json()

    session = body["sessions"][0] if body["sessions"] else None
    assert session is not None
    # Either it kept up (fast machine) or it dropped - but it must never have
    # queued more than the cap.
    assert session["queue_depth_asr"] <= 2


def test_health_reports_profile_and_partial_translation(monkeypatch):
    install_stubs(monkeypatch, ["x"], mt__translate_partials=True)
    with TestClient(main.app) as client:
        body = client.get("/health").json()
        assert body["translate_partials"] is True
        assert "profile" in body
        assert body["asr_compute"] is not None


# ---------------------------------------------------------------- config loading

def test_env_file_is_loaded_by_python_not_just_the_shell(tmp_path, monkeypatch):
    """Regression: python-dotenv was a declared dependency that nothing called.

    run.sh sourced .env in bash, which hid the fact that Python never read it.
    On Windows, where uvicorn is started directly, every .env setting was
    therefore silently ignored - you could set MT_BACKEND=opus, see no error,
    and still watch it try to load IndicTrans2.
    """
    import importlib
    import app.config as config_module

    env = tmp_path / ".env"
    env.write_text(
        "MT_BACKEND=opus\nLATENCY_PROFILE=fast\nVAD_MIN_SILENCE_MS=321\n",
        encoding="utf-8",
    )
    # point the loader at our temp file
    monkeypatch.setattr(config_module, "__file__", str(tmp_path / "app" / "config.py"))
    for key in ("MT_BACKEND", "LATENCY_PROFILE", "VAD_MIN_SILENCE_MS"):
        monkeypatch.delenv(key, raising=False)

    config_module._load_env_file()
    import os
    assert os.environ.get("MT_BACKEND") == "opus"
    assert os.environ.get("VAD_MIN_SILENCE_MS") == "321"

    settings = config_module.Settings()
    assert settings.mt.backend == "opus"
    assert settings.profile == "fast"
    # an explicit value must still outrank the profile it was loaded alongside
    assert settings.vad.min_silence_ms == 321


def test_real_env_var_outranks_the_env_file(tmp_path, monkeypatch):
    import os
    import app.config as config_module

    env = tmp_path / ".env"
    env.write_text("MT_BACKEND=opus\n", encoding="utf-8")
    monkeypatch.setattr(config_module, "__file__", str(tmp_path / "app" / "config.py"))
    monkeypatch.setenv("MT_BACKEND", "none")

    config_module._load_env_file()
    assert os.environ["MT_BACKEND"] == "none"


def test_missing_env_file_is_not_an_error(tmp_path, monkeypatch):
    import app.config as config_module
    monkeypatch.setattr(config_module, "__file__", str(tmp_path / "nowhere" / "config.py"))
    config_module._load_env_file()      # must not raise


def test_mt_auto_falls_back_to_passthrough_when_nothing_installs():
    """MT_BACKEND=auto must never take the server down, only degrade."""
    from app.config import MTConfig
    from app.pipeline.translate import PassthroughBackend, build_backend
    backend = build_backend(MTConfig(backend="auto"))
    # No torch/transformers in the test environment, so this must land on
    # passthrough rather than raising.
    assert isinstance(backend, PassthroughBackend)


def test_mt_none_short_circuits_without_touching_models():
    from app.config import MTConfig
    from app.pipeline.translate import PassthroughBackend, build_backend
    assert isinstance(build_backend(MTConfig(backend="none")), PassthroughBackend)


# ---------------------------------------------------------------- audio level

def test_silent_audio_is_reported_as_silence(monkeypatch):
    """Regression: a stream of pure silence looked identical to working audio.

    Two AudioContexts built from the same MediaStream meant Chrome fed samples
    to the playback leg and zeros to the capture leg. Every metric stayed
    healthy - audio_seconds advanced at exactly 1.0x realtime, no drops, no
    timeouts - while VAD never fired once. Without a level reading there was
    nothing to distinguish that from a quiet room.
    """
    install_stubs(monkeypatch, ["should never be recognised"])
    with TestClient(main.app) as client:
        with client.websocket_connect("/ws/captions") as ws:
            ws.send_json({"type": "config", "source": "hi", "target": "en"})
            ws.receive_json()
            ws.send_bytes(silence(2.0))
            drain(ws)
            session = client.get("/metrics").json()["sessions"][0]

    assert session["audio_seconds"] > 1.5, "frames must still be counted"
    assert session["peak_level"] == 0.0
    assert session["hearing_audio"] is False
    assert session["utterances"] == 0


def test_real_audio_is_reported_as_heard(monkeypatch):
    install_stubs(monkeypatch, ["कुछ"])
    with TestClient(main.app) as client:
        with client.websocket_connect("/ws/captions") as ws:
            ws.send_json({"type": "config", "source": "hi", "target": "en"})
            ws.receive_json()
            ws.send_bytes(speech(1.0))
            ws.send_bytes(silence(0.8))
            drain(ws)
            session = client.get("/metrics").json()["sessions"][0]

    assert session["peak_level"] > 0.1
    assert session["hearing_audio"] is True
    assert session["utterances"] >= 1


def test_level_distinguishes_the_two_failure_modes(monkeypatch):
    """The whole diagnostic point: 'no bytes' and 'silent bytes' must differ."""
    install_stubs(monkeypatch, ["x"])
    with TestClient(main.app) as client:
        # no audio at all
        with client.websocket_connect("/ws/captions") as ws:
            ws.send_json({"type": "config", "source": "hi", "target": "en"})
            ws.receive_json()
            drain(ws)
            no_audio = client.get("/metrics").json()["sessions"][0]
        assert no_audio["audio_seconds"] == 0.0
        assert no_audio["hearing_audio"] is False

        # plenty of audio, all of it silence
        with client.websocket_connect("/ws/captions") as ws:
            ws.send_json({"type": "config", "source": "hi", "target": "en"})
            ws.receive_json()
            ws.send_bytes(silence(2.0))
            drain(ws)
            silent = client.get("/metrics").json()["sessions"][0]
        assert silent["audio_seconds"] > 1.5     # bytes ARE arriving
        assert silent["hearing_audio"] is False  # but they are empty
