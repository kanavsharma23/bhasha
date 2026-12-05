"""ASR backend interface, decode coercion and config completeness.

These exist because of a specific production failure: the Nemotron backend
crashed on every single utterance with

    TypeError: normalize() argument 2 must be str, not list

``processor.decode()`` returns a list for a batched tensor and a string for a
flat one. The backend assumed a string, and nothing caught it until real audio
reached a real model - the stub returned strings, so the test suite was green.
"""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import re
import pathlib

import numpy as np
import pytest

from app.config import ASRConfig, MTConfig
from app.pipeline.asr import AVAILABLE_BACKENDS, build_asr, coerce_text
from app.pipeline.asr.base import ASRResult, language_for_source_mode, parse_hotwords
from app.pipeline.normalize import normalize_whitespace


# ---------------------------------------------------------------- coerce_text

def test_plain_string_passes_through():
    assert coerce_text("hello world") == "hello world"


def test_single_element_list_is_the_production_bug():
    """A batched decode returns ['...'] where a flat one returns '...'."""
    assert coerce_text(["hello world"]) == "hello world"


def test_multi_element_list_is_joined():
    assert coerce_text(["hello", "world"]) == "hello world"


def test_tuple_behaves_like_a_list():
    assert coerce_text(("hello", "world")) == "hello world"


def test_dict_shapes():
    assert coerce_text({"text": "hello"}) == "hello"
    assert coerce_text({"transcription": "hello"}) == "hello"
    assert coerce_text({"transcript": "hello"}) == "hello"
    assert coerce_text({"unrelated": "hello"}) == ""


def test_nested_shapes():
    assert coerce_text({"text": ["hello", "world"]}) == "hello world"
    assert coerce_text([["hello"], ["world"]]) == "hello world"


def test_object_with_text_attribute():
    class Result:
        text = ["hello world"]
    assert coerce_text(Result()) == "hello world"


def test_empty_inputs():
    assert coerce_text(None) == ""
    assert coerce_text([]) == ""
    assert coerce_text("") == ""
    assert coerce_text({}) == ""


def test_coerced_output_always_survives_normalize_whitespace():
    """The actual contract that broke: whatever decode returns must be safe to
    hand to the text pipeline."""
    for value in ("a b", ["a b"], ["a", "b"], {"text": ["a b"]}, None, [], ("a",)):
        assert isinstance(normalize_whitespace(coerce_text(value)), str)


# ---------------------------------------------------------------- config

def test_every_cfg_attribute_a_backend_uses_actually_exists():
    """Static guard against `self.cfg.something_that_is_not_a_field`.

    A missing config field raises AttributeError only when that code path first
    runs - which for a GPU-only backend means on the user's machine, not here.
    """
    asr_fields = set(ASRConfig().__dataclass_fields__)
    backend_dir = pathlib.Path(__file__).parent.parent / "app" / "pipeline" / "asr"
    for path in backend_dir.glob("*.py"):
        used = set(re.findall(r"self\.cfg\.(\w+)", path.read_text()))
        missing = used - asr_fields
        assert not missing, f"{path.name} uses undefined ASRConfig fields: {sorted(missing)}"


def test_translate_cfg_attributes_exist():
    mt_fields = set(MTConfig().__dataclass_fields__)
    path = pathlib.Path(__file__).parent.parent / "app" / "pipeline" / "translate.py"
    used = set(re.findall(r"self\.cfg\.(\w+)", path.read_text()))
    missing = used - mt_fields
    assert not missing, f"translate.py uses undefined MTConfig fields: {sorted(missing)}"


def test_generation_is_bounded():
    """Unbounded generation both spams warnings and truncates arbitrarily."""
    assert ASRConfig().max_new_tokens >= 128


# ---------------------------------------------------------------- interface

def test_stub_backend_satisfies_the_interface():
    asr = build_asr(ASRConfig(backend="stub"))
    for attr in ("description", "device", "compute_type", "transcribe", "warmup"):
        assert hasattr(asr, attr), f"backend is missing {attr}"


def test_every_backend_accepts_the_full_transcribe_signature():
    """All five keyword arguments must be accepted by every backend.

    Regression: the session passes hotwords and context to every recognizer.
    When the ASR package was introduced, the test file's own stub had not been
    updated and every integration test failed with an unexpected keyword.
    """
    import inspect
    from app.pipeline.asr.stub_backend import StubASR
    from app.pipeline.asr.whisper_backend import WhisperASR
    from app.pipeline.asr.nemotron_backend import NemotronASR
    from app.pipeline.asr.srota_backend import SrotaASR

    required = {"audio", "language", "partial", "hotwords", "context"}
    for cls in (StubASR, WhisperASR, NemotronASR, SrotaASR):
        params = set(inspect.signature(cls.transcribe).parameters) - {"self"}
        assert required <= params, f"{cls.__name__}.transcribe missing {required - params}"


def test_every_backend_exposes_warmup():
    import inspect
    from app.pipeline.asr.stub_backend import StubASR
    from app.pipeline.asr.whisper_backend import WhisperASR
    from app.pipeline.asr.nemotron_backend import NemotronASR
    from app.pipeline.asr.srota_backend import SrotaASR
    for cls in (StubASR, WhisperASR, NemotronASR, SrotaASR):
        assert callable(getattr(cls, "warmup", None)), f"{cls.__name__} has no warmup"


def test_stub_round_trip():
    asr = build_asr(ASRConfig(backend="stub"))
    result = asr.transcribe(
        np.zeros(16000, dtype=np.float32),
        language="hi", partial=False, hotwords="ESP32", context="previous text",
    )
    assert isinstance(result, ASRResult)
    assert isinstance(result.text, str)
    assert asr.hotwords_seen == ["ESP32"]
    assert asr.contexts_seen == ["previous text"]


def test_empty_audio_returns_empty_result():
    asr = build_asr(ASRConfig(backend="stub"))
    assert asr.transcribe(np.zeros(0, dtype=np.float32)).is_empty


def test_unknown_backend_name_is_rejected_clearly():
    with pytest.raises(ValueError, match="unknown ASR backend"):
        build_asr(ASRConfig(backend="nonexistent"))


def test_available_backends_are_all_constructible_or_fail_cleanly():
    for name in AVAILABLE_BACKENDS:
        if name in {"auto", "stub"}:
            continue
        try:
            build_asr(ASRConfig(backend=name))
        except Exception as exc:
            # Expected here (no torch); must be an informative failure, not a
            # bare AttributeError from a typo in the backend itself.
            assert not isinstance(exc, (AttributeError, NameError, SyntaxError)), \
                f"{name} failed with a code-level error, not a missing dependency: {exc!r}"


# ---------------------------------------------------------------- helpers

def test_language_mapping():
    assert language_for_source_mode("hinglish") == "hi"
    assert language_for_source_mode("hi") == "hi"
    assert language_for_source_mode("en") == "en"
    assert language_for_source_mode("auto") is None
    assert language_for_source_mode("klingon") is None


def test_nemotron_locale_table_covers_every_canonical_code():
    from app.pipeline.asr.nemotron_backend import LOCALE
    assert LOCALE["hi"] == "hi-IN"
    assert LOCALE["en"] == "en-US"
    assert LOCALE[None] == "auto"


def test_hotword_parsing():
    assert parse_hotwords("ESP32, ROS 2\nAayush,  ") == ["ESP32", "ROS 2", "Aayush"]
    assert parse_hotwords("") == []
    assert parse_hotwords(None) == []


def test_asr_result_realtime_factor():
    assert ASRResult(text="x", duration_s=2.0, elapsed_ms=500).realtime_factor == 4.0
    assert ASRResult(text="x", duration_s=2.0, elapsed_ms=0).realtime_factor == 0.0
