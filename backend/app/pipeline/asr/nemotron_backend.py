"""NVIDIA Nemotron 3.5 ASR streaming 0.6B.

The recommended backend for this pipeline, for three reasons:

* **Code-switching is a design feature, not a side effect.** The model is
  prompt-conditioned on a language locale, and NVIDIA documents the prompt as
  letting it follow mid-sentence language switches rather than committing to one
  language per chunk - which is exactly the Hinglish failure mode that makes
  Whisper emit romanized Hindi or all-Devanagari English.
* **0.6B parameters.** It runs where Whisper large-v3-turbo will not, and the
  cache-aware FastConformer-RNNT decode is far cheaper than Whisper's
  autoregressive beam search, which is where most of the recognition latency
  in this pipeline came from.
* **Latency is a dial.** ``set_num_lookahead_tokens`` trades accuracy for
  time-to-final at runtime, no retraining.

Implemented against the **transformers** path (``AutoModelForRNNT``) rather
than NeMo on purpose: ``pip install "transformers>=5.13.0"`` against the heavy
NeMo toolkit install is a meaningful difference in how likely this is to work
on someone's machine. Needs transformers 5.13 or newer; below that the import
fails and the factory falls back to Whisper with a loud log line.

One behaviour to know about: in ``auto`` language mode the model appends a
language tag such as ``<hi-IN>`` after the terminal punctuation. Decoding with
``skip_special_tokens=True`` strips it; we decode twice when detection is on so
the tag can be reported as the detected language instead of thrown away.
"""
from __future__ import annotations

import logging
import re
import time
from typing import Optional

import numpy as np

from app.config import ASRConfig, SAMPLE_RATE
from app.pipeline.asr.base import (
    ASRResult,
    coerce_text,
    is_hallucination,
    parse_hotwords,
    resolve_device,
    silence,
)
from app.pipeline.normalize import normalize_whitespace

logger = logging.getLogger(__name__)

# Canonical code -> the locale string the prompt expects.
LOCALE = {"hi": "hi-IN", "en": "en-US", None: "auto"}

# Language tag the model emits in auto mode, e.g. "<hi-IN>".
_LANG_TAG_RE = re.compile(r"<([a-z]{2})-([A-Z]{2})>")


class NemotronASR:
    def __init__(self, config: Optional[ASRConfig] = None) -> None:
        import torch
        from transformers import AutoModelForRNNT, AutoProcessor

        self.cfg = config or ASRConfig()
        self._torch = torch

        device, _ = resolve_device(self.cfg.device)
        self.device = device
        self.compute_type = "bfloat16" if device in {"cuda", "mps"} else "float32"

        t0 = time.perf_counter()
        name = self.cfg.nemotron_model
        self._processor = AutoProcessor.from_pretrained(name)
        self._model = AutoModelForRNNT.from_pretrained(
            name,
            dtype=torch.bfloat16 if device == "cuda" else torch.float32,
        )
        self._model = self._model.to(device).eval()

        # Two rough edges in transformers' Nemotron/Parakeet generation code,
        # both cheap to defuse here and both noisy if left alone.
        #
        # 1. The shipped generation_config sets max_length, and we pass
        #    max_new_tokens on every call. transformers then warns, once per
        #    utterance, that the two conflict - thousands of identical lines
        #    that bury the warnings that matter. max_new_tokens is the one we
        #    want, so clear the other.
        #
        # 2. nemotron_asr_streaming delegates _update_model_kwargs_for_generation
        #    up to parakeet's, which reads self._symbols_at_frame. Only
        #    parakeet's own generate() initialises that attribute, so on the
        #    delegated path it can be absent - and nn.Module raises
        #    AttributeError for a missing attribute mid-decode, which loses the
        #    whole utterance. Seeding it is harmless: the real decode assigns
        #    over it on the first frame.
        try:
            if getattr(self._model.generation_config, "max_length", None):
                self._model.generation_config.max_length = None
        except Exception:
            logger.debug("could not clear generation_config.max_length", exc_info=True)
        if not hasattr(self._model, "_symbols_at_frame"):
            self._model._symbols_at_frame = None

        # Latency dial. Lower lookahead means the model commits sooner.
        try:
            self._processor.set_num_lookahead_tokens(self.cfg.nemotron_lookahead)
            self.streaming_latency_ms = getattr(self._processor, "streaming_latency_ms", None)
        except Exception:
            logger.debug("processor has no lookahead control", exc_info=True)
            self.streaming_latency_ms = None

        # The feature extractor is authoritative about the rate it wants; if it
        # disagrees with our capture rate we must resample rather than feed it
        # the wrong thing silently.
        self.model_sample_rate = int(
            getattr(self._processor.feature_extractor, "sampling_rate", SAMPLE_RATE)
        )
        if self.model_sample_rate != SAMPLE_RATE:
            logger.warning(
                "nemotron wants %d Hz but capture is %d Hz; audio will be resampled per call",
                self.model_sample_rate, SAMPLE_RATE,
            )

        logger.info(
            "nemotron %s loaded on %s/%s in %.1fs (lookahead=%s, latency=%s ms)",
            name, device, self.compute_type, time.perf_counter() - t0,
            self.cfg.nemotron_lookahead, self.streaming_latency_ms,
        )

    @property
    def description(self) -> str:
        suffix = f"@{self.streaming_latency_ms}ms" if self.streaming_latency_ms else ""
        return f"nemotron:{self.cfg.nemotron_model.split('/')[-1]}{suffix}"

    def warmup(self) -> None:
        try:
            self.transcribe(silence(1.0), language="hi", partial=True)
            logger.info("nemotron warmup done")
        except Exception as exc:
            # Visible, not DEBUG: warmup is the first call that actually runs
            # the processor and generate path, so a failure here means every
            # utterance will fail the same way. Silence would turn a clear
            # startup signal into mysterious mid-call errors.
            logger.warning(
                "nemotron warmup FAILED: %s\n"
                "  The model loaded but could not transcribe. Recognition will fail.\n"
                "  Set ASR_BACKEND=whisper in .env to use the fallback recognizer,\n"
                "  and run `python -m app.selftest --asr nemotron -v` for the traceback.",
                exc,
            )

    def _resample(self, audio: np.ndarray) -> np.ndarray:
        """Linear resample to the model's rate. Normally a no-op at 16 kHz."""
        if self.model_sample_rate == SAMPLE_RATE:
            return audio
        ratio = self.model_sample_rate / SAMPLE_RATE
        target_len = int(round(len(audio) * ratio))
        if target_len <= 0:
            return audio
        src_idx = np.linspace(0, len(audio) - 1, target_len, dtype=np.float32)
        return np.interp(src_idx, np.arange(len(audio), dtype=np.float32), audio).astype(np.float32)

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
        detect = language is None
        locale = LOCALE.get(language, "auto")
        wave = self._resample(np.asarray(audio, dtype=np.float32))

        inputs = self._processor(
            wave,
            sampling_rate=self.model_sample_rate,
            language=locale,
            return_tensors="pt",
        )
        inputs = inputs.to(self._model.device, dtype=self._model.dtype)

        # Re-seed per call: a decode that raised partway through can leave the
        # attribute deleted, and the next utterance would hit the same error.
        if not hasattr(self._model, "_symbols_at_frame"):
            self._model._symbols_at_frame = None

        with self._torch.no_grad():
            output = self._model.generate(
                **inputs,
                return_dict_in_generate=True,
                # Without this the model falls back to a generic default
                # max_length that varies per call, which both spams warnings
                # and silently caps long utterances at an arbitrary point.
                max_new_tokens=self.cfg.max_new_tokens,
            )

        sequences = output.sequences
        # decode() returns a list for a batched tensor and a string for a flat
        # one; coerce_text absorbs the difference. See base.coerce_text.
        text = normalize_whitespace(
            coerce_text(self._processor.decode(sequences, skip_special_tokens=True))
        )

        # In auto mode the emitted <xx-XX> tag is the model's own language
        # decision. Decode once more keeping specials so we can report it
        # rather than discard information we were handed for free.
        detected: Optional[str] = language
        if detect:
            try:
                raw = coerce_text(
                    self._processor.decode(sequences, skip_special_tokens=False)
                )
                match = _LANG_TAG_RE.search(raw)
                if match:
                    detected = match.group(1)
            except Exception:
                logger.debug("could not read language tag", exc_info=True)

        dropped = 0
        if not partial and is_hallucination(text):
            dropped, text = 1, ""

        if parse_hotwords(hotwords) and not getattr(self, "_warned_hotwords", False):
            # Contextual biasing on this checkpoint goes through the prompt
            # rather than a hotwords argument. Say so once instead of silently
            # ignoring the user's vocabulary list.
            logger.info(
                "nemotron backend ignores ASR_HOTWORDS on this checkpoint; "
                "use ASR_BACKEND=whisper if context biasing matters to you"
            )
            self._warned_hotwords = True

        return ASRResult(
            text=text,
            language=detected,
            duration_s=len(audio) / SAMPLE_RATE,
            elapsed_ms=(time.perf_counter() - t0) * 1000.0,
            dropped_segments=dropped,
            backend=self.description,
            segments=[{"text": text, "start": 0.0, "end": len(audio) / SAMPLE_RATE}] if text else [],
        )
