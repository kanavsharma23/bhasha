"""Voice activity detection and utterance segmentation.

Silero VAD runs on CPU so the GPU is never spent deciding whether silence is
silence. The model ships inside the ``silero-vad`` pip package, so this stage
needs no download and no credential.

``UtteranceSegmenter`` is the state machine that turns a continuous 16 kHz PCM
stream into discrete utterances. It owns four behaviours worth knowing about:

* **Pre-roll.** A ring buffer of the last ``pre_roll_ms`` is prepended to every
  utterance, because VAD fires a frame or two after speech actually starts and
  clipping the first phoneme measurably hurts recognition.
* **Hysteresis.** Entering speech needs ``threshold``; leaving it needs to drop
  under the lower ``neg_threshold``. Without the gap, breathy pauses chop a
  sentence into fragments.
* **Minimum speech.** Bursts shorter than ``min_speech_ms`` are discarded as
  noise rather than sent to the recogniser, which otherwise hallucinates text
  for door slams and keyboard clatter.
* **Hard cap.** Someone who talks for a minute without pausing would otherwise
  produce no captions at all, so an utterance is force-closed at
  ``max_utterance_ms`` and the next one continues immediately.
"""
from __future__ import annotations

import logging
from collections import deque
from dataclasses import dataclass
from typing import Optional

import numpy as np

from app.config import SAMPLE_RATE, VAD_FRAME_SAMPLES, VADConfig

logger = logging.getLogger(__name__)


@dataclass
class Utterance:
    """A closed span of speech, ready for recognition."""
    index: int
    audio: np.ndarray          # float32 in [-1, 1], 16 kHz mono
    start_sample: int
    end_sample: int
    forced: bool = False       # closed by the duration cap, not by silence

    @property
    def duration_s(self) -> float:
        return len(self.audio) / SAMPLE_RATE

    @property
    def t0(self) -> float:
        return self.start_sample / SAMPLE_RATE

    @property
    def t1(self) -> float:
        return self.end_sample / SAMPLE_RATE


class SileroVAD:
    """Thin wrapper around the bundled Silero JIT model.

    Exposes a single ``probability(frame)`` call. Kept separate from the
    segmenter so the segmenter can be unit-tested with a stub.
    """

    def __init__(self) -> None:
        import torch
        from silero_vad import load_silero_vad

        torch.set_num_threads(1)
        self._torch = torch
        self._model = load_silero_vad()
        logger.info("Silero VAD loaded (bundled JIT model, CPU)")

    def probability(self, frame: np.ndarray) -> float:
        if len(frame) != VAD_FRAME_SAMPLES:
            raise ValueError(
                f"Silero expects exactly {VAD_FRAME_SAMPLES} samples at 16 kHz, got {len(frame)}"
            )
        with self._torch.no_grad():
            tensor = self._torch.from_numpy(frame)
            return float(self._model(tensor, SAMPLE_RATE).item())

    def reset(self) -> None:
        self._model.reset_states()


class StubVAD:
    """Energy-gate stand-in used in tests and when torch is unavailable.

    Not good enough for production (it will trigger on any loud noise) but it
    makes the segmenter's state machine testable without torch installed.
    """

    def __init__(self, energy_threshold: float = 0.02) -> None:
        self.energy_threshold = energy_threshold

    def probability(self, frame: np.ndarray) -> float:
        rms = float(np.sqrt(np.mean(np.square(frame)))) if len(frame) else 0.0
        return 1.0 if rms >= self.energy_threshold else 0.0

    def reset(self) -> None:
        pass


class UtteranceSegmenter:
    """Streaming PCM in, discrete utterances out."""

    def __init__(self, vad, config: Optional[VADConfig] = None) -> None:
        self.vad = vad
        self.cfg = config or VADConfig()

        self._pre_roll_frames = max(
            1, int(self.cfg.pre_roll_ms * SAMPLE_RATE / 1000 / VAD_FRAME_SAMPLES)
        )
        self._min_silence_frames = max(
            1, int(self.cfg.min_silence_ms * SAMPLE_RATE / 1000 / VAD_FRAME_SAMPLES)
        )
        self._min_speech_samples = int(self.cfg.min_speech_ms * SAMPLE_RATE / 1000)
        self._max_utterance_samples = int(self.cfg.max_utterance_ms * SAMPLE_RATE / 1000)

        self._pre_roll: deque[np.ndarray] = deque(maxlen=self._pre_roll_frames)
        self._speech: list[np.ndarray] = []
        self._triggered = False
        self._silence_run = 0
        self._cursor = 0              # total samples consumed
        self._utt_start = 0
        self._utt_index = 0
        self._samples_at_last_partial = 0
        # Samples the VAD actually judged voiced. Tracked separately from the
        # utterance buffer, which also holds the synthetic pre-roll at the front
        # and up to min_silence_ms of real silence at the back. Measuring
        # min_speech_ms against the buffer length makes the noise filter dead:
        # with a 300 ms pre-roll, a 600 ms silence window and a 250 ms minimum,
        # a single 32 ms blip measures ~930 ms and always survives.
        self._voiced_samples = 0

    # -- introspection ----------------------------------------------------
    @property
    def in_speech(self) -> bool:
        return self._triggered

    @property
    def current_utterance_index(self) -> int:
        return self._utt_index

    @property
    def pending_samples(self) -> int:
        return sum(len(f) for f in self._speech)

    @property
    def voiced_samples(self) -> int:
        """Samples in the current utterance the VAD judged to be speech."""
        return self._voiced_samples

    def reset(self) -> None:
        self.vad.reset()
        self._pre_roll.clear()
        self._speech.clear()
        self._triggered = False
        self._silence_run = 0
        self._samples_at_last_partial = 0
        self._voiced_samples = 0

    # -- main entry point -------------------------------------------------
    def push(self, frame: np.ndarray) -> list[Utterance]:
        """Consume exactly one VAD frame; return any utterances it closed.

        Returns a list because the duration cap can close an utterance on the
        same frame that silence would have closed the next one.
        """
        if len(frame) != VAD_FRAME_SAMPLES:
            raise ValueError(f"expected {VAD_FRAME_SAMPLES} samples, got {len(frame)}")

        closed: list[Utterance] = []
        prob = self.vad.probability(frame)
        self._cursor += len(frame)

        if not self._triggered:
            self._pre_roll.append(frame)
            if prob >= self.cfg.threshold:
                # Speech onset. Seed the utterance with the pre-roll so the
                # first phoneme is not clipped.
                self._triggered = True
                self._silence_run = 0
                self._speech = list(self._pre_roll)
                self._utt_start = self._cursor - sum(len(f) for f in self._speech)
                self._samples_at_last_partial = 0
                # The onset frame is voiced; the rest of the pre-roll is not.
                self._voiced_samples = len(frame)
                self._pre_roll.clear()
            return closed

        # Currently inside an utterance.
        self._speech.append(frame)

        if prob < self.cfg.neg_threshold:
            self._silence_run += 1
            if self._silence_run >= self._min_silence_frames:
                utt = self._close(forced=False)
                if utt is not None:
                    closed.append(utt)
                return closed
        else:
            self._silence_run = 0
            self._voiced_samples += len(frame)

        if self.pending_samples >= self._max_utterance_samples:
            utt = self._close(forced=True)
            if utt is not None:
                closed.append(utt)
            # A forced cut means the speaker is still going: re-open immediately
            # so no audio is dropped on the floor.
            self._triggered = True
            self._silence_run = 0
            self._speech = []
            self._utt_start = self._cursor
            self._samples_at_last_partial = 0
            self._voiced_samples = 0

        return closed

    def should_emit_partial(self, interval_ms: int) -> bool:
        """True when enough new speech has accrued to be worth a provisional pass."""
        if not self._triggered:
            return False
        interval_samples = int(interval_ms * SAMPLE_RATE / 1000)
        if self.pending_samples - self._samples_at_last_partial >= interval_samples:
            self._samples_at_last_partial = self.pending_samples
            return True
        return False

    def snapshot(self) -> Optional[np.ndarray]:
        """Audio of the in-progress utterance, for a partial recognition pass."""
        if not self._triggered or not self._speech:
            return None
        return np.concatenate(self._speech)

    def flush(self) -> Optional[Utterance]:
        """Close the current utterance now, whatever its length."""
        if not self._triggered:
            return None
        return self._close(forced=True, ignore_min_speech=True)

    # -- internals --------------------------------------------------------
    def _close(self, forced: bool, ignore_min_speech: bool = False) -> Optional[Utterance]:
        audio = np.concatenate(self._speech) if self._speech else np.zeros(0, dtype=np.float32)
        voiced = self._voiced_samples
        self._triggered = False
        self._silence_run = 0
        self._speech = []
        self._pre_roll.clear()
        self._samples_at_last_partial = 0
        self._voiced_samples = 0

        # Gate on voiced duration, not buffer length. The buffer intentionally
        # keeps the pre-roll and the trailing silence, because that padding
        # measurably helps Whisper; neither is evidence that someone spoke.
        if not ignore_min_speech and voiced < self._min_speech_samples:
            logger.debug(
                "dropping burst: %d samples buffered, only %d voiced (< min_speech_ms)",
                len(audio), voiced,
            )
            return None
        if len(audio) == 0:
            return None

        self._utt_index += 1
        return Utterance(
            index=self._utt_index,
            audio=audio.astype(np.float32, copy=False),
            start_sample=self._utt_start,
            end_sample=self._utt_start + len(audio),
            forced=forced,
        )


class FrameSplitter:
    """Byte stream in, fixed-size float32 VAD frames out.

    The extension sends whatever WebSocket frame sizes the audio worklet
    produces; Silero needs exactly 512 samples. This absorbs the mismatch and
    carries the remainder across calls, including a byte that arrives split
    across two frames.
    """

    def __init__(self, frame_samples: int = VAD_FRAME_SAMPLES) -> None:
        self.frame_samples = frame_samples
        self._frame_bytes = frame_samples * 2
        self._tail = bytearray()

    def push(self, chunk: bytes) -> list[np.ndarray]:
        self._tail.extend(chunk)
        frames: list[np.ndarray] = []
        while len(self._tail) >= self._frame_bytes:
            raw = bytes(self._tail[: self._frame_bytes])
            del self._tail[: self._frame_bytes]
            pcm = np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768.0
            frames.append(pcm)
        return frames

    def reset(self) -> None:
        self._tail.clear()

    @property
    def buffered_bytes(self) -> int:
        return len(self._tail)
