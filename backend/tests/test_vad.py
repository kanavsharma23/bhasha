"""Frame splitting and utterance segmentation."""
import numpy as np
import pytest

from app.config import SAMPLE_RATE, VAD_FRAME_SAMPLES, VADConfig
from app.pipeline.vad import FrameSplitter, StubVAD, UtteranceSegmenter


class ScriptedVAD:
    """Returns a predetermined probability per frame, for exact control."""
    def __init__(self, probs):
        self.probs = list(probs)
        self.i = 0

    def probability(self, frame):
        p = self.probs[self.i] if self.i < len(self.probs) else 0.0
        self.i += 1
        return p

    def reset(self):
        self.i = 0


def frame(value=0.0):
    return np.full(VAD_FRAME_SAMPLES, value, dtype=np.float32)


def feed(seg, probs):
    """Push one frame per probability; return all utterances closed."""
    closed = []
    for _ in probs:
        closed.extend(seg.push(frame(0.1)))
    return closed


# ---------- FrameSplitter ----------

def test_splitter_emits_exact_frames_and_keeps_remainder():
    fs = FrameSplitter()
    assert fs.push(b"\x00" * 1000) == []
    assert fs.buffered_bytes == 1000
    frames = fs.push(b"\x00" * 100)
    assert len(frames) == 1
    assert len(frames[0]) == VAD_FRAME_SAMPLES
    assert fs.buffered_bytes == 76


def test_splitter_handles_a_sample_split_across_two_chunks():
    fs = FrameSplitter()
    payload = np.arange(VAD_FRAME_SAMPLES, dtype="<i2").tobytes()
    # cut mid-sample (odd byte boundary)
    first, second = payload[:513], payload[513:]
    assert fs.push(first) == []
    frames = fs.push(second)
    assert len(frames) == 1
    np.testing.assert_allclose(
        frames[0], np.arange(VAD_FRAME_SAMPLES, dtype=np.float32) / 32768.0, atol=1e-7
    )


def test_splitter_converts_int16_to_unit_float():
    fs = FrameSplitter()
    pcm = np.full(VAD_FRAME_SAMPLES, 16384, dtype="<i2").tobytes()
    out = fs.push(pcm)[0]
    assert pytest.approx(out[0], abs=1e-6) == 0.5


def test_splitter_reset_clears_tail():
    fs = FrameSplitter()
    fs.push(b"\x00" * 100)
    fs.reset()
    assert fs.buffered_bytes == 0


def test_splitter_rejects_nothing_on_empty_input():
    assert FrameSplitter().push(b"") == []


# ---------- segmentation ----------

def test_single_utterance_opens_and_closes():
    cfg = VADConfig(threshold=0.5, neg_threshold=0.35, min_silence_ms=100,
                    min_speech_ms=50, pre_roll_ms=0, max_utterance_ms=60_000)
    seg = UtteranceSegmenter(ScriptedVAD([0.0, 0.9, 0.9, 0.9, 0.0, 0.0, 0.0, 0.0]), cfg)
    closed = feed(seg, [0] * 8)
    assert len(closed) == 1
    assert closed[0].index == 1
    assert not closed[0].forced


def test_noise_blip_is_dropped_despite_pre_roll_and_trailing_silence():
    """Regression: min_speech_ms must be measured against voiced samples.

    With a 300 ms pre-roll and a 600 ms silence window, a one-frame blip fills
    the utterance buffer with ~930 ms of audio. Gating on buffer length instead
    of voiced length let every door slam and keystroke through to the recognizer.
    """
    cfg = VADConfig(threshold=0.5, neg_threshold=0.35, min_silence_ms=600,
                    min_speech_ms=250, pre_roll_ms=300, max_utterance_ms=60_000)
    # one voiced frame (32 ms), then a long silence
    seg = UtteranceSegmenter(ScriptedVAD([0.0] * 10 + [0.9] + [0.0] * 30), cfg)
    closed = feed(seg, [0] * 41)
    assert closed == [], "a 32 ms blip must not reach the recognizer"


def test_real_speech_survives_the_same_gate():
    cfg = VADConfig(threshold=0.5, neg_threshold=0.35, min_silence_ms=600,
                    min_speech_ms=250, pre_roll_ms=300, max_utterance_ms=60_000)
    # ~20 voiced frames = 640 ms of speech, well over the 250 ms floor
    seg = UtteranceSegmenter(ScriptedVAD([0.0] * 5 + [0.9] * 20 + [0.0] * 30), cfg)
    closed = feed(seg, [0] * 55)
    assert len(closed) == 1
    assert closed[0].duration_s > 0.25


def test_voiced_samples_excludes_pre_roll():
    cfg = VADConfig(threshold=0.5, neg_threshold=0.35, min_silence_ms=10_000,
                    min_speech_ms=0, pre_roll_ms=300, max_utterance_ms=60_000)
    seg = UtteranceSegmenter(ScriptedVAD([0.0] * 10 + [0.9] * 3), cfg)
    feed(seg, [0] * 13)
    # 3 voiced frames, and the pre-roll frames must not be counted
    assert seg.voiced_samples == 3 * VAD_FRAME_SAMPLES


def test_pre_roll_is_prepended_to_the_utterance_audio():
    cfg = VADConfig(threshold=0.5, neg_threshold=0.35, min_silence_ms=100,
                    min_speech_ms=0, pre_roll_ms=300, max_utterance_ms=60_000)
    seg = UtteranceSegmenter(ScriptedVAD([0.0] * 10 + [0.9] * 5 + [0.0] * 5), cfg)
    closed = feed(seg, [0] * 20)
    assert len(closed) == 1
    # audio is longer than the voiced part, because pre-roll + trailing silence
    # are deliberately kept: that padding measurably helps Whisper.
    assert len(closed[0].audio) > 5 * VAD_FRAME_SAMPLES


def test_hysteresis_keeps_a_breath_pause_inside_one_utterance():
    """A dip between threshold and neg_threshold must not split the sentence."""
    cfg = VADConfig(threshold=0.5, neg_threshold=0.35, min_silence_ms=64,
                    min_speech_ms=0, pre_roll_ms=0, max_utterance_ms=60_000)
    seg = UtteranceSegmenter(
        ScriptedVAD([0.9, 0.9, 0.4, 0.4, 0.9, 0.9] + [0.0] * 5), cfg
    )
    closed = feed(seg, [0] * 11)
    assert len(closed) == 1, "the 0.4 dip sits in the hysteresis band"


def test_long_monologue_is_force_cut():
    cfg = VADConfig(threshold=0.5, neg_threshold=0.35, min_silence_ms=10_000,
                    min_speech_ms=0, pre_roll_ms=0,
                    max_utterance_ms=int(5 * VAD_FRAME_SAMPLES / SAMPLE_RATE * 1000))
    seg = UtteranceSegmenter(ScriptedVAD([0.9] * 30), cfg)
    closed = feed(seg, [0] * 30)
    assert len(closed) >= 2
    assert all(u.forced for u in closed)
    # indices are sequential, no gaps
    assert [u.index for u in closed] == list(range(1, len(closed) + 1))


def test_forced_cut_does_not_drop_audio():
    cfg = VADConfig(threshold=0.5, neg_threshold=0.35, min_silence_ms=10_000,
                    min_speech_ms=0, pre_roll_ms=0,
                    max_utterance_ms=int(4 * VAD_FRAME_SAMPLES / SAMPLE_RATE * 1000))
    seg = UtteranceSegmenter(ScriptedVAD([0.9] * 12), cfg)
    closed = feed(seg, [0] * 12)
    # consecutive utterances must butt up against each other
    for a, b in zip(closed, closed[1:]):
        assert b.start_sample == a.end_sample


def test_flush_closes_a_short_utterance_that_the_gate_would_drop():
    cfg = VADConfig(threshold=0.5, neg_threshold=0.35, min_silence_ms=10_000,
                    min_speech_ms=5_000, pre_roll_ms=0, max_utterance_ms=60_000)
    seg = UtteranceSegmenter(ScriptedVAD([0.9, 0.9]), cfg)
    feed(seg, [0, 0])
    utt = seg.flush()
    assert utt is not None and utt.forced


def test_flush_on_silence_returns_none():
    seg = UtteranceSegmenter(ScriptedVAD([0.0] * 5), VADConfig())
    feed(seg, [0] * 5)
    assert seg.flush() is None


def test_wrong_frame_size_is_rejected_loudly():
    seg = UtteranceSegmenter(StubVAD(), VADConfig())
    with pytest.raises(ValueError, match="512"):
        seg.push(np.zeros(256, dtype=np.float32))


def test_partial_interval_fires_once_per_window():
    cfg = VADConfig(threshold=0.5, neg_threshold=0.35, min_silence_ms=10_000,
                    min_speech_ms=0, pre_roll_ms=0, max_utterance_ms=60_000)
    seg = UtteranceSegmenter(ScriptedVAD([0.9] * 10), cfg)
    one_frame_ms = VAD_FRAME_SAMPLES / SAMPLE_RATE * 1000
    seg.push(frame(0.1))
    assert not seg.should_emit_partial(int(one_frame_ms * 3))
    seg.push(frame(0.1))
    seg.push(frame(0.1))
    assert seg.should_emit_partial(int(one_frame_ms * 3))
    # consumed: must not immediately fire again
    assert not seg.should_emit_partial(int(one_frame_ms * 3))


def test_no_partial_while_silent():
    seg = UtteranceSegmenter(ScriptedVAD([0.0] * 5), VADConfig())
    feed(seg, [0] * 5)
    assert not seg.should_emit_partial(10)
    assert seg.snapshot() is None


def test_snapshot_returns_in_progress_audio():
    cfg = VADConfig(threshold=0.5, neg_threshold=0.35, min_silence_ms=10_000,
                    min_speech_ms=0, pre_roll_ms=0, max_utterance_ms=60_000)
    seg = UtteranceSegmenter(ScriptedVAD([0.9] * 4), cfg)
    feed(seg, [0] * 3)
    snap = seg.snapshot()
    assert snap is not None and len(snap) == 3 * VAD_FRAME_SAMPLES


def test_utterance_timestamps_are_consistent():
    cfg = VADConfig(threshold=0.5, neg_threshold=0.35, min_silence_ms=100,
                    min_speech_ms=0, pre_roll_ms=0, max_utterance_ms=60_000)
    seg = UtteranceSegmenter(ScriptedVAD([0.0, 0.9, 0.9, 0.0, 0.0, 0.0]), cfg)
    closed = feed(seg, [0] * 6)
    u = closed[0]
    assert u.t1 > u.t0
    assert pytest.approx(u.t1 - u.t0, abs=1e-6) == u.duration_s


def test_stub_vad_is_an_energy_gate():
    v = StubVAD(energy_threshold=0.02)
    assert v.probability(np.full(VAD_FRAME_SAMPLES, 0.5, dtype=np.float32)) == 1.0
    assert v.probability(np.zeros(VAD_FRAME_SAMPLES, dtype=np.float32)) == 0.0
