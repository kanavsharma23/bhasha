"""Context buffer flush rules."""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from app.config import BufferConfig
from app.pipeline.buffer import ContextBuffer


class FakeClock:
    def __init__(self): self.t = 1000.0
    def __call__(self): return self.t
    def advance(self, ms): self.t += ms / 1000.0


def test_sentence_end_flushes_immediately():
    buf = ContextBuffer(BufferConfig(max_words=50, max_wait_ms=99_999))
    assert buf.add(1, "कल मीटिंग है") is None          # no terminal punctuation
    unit = buf.add(2, "सब ठीक है।")                     # danda
    assert unit is not None
    assert unit.reason == "sentence_end"
    assert unit.utts == [1, 2]
    assert "कल मीटिंग है सब ठीक है।" == unit.text
    assert buf.is_empty


def test_word_budget_flushes():
    buf = ContextBuffer(BufferConfig(max_words=5, max_wait_ms=99_999))
    assert buf.add(1, "one two") is None
    assert buf.add(2, "three four") is None
    unit = buf.add(3, "five six")
    assert unit is not None and unit.reason == "word_budget"
    assert unit.utts == [1, 2, 3]


def test_age_backstop_is_polled_not_automatic():
    clock = FakeClock()
    buf = ContextBuffer(BufferConfig(max_words=50, max_wait_ms=2000), clock=clock)
    buf.add(1, "a rambling clause with no end")
    assert not buf.due_for_flush()
    clock.advance(1999)
    assert not buf.due_for_flush()
    clock.advance(2)
    assert buf.due_for_flush()
    unit = buf.flush("age")
    assert unit is not None and unit.utts == [1]


def test_empty_and_whitespace_input_is_ignored():
    buf = ContextBuffer(BufferConfig(max_words=2, max_wait_ms=1000))
    assert buf.add(1, "") is None
    assert buf.add(2, "   ") is None
    assert buf.is_empty
    assert buf.flush() is None


def test_flush_on_empty_buffer_returns_none():
    assert ContextBuffer().flush() is None


def test_timestamps_span_the_whole_unit():
    buf = ContextBuffer(BufferConfig(max_words=100, max_wait_ms=99_999))
    buf.add(1, "first", t0=1.0, t1=2.0)
    buf.add(2, "second", t0=2.5, t1=4.0)
    unit = buf.flush("manual")
    assert unit.t0 == 1.0 and unit.t1 == 4.0


def test_language_taken_from_first_tagged_segment():
    buf = ContextBuffer(BufferConfig(max_words=100, max_wait_ms=99_999))
    buf.add(1, "x", lang=None)
    buf.add(2, "y", lang="hi")
    assert buf.flush().lang == "hi"


def test_reset_discards_pending():
    buf = ContextBuffer(BufferConfig(max_words=100, max_wait_ms=99_999))
    buf.add(1, "pending text")
    buf.reset()
    assert buf.is_empty and buf.flush() is None
