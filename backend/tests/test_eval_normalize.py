"""Scoring normalization for code-mixed text.

These tests encode the trap this module exists to avoid: on Hinglish, a naive
WER penalises a *transliteration convention mismatch* as if it were a
recognition error, so the harness has to report a script-agnostic number beside
the strict one.
"""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from eval.normalize_text import (
    code_mix_ratio, light_normalize, script_agnostic_normalize,
)

# Same utterance, two legitimate transcription conventions.
MIXED_SCRIPT = "कल का deadline slip हो गया है।"
ALL_DEVANAGARI = "कल का डेडलाइन स्लिप हो गया है"


def test_light_normalize_strips_danda():
    """The danda sits inside the Devanagari letter block, so a 'preserve all
    Devanagari' rule silently leaves sentence terminators in the scored text."""
    assert light_normalize("यह ठीक है।") == "यह ठीक है"
    assert light_normalize("समाप्त॥") == "समाप्त"


def test_light_normalize_folds_case_and_punctuation():
    assert light_normalize("  The  Deadline, Slipped!  ") == "the deadline slipped"


def test_light_normalize_preserves_script():
    """Strict mode must NOT collapse scripts - that is the other metric's job."""
    assert light_normalize(MIXED_SCRIPT) != light_normalize(ALL_DEVANAGARI)
    assert "deadline" in light_normalize(MIXED_SCRIPT)


def test_script_agnostic_collapses_transliteration_differences():
    assert script_agnostic_normalize(MIXED_SCRIPT) == script_agnostic_normalize(ALL_DEVANAGARI)


def test_anusvara_survives_as_a_nasal_consonant():
    """Regression: anusvara is a combining mark by Unicode class, but it carries
    /n/. Stripping it with the matras made "मीटिंग" -> mtg while "meeting" ->
    mtng, so the two stopped colliding."""
    assert script_agnostic_normalize("मीटिंग") == script_agnostic_normalize("meeting")


def test_latin_spelling_folds():
    """Regression: English spells one sound several ways; Devanagari spells it
    once. Without the folds "project" -> prjct and प्रोजेक्ट -> prjkt."""
    assert script_agnostic_normalize("project") == script_agnostic_normalize("प्रोजेक्ट")
    assert script_agnostic_normalize("week") == script_agnostic_normalize("वीक")


def test_ch_digraph_is_not_broken_by_the_c_fold():
    """c->k must not fire on 'ch', or it would collide with ख (kh)."""
    assert script_agnostic_normalize("chai") == script_agnostic_normalize("चाय")
    assert script_agnostic_normalize("chai") != script_agnostic_normalize("खाई")


def test_whole_sentence_round_trip():
    a = "project ka status kya hai?"
    b = "प्रोजेक्ट का स्टेटस क्या है"
    assert script_agnostic_normalize(a) == script_agnostic_normalize(b)


def test_agnostic_is_lenient_by_design():
    """Documented tradeoff: the consonant skeleton collapses distinct words, so
    this metric is a lower bound on error and is never reported alone."""
    assert script_agnostic_normalize("bat") == script_agnostic_normalize("bet")


def test_empty_and_punctuation_only_input():
    for text in ("", "   ", "...", "।", "!!!"):
        assert light_normalize(text) == ""
        assert script_agnostic_normalize(text) == ""


def test_code_mix_ratio():
    assert code_mix_ratio(MIXED_SCRIPT) > 0.0          # genuinely mixed
    assert code_mix_ratio(ALL_DEVANAGARI) == 0.0       # monolingual Hindi
    assert code_mix_ratio("the build is broken") == 0.0  # monolingual English


def test_code_mix_ratio_is_a_fraction():
    assert 0.0 <= code_mix_ratio(MIXED_SCRIPT) <= 1.0


# ---------------------------------------------------------------- metrics

from eval.run_eval import cer, chrf, edit_distance, markdown_table, summarize, wer


def test_edit_distance_basics():
    assert edit_distance([], []) == 0
    assert edit_distance(["a"], []) == 1
    assert edit_distance([], ["a"]) == 1
    assert edit_distance(list("kitten"), list("sitting")) == 3


def test_wer_counts_each_error_type():
    assert wer("a b c", "a b c") == 0.0
    assert wer("a b c", "a x c") == 1 / 3      # substitution
    assert wer("a b c", "a c") == 1 / 3        # deletion
    assert wer("a b c", "a b x c") == 1 / 3    # insertion


def test_wer_edge_cases():
    assert wer("", "") == 0.0
    assert wer("", "spurious") == 1.0          # insertion against nothing
    assert wer("a b", "") == 1.0               # everything deleted


def test_wer_can_exceed_one_with_many_insertions():
    """WER is not a percentage of a bounded quantity; a verbose hypothesis can
    score above 100%. Worth asserting so nobody 'fixes' it with a clamp."""
    assert wer("a", "x y z w") > 1.0


def test_cer_operates_on_characters():
    assert cer("abc", "abc") == 0.0
    assert cer("abc", "abd") == 1 / 3
    assert cer("", "") == 0.0


def test_chrf_bounds_and_ordering():
    assert chrf("hello world", "hello world") == 1.0
    assert chrf("hello world", "xyz qrs") < 0.1
    # closer hypothesis must score higher
    assert chrf("the deadline slipped", "the deadline slipped today") > \
           chrf("the deadline slipped", "completely different text")


def test_chrf_handles_devanagari():
    assert chrf("यह ठीक है", "यह ठीक है") == 1.0
    assert 0.0 <= chrf("यह ठीक है", "वह गलत था") <= 1.0


def test_chrf_empty_inputs():
    assert chrf("", "") == 0.0
    assert chrf("abc", "") == 0.0


def test_summarize_groups_and_sorts_by_wer():
    from eval.run_eval import ClipResult

    def make(asr, w):
        return ClipResult(
            clip_id="c", asr_backend=asr, mt_backend="m", reference="r",
            hypothesis="h", wer=w, wer_sa=w, cer=w, audio_s=1.0,
            asr_ms=10.0, rtf=100.0, code_mix=0.2,
        )

    summary = summarize([make("bad", 0.5), make("good", 0.1), make("good", 0.1)])
    assert [row["asr"] for row in summary] == ["good", "bad"]
    assert summary[0]["clips"] == 2
    assert summary[0]["chrf"] is None       # no reference translations supplied


def test_markdown_table_renders_without_translations():
    table = markdown_table([{
        "asr": "stub", "mt": "none", "clips": 3, "wer": 0.8, "wer_sa": 0.667,
        "cer": 0.718, "rtf": 12.3, "asr_ms": 81.0, "chrf": None, "mt_ms": None,
        "audio_s": 9.0,
    }])
    assert "| stub | none | 3 | 80.0% |" in table
    assert table.count("\n") == 2           # header, separator, one row
