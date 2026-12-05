"""Script analysis, Hinglish detection and translation routing."""
from app.pipeline.normalize import (
    AMBIGUOUS_TOKENS, detect_script, ends_sentence, is_code_mixed, join_runs,
    looks_romanized_hindi, normalize_whitespace, plan_translation,
    romanized_hindi_score, script_ratio, script_runs, word_count,
)

HINGLISH_MIXED = "कल का deadline slip हो गया है"
PURE_HINDI = "कल की मीटिंग दोपहर में है"
PURE_ENGLISH = "the deployment pipeline is broken again"
ROMAN_HINDI = "kal ka deadline slip ho gaya hai"


# ---------- script detection ----------

def test_detect_script():
    assert detect_script(PURE_HINDI) == "deva"
    assert detect_script(PURE_ENGLISH) == "latn"
    assert detect_script("12:30 !!") == "other"
    # mixed resolves to whichever script has more letters
    assert detect_script(HINGLISH_MIXED) == "deva"


def test_script_ratio_sums_to_one():
    deva, latn = script_ratio(HINGLISH_MIXED)
    assert abs((deva + latn) - 1.0) < 1e-9
    assert 0.0 < deva < 1.0 and 0.0 < latn < 1.0


def test_script_ratio_on_letterless_text():
    assert script_ratio("1234 ... !!") == (0.0, 0.0)


def test_is_code_mixed():
    assert is_code_mixed(HINGLISH_MIXED)
    assert not is_code_mixed(PURE_HINDI)
    assert not is_code_mixed(PURE_ENGLISH)
    # a single stray latin letter is not code-mixing
    assert not is_code_mixed("यह एक बहुत लंबा हिंदी वाक्य है जिसमें केवल एक अक्षर x है")


# ---------- run splitting ----------

def test_script_runs_are_lossless():
    for text in (HINGLISH_MIXED, PURE_HINDI, PURE_ENGLISH, ROMAN_HINDI, "", "a क b ख"):
        assert join_runs(script_runs(text)) == text, text


def test_script_runs_alternate_correctly():
    runs = script_runs(HINGLISH_MIXED)
    assert [r.script for r in runs] == ["deva", "latn", "deva"]
    assert runs[1].text.strip() == "deadline slip"


def test_script_runs_preserve_interior_punctuation():
    text = "ठीक है, deadline Friday तक है।"
    runs = script_runs(text)
    assert join_runs(runs) == text
    assert any("deadline" in r.text for r in runs if r.script == "latn")


def test_empty_input():
    assert script_runs("") == []
    assert join_runs([]) == ""


def test_run_has_letters_flag():
    runs = script_runs("हाँ -- 2026 -- ठीक")
    assert all(r.has_letters for r in runs if r.script == "deva")


# ---------- romanized hindi detection ----------

def test_detects_romanized_hindi():
    assert looks_romanized_hindi(ROMAN_HINDI)
    assert looks_romanized_hindi("aap kya keh rahe ho mujhe samajh nahi aaya")
    assert looks_romanized_hindi("mujhe lagta hai yeh theek nahin hai")


def test_does_not_flag_real_english():
    for text in (
        PURE_ENGLISH,
        "can you share the screen so everyone can see the dashboard",
        "I think we should postpone the review until the tests pass",
        "let me know if the staging environment is still down",
    ):
        assert not looks_romanized_hindi(text), text


def test_ambiguous_tokens_alone_do_not_trigger():
    # Every word here is in the ambiguous set; must not be read as Hindi.
    assert not looks_romanized_hindi("hi the to me so he she do no is a i")


def test_short_fragments_are_not_classified():
    # Too little evidence; forcing a guess here causes ASR re-run thrash.
    assert not looks_romanized_hindi("hai")
    assert not looks_romanized_hindi("ok hai")


def test_mixed_script_is_not_a_romanized_leak():
    # Already has Devanagari, so this is normal code-mixing, not the failure
    # mode where Whisper emitted Hindi in Latin script.
    assert not looks_romanized_hindi(HINGLISH_MIXED)


def test_score_is_a_fraction():
    assert 0.0 <= romanized_hindi_score(ROMAN_HINDI) <= 1.0
    assert romanized_hindi_score(PURE_ENGLISH) < 0.1
    assert romanized_hindi_score("") == 0.0


# ---------- translation routing ----------

def test_hinglish_to_english_goes_whole_string_to_indic_en():
    plan = plan_translation(HINGLISH_MIXED, "en")
    assert plan.direction == "indic_en"


def test_hinglish_to_hindi_translates_only_latin_runs():
    plan = plan_translation(HINGLISH_MIXED, "hi")
    assert plan.direction == "per_run"


def test_pure_hindi_to_english():
    assert plan_translation(PURE_HINDI, "en").direction == "indic_en"


def test_pure_hindi_to_hindi_is_passthrough():
    assert plan_translation(PURE_HINDI, "hi").direction == "passthrough"


def test_pure_english_to_hindi():
    assert plan_translation(PURE_ENGLISH, "hi").direction == "en_indic"


def test_pure_english_to_english_is_passthrough():
    assert plan_translation(PURE_ENGLISH, "en").direction == "passthrough"


def test_romanized_hindi_to_english_is_routed_through_indic_en():
    assert plan_translation(ROMAN_HINDI, "en").direction == "indic_en"


def test_empty_text_is_passthrough():
    assert plan_translation("", "en").direction == "passthrough"
    assert plan_translation("   ", "hi").direction == "passthrough"


def test_unknown_target_is_passthrough_not_crash():
    assert plan_translation(PURE_HINDI, "ta").direction == "passthrough"


# ---------- text utilities ----------

def test_ends_sentence_handles_danda():
    assert ends_sentence("यह ठीक है।")
    assert ends_sentence("is that fine?")
    assert ends_sentence("stop!")
    assert ends_sentence("done.   ")
    assert not ends_sentence("और फिर")
    assert not ends_sentence("and then we")


def test_normalize_whitespace():
    assert normalize_whitespace("  a\n\tb   c  ") == "a b c"
    assert normalize_whitespace("") == ""


def test_word_count_counts_devanagari():
    assert word_count(PURE_HINDI) == 6
    assert word_count("one two three") == 3
    assert word_count("123 !!!") == 0


# ---------- regression: Devanagari combining marks ----------

def test_devanagari_matras_do_not_split_words():
    """Regression: a ``\\w``-based tokenizer splits "की" into "क" plus a
    separator, because Devanagari vowel signs are combining marks that ``\\w``
    does not match. That over-counted Hindi words by ~50% and made the context
    buffer's word budget fire early on Hindi, fragmenting translations."""
    from app.pipeline.normalize import tokenize_words
    assert tokenize_words("कल की मीटिंग दोपहर में है") == [
        "कल", "की", "मीटिंग", "दोपहर", "में", "है",
    ]
    # every conjunct / matra form stays whole
    assert tokenize_words("क्षेत्र में शुरुआत") == ["क्षेत्र", "में", "शुरुआत"]


def test_word_count_matches_human_count_across_scripts():
    assert word_count("कल की मीटिंग दोपहर में है") == 6
    assert word_count("कल का deadline slip हो गया है") == 7
    assert word_count("one two three") == 3


def test_tokenizer_strips_edge_punctuation_only():
    from app.pipeline.normalize import tokenize_words
    assert tokenize_words("ठीक है, deadline Friday तक है।") == [
        "ठीक", "है", "deadline", "Friday", "तक", "है",
    ]
    # interior apostrophes and hyphens survive
    assert tokenize_words("don't re-run it") == ["don't", "re-run", "it"]


def test_script_ratio_is_word_based():
    deva, latn = script_ratio("कल का deadline slip हो गया है")
    # 5 Devanagari words, 2 Latin words
    assert abs(deva - 5 / 7) < 1e-9
    assert abs(latn - 2 / 7) < 1e-9


def test_single_english_word_still_counts_as_code_mixed():
    assert is_code_mixed("यह बहुत अच्छा deadline है और हम सब तैयार हैं")
