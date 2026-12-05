"""Script analysis and Hinglish routing.

This is the piece that makes code-mixed speech translatable, and it is worth
being precise about what the problem actually is.

Whisper, run with ``language="hi"``, transcribes a Hinglish utterance as a
*mixed-script* string: Hindi words come out in Devanagari, English words stay in
Latin.  So an utterance like "kal ka deadline slip ho gaya hai" arrives as
something close to::

    "कल का deadline slip हो गया है"

The two translation directions need completely different handling:

* **Hinglish -> English.**  Feed the whole mixed string to the indic->en model.
  IndicTrans2's preprocessor masks Latin runs as placeholders and restores them
  afterwards, so embedded English survives intact.  No transliteration needed.

* **Hinglish -> Hindi.**  The Devanagari is already correct; only the Latin runs
  need converting.  Those runs are *not* all the same thing: "deadline" is a
  borrowing a Hindi speaker would write in Devanagari, while "the build is
  broken" is a real English phrase that needs translating.  Rather than guess
  which is which with a dictionary, we hand each Latin run to the en->indic
  model, which was trained on exactly this distribution and transliterates
  borrowings while translating phrases.  Devanagari runs pass through untouched
  and everything is stitched back in original order.

There is a third case the ASR creates on its own: when Whisper auto-detects
``en`` on Hindi speech it emits *romanized* Hindi ("kal ka deadline slip ho gaya
hai") with no Devanagari at all.  Translating that as English produces garbage,
so ``looks_romanized_hindi`` detects it from Hindi function words and the caller
re-runs ASR with the language forced to ``hi``.
"""
from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass
from typing import Iterable, Literal

Script = Literal["deva", "latn", "other"]

# Devanagari block plus the Vedic/extended blocks that occasionally show up.
_DEVA_RE = re.compile(r"[ऀ-ॿ꣠-ꣿ᳐-᳿]")
_LATN_RE = re.compile(r"[A-Za-z]")

# Sentence-final punctuation, Devanagari danda included.
SENTENCE_END_RE = re.compile(r"[.!?।॥‽！？]\s*$")

# Hindi/Urdu function words as people actually romanize them in chat and in
# Whisper's English-mode output. Function words are the right signal here:
# content words vary wildly, but you cannot speak Hindi without these, and they
# essentially never appear in English text.
_ROMAN_HINDI_MARKERS = {
    # copula / auxiliaries
    "hai", "hain", "hi", "tha", "thi", "the", "thay", "honge", "hoga", "hogi",
    "hota", "hoti", "hone", "ho", "raha", "rahi", "rahe", "gaya", "gayi", "gaye",
    "diya", "liya", "kiya", "karna", "karne", "karta", "karti", "karte", "karo",
    "kar", "hua", "hui", "huye", "huye", "chahiye", "chaahiye", "sakta", "sakte",
    "sakti", "lagta", "lagti", "lagi", "laga", "paya", "payi", "diye",
    # negation / question words
    "nahi", "nahin", "nai", "nhi", "mat", "na", "kya", "kyu", "kyun", "kyon",
    "kyunki", "kyonki", "kaise", "kaisa", "kaisi", "kab", "kahan", "kaha",
    "kaun", "kitna", "kitni", "kitne", "kaunsa",
    # postpositions / particles
    "ka", "ki", "ke", "ko", "se", "mein", "mei", "me", "par", "pe", "tak",
    "liye", "lie", "wala", "wali", "wale", "bhi", "hee", "toh", "to", "bas",
    "sirf", "abhi", "phir", "fir", "aur", "ya", "lekin", "magar", "agar",
    "warna", "kuch", "kuchh", "sab", "sabhi", "koi", "kisi", "kisne", "jo",
    "joh", "wo", "woh", "yeh", "ye", "yahan", "wahan", "idhar", "udhar",
    # pronouns
    "main", "mai", "mera", "meri", "mere", "hum", "hamara", "hamari", "humara",
    "tum", "tumhara", "tumhe", "tujhe", "aap", "aapka", "aapki", "aapko",
    "uska", "uski", "uske", "unka", "unki", "unko", "iska", "iski", "inka",
    "usko", "use", "isko",
    # very common adverbs / time words in meeting speech
    "kal", "aaj", "parso", "subah", "shaam", "raat", "jaldi", "der", "thoda",
    "thodi", "zyada", "jyada", "bahut", "bohot", "accha", "achha", "theek",
    "thik", "sahi", "galat", "matlab", "yaar", "chalo", "dekho", "suno",
    "bola", "boli", "bolo", "kehna", "kaha", "pata", "milega", "milegi",
    "dena", "lena", "jana", "aana", "aaya", "aayi", "gaye",
}

# Words that are ambiguous between English and romanized Hindi. Counting these
# as Hindi evidence would flag ordinary English sentences, so they are excluded
# from the marker set above and listed here for documentation and testing.
AMBIGUOUS_TOKENS = frozenset({"hi", "the", "to", "me", "na", "so", "he", "she", "do", "no", "in", "is", "a", "i"})

_EFFECTIVE_MARKERS = _ROMAN_HINDI_MARKERS - AMBIGUOUS_TOKENS

# Word tokenization cannot use ``\w``. Devanagari vowel signs are combining
# marks (category Mc/Mn) which Python's ``\w`` does not match, so a regex class
# built from it splits "की" into "क" + separator and over-counts Hindi words by
# roughly half. That matters: ``word_count`` drives the context buffer's word
# budget, so the bug made the buffer flush early on exactly the language the
# buffer exists to protect. Tokenizing on whitespace and stripping edge
# punctuation is script-agnostic and gets every Indic script right.
_EDGE_PUNCT = " \t\r\n\u200b.,;:!?\"'`()[]{}<>/\\|*_~^=+-\u2013\u2014\u2018\u2019\u201c\u201d\u0964\u0965\u00bb\u00ab"


def tokenize_words(text: str) -> list[str]:
    """Whitespace tokens stripped of edge punctuation, keeping only those that
    contain at least one letter. Combining marks stay attached to their base."""
    words: list[str] = []
    for raw in text.split():
        token = raw.strip(_EDGE_PUNCT)
        if token and any(ch.isalpha() for ch in token):
            words.append(token)
    return words


def word_script(word: str) -> Script:
    """Script of a word, taken from its first letter."""
    for ch in word:
        sc = char_script(ch)
        if sc != "other":
            return sc
    return "other"


def char_script(ch: str) -> Script:
    if _DEVA_RE.match(ch):
        return "deva"
    if _LATN_RE.match(ch):
        return "latn"
    return "other"


def detect_script(text: str) -> Script:
    """Dominant script of a string, by word count.

    Counted in words rather than characters because Devanagari and Latin have
    very different characters-per-word, which makes a character ratio read as
    "mostly Latin" on sentences a human would call mostly Hindi.
    """
    deva, latn = _script_word_counts(text)
    if deva == 0 and latn == 0:
        return "other"
    return "deva" if deva >= latn else "latn"


def _script_word_counts(text: str) -> tuple[int, int]:
    deva = latn = 0
    for word in tokenize_words(text):
        sc = word_script(word)
        if sc == "deva":
            deva += 1
        elif sc == "latn":
            latn += 1
    return deva, latn


def script_ratio(text: str) -> tuple[float, float]:
    """(devanagari_fraction, latin_fraction) as a share of words."""
    deva, latn = _script_word_counts(text)
    total = deva + latn
    if total == 0:
        return (0.0, 0.0)
    return (deva / total, latn / total)


def is_code_mixed(text: str, min_minority_ratio: float = 0.08) -> bool:
    """True when the string genuinely mixes Devanagari and Latin words.

    The minority-share floor keeps a single stray character in a long sentence
    from registering as code-mixing. Measured in words, so one English term in
    a ten-word Hindi sentence does count - that is the common case and it needs
    handling, not filtering out.
    """
    deva, latn = script_ratio(text)
    if deva == 0.0 or latn == 0.0:
        return False
    return min(deva, latn) >= min_minority_ratio


@dataclass(frozen=True)
class Run:
    """A maximal same-script slice of an utterance."""
    script: Script
    text: str

    @property
    def has_letters(self) -> bool:
        return any(ch.isalpha() for ch in self.text)


def script_runs(text: str) -> list[Run]:
    """Split text into maximal Devanagari / Latin / neutral runs, order preserved.

    Neutral characters (spaces, digits, punctuation) attach to the run they
    follow so that re-joining the runs reproduces the input exactly. That
    round-trip property is what lets the Hinglish->Hindi path translate only the
    Latin runs and stitch the result back without losing spacing.
    """
    if not text:
        return []

    runs: list[Run] = []
    current_script: Script | None = None
    buf: list[str] = []

    for ch in text:
        sc = char_script(ch)
        if sc == "other":
            buf.append(ch)
            continue
        if current_script is None:
            current_script = sc
            buf.append(ch)
        elif sc == current_script:
            buf.append(ch)
        else:
            # Script boundary. Trailing neutrals belong to the run we are
            # closing; that keeps the join lossless.
            runs.append(Run(current_script, "".join(buf)))
            current_script = sc
            buf = [ch]

    if buf:
        runs.append(Run(current_script or "other", "".join(buf)))
    return runs


def join_runs(runs: Iterable[Run]) -> str:
    return "".join(r.text for r in runs)


def romanized_hindi_score(text: str) -> float:
    """Share of Latin word tokens that are unambiguous Hindi function words."""
    words = [w.lower() for w in tokenize_words(text) if word_script(w) == "latn"]
    if not words:
        return 0.0
    hits = sum(1 for w in words if w in _EFFECTIVE_MARKERS)
    return hits / len(words)


def looks_romanized_hindi(text: str, threshold: float = 0.18, min_words: int = 3) -> bool:
    """Detect Hindi written in Latin script.

    Used to catch Whisper auto-detecting ``en`` on Hindi speech, which yields
    romanized Hindi that is useless to an English translation model. The caller
    reacts by re-running ASR with the language pinned to ``hi``.

    ``threshold`` of 0.18 is deliberately low: Hindi function words are dense in
    real speech (typically 30-50% of tokens), while genuine English meeting
    speech scores ~0 once the ambiguous tokens are excluded.
    """
    words = [w for w in tokenize_words(text) if word_script(w) == "latn"]
    if len(words) < min_words:
        return False
    if _DEVA_RE.search(text):
        # Already has Devanagari; this is normal code-mixing, not the
        # romanized-leak failure mode.
        return False
    return romanized_hindi_score(text) >= threshold


def normalize_whitespace(text: str) -> str:
    text = unicodedata.normalize("NFC", text)
    return re.sub(r"\s+", " ", text).strip()


def ends_sentence(text: str) -> bool:
    return bool(SENTENCE_END_RE.search(text.rstrip()))


def word_count(text: str) -> int:
    return len(tokenize_words(text))


@dataclass(frozen=True)
class TranslationPlan:
    """How a single utterance should be routed through the MT models.

    ``direction`` is one of:
      * ``"passthrough"`` - no translation needed, emit source as-is
      * ``"indic_en"``    - whole string through indic->en
      * ``"en_indic"``    - whole string through en->indic
      * ``"per_run"``     - translate Latin runs via en->indic, keep Devanagari
    """
    direction: Literal["passthrough", "indic_en", "en_indic", "per_run"]
    reason: str


def plan_translation(text: str, target: str, source_hint: str = "auto") -> TranslationPlan:
    """Decide how to translate one utterance, given the user's target language.

    ``target`` is ``"hi"`` or ``"en"``. ``source_hint`` is the user's declared
    source mode (``auto``/``hi``/``en``/``hinglish``) and is used only to break
    ties the text itself cannot settle.
    """
    text = text.strip()
    if not text:
        return TranslationPlan("passthrough", "empty")

    deva, latn = script_ratio(text)
    mixed = is_code_mixed(text)

    if target == "en":
        if deva == 0.0:
            # Pure Latin. Either real English (nothing to do) or romanized Hindi
            # that the ASR stage should already have caught and re-run.
            if looks_romanized_hindi(text):
                return TranslationPlan("indic_en", "romanized hindi in latin script")
            return TranslationPlan("passthrough", "already english")
        # Any Devanagari present: indic->en handles mixed input directly,
        # masking the Latin runs as placeholders.
        return TranslationPlan("indic_en", "code-mixed" if mixed else "devanagari source")

    if target == "hi":
        if latn == 0.0:
            return TranslationPlan("passthrough", "already hindi")
        if deva == 0.0:
            if looks_romanized_hindi(text):
                # Romanized Hindi with a Hindi target: round-tripping through
                # English would destroy it. Send it to indic->en? No - the right
                # move is to leave it for the ASR re-run, which produces proper
                # Devanagari. Until then, pass it through unchanged.
                return TranslationPlan("passthrough", "romanized hindi awaiting asr re-run")
            return TranslationPlan("en_indic", "pure english source")
        # Mixed script with a Hindi target: translate only the Latin runs.
        return TranslationPlan("per_run", "code-mixed, latin runs only")

    return TranslationPlan("passthrough", f"unknown target {target!r}")
