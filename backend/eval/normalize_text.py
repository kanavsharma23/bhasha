"""Text normalization for scoring code-mixed Hindi-English.

This module exists because of one trap that makes naive Hinglish WER numbers
close to meaningless.

Word error rate assumes a single correct spelling. Code-mixed speech has no
such thing: the spoken word "deadline" in a Hindi sentence can legitimately be
written ``deadline`` or ``डेडलाइन``, and both are correct transcriptions of the
same sound. Score them against each other and you get a substitution error that
reflects a *convention mismatch*, not a recognition failure - and models that
happen to share your reference's convention look far better than they are.

So the harness reports two numbers:

``wer``
    Light normalization only: case folded, punctuation stripped, whitespace
    collapsed. Script is preserved, so this measures "did it produce my
    reference's exact convention".

``wer_script_agnostic``
    Additionally maps every Latin run to a canonical lowercase form and strips
    Devanagari matras, so ``deadline`` and ``डेडलाइन`` collapse toward the same
    token. Cruder, but it measures "did it hear the right words" independent of
    how either side chose to write them.

Report both and say which is which. A big gap between them is itself a finding:
it says the model heard correctly but wrote in a different convention than your
reference, which is a data-preparation issue rather than a model weakness.
"""
from __future__ import annotations

import re
import unicodedata

# --- character classes, built from explicit codepoints -------------------
# Devanagari punctuation. These sit INSIDE the 0900-097F letter block, so a
# naive "preserve all Devanagari" rule leaves sentence terminators in the
# scored text and every reference ending in a danda scores an insertion.
DANDAS = "\u0964\u0965\u0970\u0971"

# Combining marks to strip for the consonant skeleton: matras and the
# nukta/virama signs. Anusvara (U+0902) and candrabindu (U+0901) are
# deliberately NOT here even though Unicode classes them as marks - they carry
# a nasal consonant, so they must survive to be mapped to "n". Stripping them
# turns "मीटिंग" into "mtg" while "meeting" becomes "mtng", and the two stop
# colliding, which is the entire point of this normalization.
_DEVA_MARKS = re.compile(
    "[" "\u0900" "\u0903" "\u093A-\u094F" "\u0951-\u0957" "\u0962\u0963" "]"
)

# Strip everything that is neither a word character, whitespace, nor a
# Devanagari letter - and strip Devanagari punctuation explicitly.
_PUNCT = re.compile("[^\\w\\s\u0900-\u097F]|[" + DANDAS + "]", re.UNICODE)
_WS = re.compile(r"\s+")
# "y" is folded in with the vowels on purpose. It is a semivowel that the two
# scripts disagree about: Latin writes "chai" with a vowel digraph while
# Devanagari writes चाय with the consonant य. Dropping it on both sides keeps
# them consistent, which is what this metric needs - linguistic accuracy is not
# the goal, collision of identical words is.
_VOWELS = re.compile(r"[aeiouy]")

# Latin orthography folds, applied after the Devanagari mapping so both sides
# meet on one spelling. English spells sounds several ways that Devanagari
# spells once: "project" gives ``prjct`` while प्रोजेक्ट gives ``prjkt``.
# Each rule below is safe against Devanagari-derived text, which only ever
# contains "c" as part of "ch"/"chh" - hence the negative lookahead.
_LATIN_FOLDS = (
    (re.compile(r"c(?!h)"), "k"),   # project -> projekt
    (re.compile(r"q"), "k"),
    (re.compile(r"x"), "ks"),
    (re.compile(r"w"), "v"),        # Devanagari व maps to v
    (re.compile(r"z"), "j"),        # Hindi routinely writes z as ज
)

# A compact consonant-skeleton map: Devanagari -> rough Latin. Not a real
# transliterator and not meant to be; it only needs to bring the two scripts
# close enough that identical words collide.
_DEVA_TO_LATIN = {
    "\u0915": "k", "\u0916": "kh", "\u0917": "g", "\u0918": "gh", "\u0919": "n",
    "\u091A": "ch", "\u091B": "chh", "\u091C": "j", "\u091D": "jh", "\u091E": "n",
    "\u091F": "t", "\u0920": "th", "\u0921": "d", "\u0922": "dh", "\u0923": "n",
    "\u0924": "t", "\u0925": "th", "\u0926": "d", "\u0927": "dh", "\u0928": "n",
    "\u092A": "p", "\u092B": "ph", "\u092C": "b", "\u092D": "bh", "\u092E": "m",
    "\u092F": "y", "\u0930": "r", "\u0932": "l", "\u0935": "v", "\u0936": "sh",
    "\u0937": "sh", "\u0938": "s", "\u0939": "h", "\u0933": "l",
    "\u0905": "a", "\u0906": "a", "\u0907": "i", "\u0908": "i",
    "\u0909": "u", "\u090A": "u", "\u090F": "e", "\u0910": "ai",
    "\u0913": "o", "\u0914": "au", "\u090B": "ri",
    # nasal signs: kept through _DEVA_MARKS so they can land here
    "\u0902": "n", "\u0901": "n",
}


def light_normalize(text: str) -> str:
    """Case fold, strip punctuation, collapse whitespace. Script preserved."""
    text = unicodedata.normalize("NFC", text or "")
    text = text.lower()
    text = _PUNCT.sub(" ", text)
    return _WS.sub(" ", text).strip()


def script_agnostic_normalize(text: str) -> str:
    """Collapse both scripts to a shared consonant skeleton.

    The steps matter in this order:

    1. strip Devanagari matras, leaving bare consonants
    2. map Devanagari consonants to rough Latin
    3. fold Latin spelling variants (c->k, w->v, z->j, x->ks, q->k) so English
       orthography meets Devanagari's one-sound-one-letter spelling
    4. **strip vowels from both sides** - this is the step that makes the two
       scripts actually meet. Without it "deadline" stays ``deadline`` while
       "डेडलाइन" becomes ``dlin`` and they still score as a substitution,
       which defeats the whole purpose.
    5. collapse repeated letters, which transliteration introduces freely

    Deliberately lenient: it also collapses genuinely different words ("bat"
    and "bet" both become ``bt``). So treat this as a **lower bound** on error
    and always report it beside the strict number, never instead of it.
    """
    text = light_normalize(text)
    text = _DEVA_MARKS.sub("", text)
    text = "".join(_DEVA_TO_LATIN.get(ch, ch) for ch in text)
    for pattern, replacement in _LATIN_FOLDS:
        text = pattern.sub(replacement, text)
    text = _VOWELS.sub("", text)
    text = re.sub(r"(.)\1+", r"\1", text)
    return _WS.sub(" ", text).strip()


def code_mix_ratio(text: str) -> float:
    """Share of word tokens in the minority script. 0 = monolingual.

    Reported per clip so you can show WER as a function of how code-mixed the
    audio actually is - which is the interesting plot for this project.
    """
    from app.pipeline.normalize import script_ratio
    deva, latn = script_ratio(text)
    if deva == 0.0 or latn == 0.0:
        return 0.0
    return min(deva, latn)
