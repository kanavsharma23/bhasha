"""Neural machine translation, hi <-> en, with code-mixed input handled.

Three interchangeable backends behind one ``Translator`` interface:

``indictrans2`` (default)
    ``ai4bharat/indictrans2-{indic-en,en-indic}-dist-200M``. Best quality for
    Indic pairs by a wide margin, permissively licensed, ~450 MB per direction.
    Trained on Indian data, so English loanwords written in Devanagari -
    मीटिंग, कैंसिल, नॉर्मल - are in its distribution rather than out of it.
    ``IndicTransToolkit`` improves it further by masking entities before the
    forward pass, but it is NOT required: the only thing the checkpoints cannot
    work without is the language-tag prefix, which ``_TagOnlyProcessor`` below
    supplies. That matters because the toolkit publishes no Windows wheels and
    so demands a C++ toolchain nobody should need for a translation model.

``opus``
    ``Helsinki-NLP/opus-mt-{hi-en,en-hi}``. ~300 MB per direction, runs fine on
    CPU, and markedly weaker on the Hindi a meeting actually contains. Its
    characteristic failure is to invent a proper noun out of a loanword it
    cannot segment - कैंसिल becomes "Cleopralate" rather than "cancelled".
    Keep it as the no-GPU fallback, not as the default.

``none``
    Passthrough. Captions appear in the source language only. Useful for
    bringing the capture path up before any MT model is downloaded.

The ``per_run`` route is the Hinglish -> Hindi case: Devanagari runs pass
through untouched and only the Latin runs are translated, then everything is
stitched back in original order. See ``normalize.py`` for why.
"""
from __future__ import annotations

import logging
import time
from collections import OrderedDict
from dataclasses import dataclass
from typing import Optional, Protocol

from app.config import MTConfig
from app.pipeline.normalize import (
    Run,
    TranslationPlan,
    join_runs,
    normalize_whitespace,
    plan_translation,
    script_runs,
)

logger = logging.getLogger(__name__)

FLORES = {"hi": "hin_Deva", "en": "eng_Latn"}


@dataclass
class TranslationResult:
    text: str
    route: str
    elapsed_ms: float = 0.0
    backend: str = ""
    cached: bool = False


class TranslatorBackend(Protocol):
    description: str

    def translate(
        self, texts: list[str], src: str, tgt: str, num_beams: Optional[int] = None
    ) -> list[str]:
        """Translate a batch. ``src``/``tgt`` are ``"hi"`` or ``"en"``.

        ``num_beams`` overrides the configured width for this call alone, so a
        provisional caption can stay greedy while the settled one that replaces
        it gets a proper search.
        """
        ...


def _resolve_device(requested: str) -> str:
    if requested not in {"auto", ""}:
        return requested
    try:
        import torch
        if torch.cuda.is_available():
            return "cuda"
    except Exception:
        pass
    return "cpu"


class PassthroughBackend:
    description = "none (passthrough)"

    def translate(
        self, texts: list[str], src: str, tgt: str, num_beams: Optional[int] = None
    ) -> list[str]:
        return list(texts)


class _TagOnlyProcessor:
    """The part of IndicProcessor the checkpoints genuinely require.

    IndicTrans2 was trained with every source sentence prefixed by its language
    pair - ``"hin_Deva eng_Latn <sentence>"``. Without that prefix the model has
    no idea what it is reading or writing and the output is garbage, so this is
    the one piece of preprocessing that is load-bearing.

    What the real toolkit adds on top: masking numbers, URLs and named entities
    behind placeholders so they survive the forward pass verbatim, plus
    Indic-NLP normalisation and detokenisation of the output. Those improve
    quality on text dense with entities; they are not needed for the model to
    produce fluent translations. Losing them costs far less than falling all the
    way back to opus-mt, which is what happens when the toolkit import is
    allowed to take the whole backend down with it.
    """

    name = "built-in tagger"

    def preprocess_batch(self, texts: list[str], src_lang: str, tgt_lang: str) -> list[str]:
        return [f"{src_lang} {tgt_lang} {text.strip()}" for text in texts]

    def postprocess_batch(self, texts: list[str], lang: str) -> list[str]:
        return [text.strip() for text in texts]


def _load_processor():
    """Prefer the real toolkit; fall back rather than fail.

    The import path moved between releases, so try both before giving up.
    """
    for module, attr in (
        ("IndicTransToolkit.processor", "IndicProcessor"),
        ("IndicTransToolkit", "IndicProcessor"),
    ):
        try:
            mod = __import__(module, fromlist=[attr])
            return getattr(mod, attr)(inference=True), "IndicTransToolkit"
        except Exception:
            continue
    return _TagOnlyProcessor(), "built-in tagger"


class IndicTrans2Backend:
    """IndicTrans2 distilled models, one per direction, loaded lazily."""

    def __init__(self, config: MTConfig) -> None:
        import torch
        from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

        self.cfg = config
        self.device = _resolve_device(config.device)
        self._torch = torch
        self._AutoModel = AutoModelForSeq2SeqLM
        self._AutoTok = AutoTokenizer
        self._processor, proc_name = _load_processor()
        self._loaded: dict[str, tuple] = {}
        short = config.indic_en_model.rsplit("/", 1)[-1]
        self.description = f"{short} ({self.device}, {proc_name})"
        logger.info(
            "IndicTrans2 backend ready on %s using %s (models load on first use)",
            self.device, proc_name,
        )

    def _model_name(self, src: str, tgt: str) -> str:
        if src == "en" and tgt != "en":
            return self.cfg.en_indic_model
        return self.cfg.indic_en_model

    def _get(self, src: str, tgt: str):
        key = f"{src}->{tgt}"
        if key in self._loaded:
            return self._loaded[key]
        name = self._model_name(src, tgt)
        t0 = time.perf_counter()
        try:
            tok = self._AutoTok.from_pretrained(name, trust_remote_code=True)
            model = self._AutoModel.from_pretrained(
                name,
                trust_remote_code=True,
                dtype=self._torch.float16 if self.device == "cuda" else self._torch.float32,
            )
        except Exception as exc:
            raise _explain_load_failure(name, exc) from exc
        model = model.to(self.device).eval()
        logger.info("loaded %s for %s in %.1fs", name, key, time.perf_counter() - t0)
        self._loaded[key] = (tok, model)
        return self._loaded[key]

    def translate(
        self, texts: list[str], src: str, tgt: str, num_beams: Optional[int] = None
    ) -> list[str]:
        texts = [t for t in texts]
        if not texts:
            return []
        beams = self.cfg.num_beams if num_beams is None else max(1, num_beams)
        tok, model = self._get(src, tgt)
        src_code, tgt_code = FLORES[src], FLORES[tgt]

        batch = self._processor.preprocess_batch(texts, src_lang=src_code, tgt_lang=tgt_code)
        enc = tok(
            batch,
            truncation=True,
            padding="longest",
            return_tensors="pt",
            max_length=512,
        ).to(self.device)

        with self._torch.no_grad():
            out = model.generate(
                **enc,
                num_beams=beams,
                num_return_sequences=1,
                max_new_tokens=self.cfg.max_new_tokens,
                # early_stopping only means anything under beam search, and
                # passing it with one beam makes transformers complain.
                early_stopping=beams > 1,
                use_cache=True,
            )

        decoded = tok.batch_decode(out, skip_special_tokens=True)
        return self._processor.postprocess_batch(decoded, lang=tgt_code)


class OpusMTBackend:
    """Marian models. Small, CPU-friendly, weaker on code-mixed text."""

    def __init__(self, config: MTConfig) -> None:
        import torch
        from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

        self.cfg = config
        self.device = _resolve_device(config.device)
        self._torch = torch
        self._AutoModel = AutoModelForSeq2SeqLM
        self._AutoTok = AutoTokenizer
        self._loaded: dict[str, tuple] = {}
        self.description = f"opus-mt ({self.device})"

    def _model_name(self, src: str, tgt: str) -> str:
        if src == "hi" and tgt == "en":
            return self.cfg.opus_hi_en_model
        if src == "en" and tgt == "hi":
            return self.cfg.opus_en_hi_model
        raise ValueError(f"opus backend has no model for {src}->{tgt}")

    def _get(self, src: str, tgt: str):
        key = f"{src}->{tgt}"
        if key not in self._loaded:
            name = self._model_name(src, tgt)
            tok = self._AutoTok.from_pretrained(name)
            model = self._AutoModel.from_pretrained(name).to(self.device).eval()
            logger.info("loaded %s for %s", name, key)
            self._loaded[key] = (tok, model)
        return self._loaded[key]

    def translate(
        self, texts: list[str], src: str, tgt: str, num_beams: Optional[int] = None
    ) -> list[str]:
        if not texts:
            return []
        beams = self.cfg.num_beams if num_beams is None else max(1, num_beams)
        tok, model = self._get(src, tgt)
        enc = tok(texts, return_tensors="pt", padding=True, truncation=True, max_length=512).to(self.device)
        with self._torch.no_grad():
            out = model.generate(
                **enc,
                num_beams=beams,
                max_new_tokens=self.cfg.max_new_tokens,
                early_stopping=beams > 1,
                # Marian on short fragments loops: "brother, brother, brother".
                no_repeat_ngram_size=4,
            )
        return tok.batch_decode(out, skip_special_tokens=True)


class NLLBBackend:
    """Meta's NLLB-200, distilled. The route that needs no Hugging Face account.

    Clearly better than opus-mt on Hindi, clearly below IndicTrans2, and
    ungated - which is the entire reason it is here. It does not take a text
    tag prefix like IndicTrans2: the source language is set on the tokenizer
    and the target is forced as the first generated token, so it needs its own
    backend rather than a model-name swap.

    LICENCE: CC-BY-NC. Free for coursework and research, NOT for commercial
    use. That is why ``auto`` never selects it - silently swapping a
    permissively licensed model for a non-commercial one is not a decision a
    fallback chain should make on your behalf. Ask for it by name.
    """

    def __init__(self, config: MTConfig) -> None:
        import torch
        from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

        self.cfg = config
        self.device = _resolve_device(config.device)
        self._torch = torch
        self._AutoModel = AutoModelForSeq2SeqLM
        self._AutoTok = AutoTokenizer
        self._loaded: Optional[tuple] = None
        short = config.nllb_model.rsplit("/", 1)[-1]
        self.description = f"{short} ({self.device}, CC-BY-NC)"

    def _get(self):
        if self._loaded is None:
            name = self.cfg.nllb_model
            t0 = time.perf_counter()
            try:
                tok = self._AutoTok.from_pretrained(name)
                model = self._AutoModel.from_pretrained(
                    name,
                    dtype=self._torch.float16 if self.device == "cuda" else self._torch.float32,
                )
            except Exception as exc:
                raise _explain_load_failure(name, exc) from exc
            model = model.to(self.device).eval()
            logger.info("loaded %s in %.1fs", name, time.perf_counter() - t0)
            self._loaded = (tok, model)
        return self._loaded

    def translate(
        self, texts: list[str], src: str, tgt: str, num_beams: Optional[int] = None
    ) -> list[str]:
        if not texts:
            return []
        beams = self.cfg.num_beams if num_beams is None else max(1, num_beams)
        tok, model = self._get()
        tok.src_lang = FLORES[src]

        enc = tok(
            texts, return_tensors="pt", padding=True, truncation=True, max_length=512
        ).to(self.device)

        # lang_code_to_id was removed in transformers 5; the language codes are
        # ordinary added tokens, so look the target up the normal way.
        bos = tok.convert_tokens_to_ids(FLORES[tgt])
        with self._torch.no_grad():
            out = model.generate(
                **enc,
                forced_bos_token_id=bos,
                num_beams=beams,
                max_new_tokens=self.cfg.max_new_tokens,
                early_stopping=beams > 1,
            )
        return [s.strip() for s in tok.batch_decode(out, skip_special_tokens=True)]


def _explain_load_failure(name: str, exc: Exception) -> Exception:
    """Turn a 400-line hub traceback into the one sentence that helps.

    A gated repo raises deep inside huggingface_hub, and transformers re-raises
    it three times on the way out. Logged verbatim, once per utterance, it
    buries the single fact that matters: this is an access problem, not a bug,
    and no amount of re-running fixes it.
    """
    text = f"{type(exc).__name__}: {exc}"
    gated = "gated" in text.lower() or "401" in text or "restricted" in text.lower()
    if gated:
        return RuntimeError(
            f"{name} is gated on Hugging Face - access has to be granted to your "
            f"account before any download works.\n"
            f"  1. Sign in and open https://huggingface.co/{name}\n"
            f"  2. Accept the terms on that page (free, usually instant)\n"
            f"  3. Make a read token at https://huggingface.co/settings/tokens\n"
            f"  4. Put HF_TOKEN=hf_... in backend/.env and restart\n"
            f"  No account, or waiting on approval? Set MT_BACKEND=nllb for an "
            f"ungated model that is still far better than opus-mt."
        )
    if "ConnectionError" in text or "Max retries" in text or "Name or service" in text:
        return RuntimeError(
            f"{name} could not be downloaded: no route to huggingface.co. "
            f"Check the network, or unset HF_HUB_OFFLINE if you set it before "
            f"this model was ever cached."
        )
    return exc


def build_backend(config: Optional[MTConfig] = None) -> TranslatorBackend:
    """Construct the configured backend, degrading rather than crashing.

    Order of preference is indictrans2 -> opus -> passthrough. A missing
    dependency downgrades with a loud warning instead of taking the server down,
    because a running capture path with untranslated captions is far more useful
    than no server at all.
    """
    cfg = config or MTConfig()
    want = (cfg.backend or "auto").lower()

    if want == "none":
        return PassthroughBackend()

    explicit = want != "auto"

    # Never reached by ``auto``: see the licence note on NLLBBackend.
    if want == "nllb":
        try:
            return NLLBBackend(cfg)
        except Exception as exc:
            logger.error("MT_BACKEND=nllb could not load: %s", exc)
            want = "opus"

    if want in {"auto", "indictrans2"}:
        try:
            return IndicTrans2Backend(cfg)
        except Exception as exc:
            if explicit:
                # They asked for this one by name; say exactly why it failed and
                # what to do, rather than quietly handing back a different model.
                logger.error(
                    "MT_BACKEND=indictrans2 could not load: %s\n"
                    "  The toolkit is optional now, so this is NOT the MSVC problem. "
                    "Likely causes: no network for the first model download, or "
                    "sentencepiece missing from the venv.\n"
                    "  Set MT_BACKEND=opus to fall back, or MT_BACKEND=none to "
                    "confirm the rest of the pipeline works.",
                    exc,
                )
            else:
                logger.warning(
                    "IndicTrans2 unavailable (%s); falling back to opus-mt, whose "
                    "Hindi output is markedly worse. This is worth fixing rather "
                    "than silencing.", exc,
                )
            want = "opus"

    if want == "opus":
        try:
            return OpusMTBackend(cfg)
        except Exception as exc:
            logger.error(
                "opus-mt could not load either (%s). Captions will appear in the "
                "SOURCE language only. Check your internet connection for the "
                "first model download.", exc,
            )

    return PassthroughBackend()


class TranslationCache:
    """Bounded LRU over (text, target) -> translation.

    Meeting speech is extremely repetitive: "haan", "theek hai", "okay", "next
    slide", "can you hear me". Each repeat is an identical forward pass, so
    caching removes the MT stage from the latency path entirely for a
    meaningful share of utterances - and it matters most for partials, which
    re-translate an overlapping prefix every few hundred milliseconds.

    Keyed on the exact source string AND the beam width, so there is no
    correctness risk: a hit returns what the model itself produced for that
    input at that setting. The beam width has to be in the key - without it a
    greedy partial would be served back as the settled final that is supposed
    to replace it, and the search would never happen.
    """

    def __init__(self, capacity: int = 512) -> None:
        self.capacity = max(0, capacity)
        self._store: "OrderedDict[tuple[str, str, int], str]" = OrderedDict()
        self.hits = 0
        self.misses = 0

    def get(self, text: str, target: str, beams: int = 0) -> Optional[str]:
        if self.capacity == 0:
            return None
        key = (text, target, beams)
        if key in self._store:
            self._store.move_to_end(key)
            self.hits += 1
            return self._store[key]
        self.misses += 1
        return None

    def put(self, text: str, target: str, translated: str, beams: int = 0) -> None:
        if self.capacity == 0 or not text:
            return
        key = (text, target, beams)
        self._store[key] = translated
        self._store.move_to_end(key)
        while len(self._store) > self.capacity:
            self._store.popitem(last=False)

    @property
    def hit_rate(self) -> float:
        total = self.hits + self.misses
        return (self.hits / total) if total else 0.0

    def stats(self) -> dict:
        return {
            "size": len(self._store),
            "capacity": self.capacity,
            "hits": self.hits,
            "misses": self.misses,
            "hit_rate": round(self.hit_rate, 3),
        }

    def clear(self) -> None:
        self._store.clear()


class Translator:
    """Routes an utterance through the right backend calls for its script mix."""

    def __init__(self, backend: Optional[TranslatorBackend] = None, config: Optional[MTConfig] = None) -> None:
        self.cfg = config or MTConfig()
        self.backend = backend if backend is not None else build_backend(self.cfg)
        self.cache = TranslationCache(self.cfg.cache_size)
        # Whether a real translation has ever succeeded. A backend that
        # CONSTRUCTS fine can still be unusable - models load lazily, so a
        # gated repo or a missing download only fails at the first forward
        # pass. Without this, /health reports a translator by name while every
        # caption silently comes back untranslated, which looks to the user
        # like the target language was ignored.
        self.warmed = False
        self.warmup_error: Optional[str] = None

    @property
    def description(self) -> str:
        return getattr(self.backend, "description", "unknown")

    @property
    def is_passthrough(self) -> bool:
        return isinstance(self.backend, PassthroughBackend)

    def translate_unit(
        self,
        text: str,
        target: str,
        source_hint: str = "auto",
        num_beams: Optional[int] = None,
    ) -> TranslationResult:
        t0 = time.perf_counter()
        text = normalize_whitespace(text)
        if not text:
            return TranslationResult(text="", route="empty", backend=self.description)

        beams = self.cfg.num_beams if num_beams is None else max(1, num_beams)
        cached = self.cache.get(text, target, beams)
        if cached is not None:
            return TranslationResult(
                text=cached,
                route="cache",
                elapsed_ms=(time.perf_counter() - t0) * 1000.0,
                backend=self.description,
                cached=True,
            )

        plan: TranslationPlan = plan_translation(text, target, source_hint)

        if plan.direction == "passthrough" or self.is_passthrough:
            return TranslationResult(
                text=text,
                route=f"{plan.direction}:{plan.reason}",
                elapsed_ms=(time.perf_counter() - t0) * 1000.0,
                backend=self.description,
            )

        try:
            if plan.direction == "indic_en":
                out = self.backend.translate([text], "hi", "en", beams)[0]
            elif plan.direction == "en_indic":
                out = self.backend.translate([text], "en", "hi", beams)[0]
            elif plan.direction == "per_run":
                out = self._translate_latin_runs(text, beams)
            else:
                out = text
        except RuntimeError as exc:
            # Already turned into one actionable sentence by
            # _explain_load_failure; a traceback adds nothing and repeats it
            # once per utterance.
            logger.error("translation unavailable, emitting source text:\n%s", exc)
            return TranslationResult(
                text=text,
                route="error:unavailable",
                elapsed_ms=(time.perf_counter() - t0) * 1000.0,
                backend=self.description,
            )
        except Exception as exc:
            logger.exception("translation failed, emitting source text: %s", exc)
            return TranslationResult(
                text=text,
                route=f"error:{type(exc).__name__}",
                elapsed_ms=(time.perf_counter() - t0) * 1000.0,
                backend=self.description,
            )

        final = normalize_whitespace(out)
        self.cache.put(text, target, final, beams)
        return TranslationResult(
            text=final,
            route=f"{plan.direction}:{plan.reason}",
            elapsed_ms=(time.perf_counter() - t0) * 1000.0,
            backend=self.description,
        )

    def warmup(self, target: str = "en") -> None:
        """One throwaway pass so the first real caption does not pay lazy init.

        Not cached: the warmup string must not occupy a cache slot or show up
        in hit-rate stats.
        """
        if self.is_passthrough:
            self.warmed = True
            return
        try:
            probe = "यह एक test line है" if target == "en" else "this is a test line"
            plan = plan_translation(probe, target)
            if plan.direction == "indic_en":
                self.backend.translate([probe], "hi", "en")
            elif plan.direction == "en_indic":
                self.backend.translate([probe], "en", "hi")
            elif plan.direction == "per_run":
                self._translate_latin_runs(probe)
            self.warmed = True
            self.warmup_error = None
            logger.info("translator warmup done (%s)", self.description)
        except Exception as exc:
            self.warmed = False
            # One line, not a traceback: this is surfaced in /health and the
            # extension popup, where a stack trace is noise.
            self.warmup_error = str(exc).strip().splitlines()[0] if str(exc).strip() else type(exc).__name__
            logger.warning(
                "translator warmup FAILED: %s\n"
                "  Captions will appear in the SOURCE language only.\n"
                "  Try MT_BACKEND=opus in .env, or MT_BACKEND=none to confirm the\n"
                "  rest of the pipeline works.",
                exc,
            )

    def _translate_latin_runs(self, text: str, num_beams: Optional[int] = None) -> str:
        """Hinglish -> Hindi: translate only the Latin runs, keep the rest.

        Batched into one backend call so a sentence that alternates scripts
        several times still costs a single forward pass.
        """
        runs = script_runs(text)
        targets = [i for i, r in enumerate(runs) if r.script == "latn" and r.has_letters]
        if not targets:
            return text

        # Preserve each run's surrounding whitespace, translate only the core.
        cores, prefixes, suffixes = [], {}, {}
        for i in targets:
            raw = runs[i].text
            stripped = raw.strip()
            lead = raw[: len(raw) - len(raw.lstrip())]
            trail = raw[len(raw.rstrip()):]
            prefixes[i], suffixes[i] = lead, trail
            cores.append(stripped)

        translated = self.backend.translate(cores, "en", "hi", num_beams)

        rebuilt = list(runs)
        for slot, i in enumerate(targets):
            piece = translated[slot] if slot < len(translated) else runs[i].text.strip()
            rebuilt[i] = Run("deva", f"{prefixes[i]}{piece}{suffixes[i]}")
        return join_runs(rebuilt)
