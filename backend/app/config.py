"""Central configuration. Every knob is env-overridable so you can tune
latency vs accuracy without touching code.
"""
from __future__ import annotations

import logging
import os
from dataclasses import dataclass, field, asdict
from pathlib import Path

logger = logging.getLogger(__name__)


def _load_env_file() -> None:
    """Read .env into the process environment before any setting is resolved.

    This has to happen at import time, before the dataclass defaults below run,
    because they read ``os.environ`` eagerly.

    Why it exists: ``run.sh`` sources .env itself, which quietly hid the fact
    that nothing in Python ever loaded it. On Windows, where people start
    uvicorn directly, every single .env setting was therefore ignored - you
    could set MT_BACKEND=opus, see no error, and still watch it try to load
    IndicTrans2. python-dotenv was already a declared dependency and simply
    never called.
    """
    env_path = Path(__file__).resolve().parent.parent / ".env"
    if not env_path.exists():
        return
    try:
        from dotenv import load_dotenv
        load_dotenv(env_path, override=False)
        return
    except ImportError:
        pass

    # Minimal fallback parser so a missing python-dotenv does not silently
    # discard the user's configuration.
    try:
        for raw in env_path.read_text(encoding="utf-8").splitlines():
            line = raw.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, _, value = line.partition("=")
            key, value = key.strip(), value.strip().strip('"').strip("'")
            # Real environment variables outrank the file.
            os.environ.setdefault(key, value)
    except Exception:
        logger.warning("could not read %s; continuing with defaults", env_path)


_load_env_file()


def _env(key: str, default: str) -> str:
    return os.environ.get(key, default)


def _env_int(key: str, default: int) -> int:
    try:
        return int(os.environ.get(key, default))
    except (TypeError, ValueError):
        return default


def _env_float(key: str, default: float) -> float:
    try:
        return float(os.environ.get(key, default))
    except (TypeError, ValueError):
        return default


def _env_bool(key: str, default: bool) -> bool:
    raw = os.environ.get(key)
    if raw is None:
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


# Audio contract with the extension. Do not change one side without the other.
SAMPLE_RATE = 16_000
SAMPLE_WIDTH = 2          # int16
CHANNELS = 1
VAD_FRAME_SAMPLES = 512   # silero requires exactly 512 @ 16 kHz
VAD_FRAME_BYTES = VAD_FRAME_SAMPLES * SAMPLE_WIDTH


@dataclass
class VADConfig:
    threshold: float = field(default_factory=lambda: _env_float("VAD_THRESHOLD", 0.5))
    # Hysteresis: once speaking, only drop below this to count as silence.
    neg_threshold: float = field(default_factory=lambda: _env_float("VAD_NEG_THRESHOLD", 0.35))
    # How much trailing silence closes an utterance. Lower = snappier captions,
    # more mid-sentence cuts. 500-700 ms is the sweet spot for meeting speech.
    min_silence_ms: int = field(default_factory=lambda: _env_int("VAD_MIN_SILENCE_MS", 600))
    # Audio kept before speech onset so the first phoneme is not clipped.
    pre_roll_ms: int = field(default_factory=lambda: _env_int("VAD_PRE_ROLL_MS", 300))
    # Ignore blips this short (door slams, keyboard, "mm").
    min_speech_ms: int = field(default_factory=lambda: _env_int("VAD_MIN_SPEECH_MS", 250))
    # Hard cap: a monologue is force-cut here so captions never stall.
    max_utterance_ms: int = field(default_factory=lambda: _env_int("VAD_MAX_UTTERANCE_MS", 12_000))


@dataclass
class ASRConfig:
    # Which recognizer to use.
    #   auto      - prefer nemotron, fall back to whisper (recommended)
    #   nemotron  - nvidia/nemotron-3.5-asr-streaming-0.6b, needs transformers>=5.13
    #   whisper   - faster-whisper, the safe fallback
    #   srota     - Hinglish-specialised Qwen3-ASR fine-tune, batch/eval use
    #   stub      - scripted text, for tests and wiring checks
    backend: str = field(default_factory=lambda: _env("ASR_BACKEND", "auto"))

    # --- nemotron ---
    # 0.6B cache-aware FastConformer-RNNT. Prompt-conditioned per language, so
    # it follows mid-sentence Hindi/English switches instead of committing to
    # one language per chunk the way Whisper does.
    nemotron_model: str = field(
        default_factory=lambda: _env("ASR_NEMOTRON_MODEL", "nvidia/nemotron-3.5-asr-streaming-0.6b")
    )
    # Lookahead tokens; the processor turns this into its streaming latency.
    # Smaller = lower latency, slightly worse accuracy. 6 is NVIDIA's example.
    nemotron_lookahead: int = field(default_factory=lambda: _env_int("ASR_NEMOTRON_LOOKAHEAD", 6))

    # --- whisper ---
    # large-v3-turbo is the right default on a 6 GB+ GPU. On CPU use "small".
    model: str = field(default_factory=lambda: _env("ASR_MODEL", "large-v3-turbo"))
    beam_size_final: int = field(default_factory=lambda: _env_int("ASR_BEAM_FINAL", 5))
    beam_size_partial: int = field(default_factory=lambda: _env_int("ASR_BEAM_PARTIAL", 1))
    # Whisper hallucinates badly on silence when this is on; keep it off for
    # streaming and use the rolling context prompt below instead.
    condition_on_previous_text: bool = field(
        default_factory=lambda: _env_bool("ASR_CONDITION_ON_PREV", False)
    )

    # --- srota ---
    srota_model: str = field(default_factory=lambda: _env("ASR_SROTA_MODEL", "Surajgameramp/srota"))

    # --- shared ---
    device: str = field(default_factory=lambda: _env("ASR_DEVICE", "auto"))
    compute_type: str = field(default_factory=lambda: _env("ASR_COMPUTE_TYPE", "auto"))
    # Emit a provisional caption this often while someone is still talking.
    partial_interval_ms: int = field(default_factory=lambda: _env_int("ASR_PARTIAL_INTERVAL_MS", 500))
    enable_partials: bool = field(default_factory=lambda: _env_bool("ASR_ENABLE_PARTIALS", True))
    # Drop segments the model itself is unsure about (hallucination guard).
    max_no_speech_prob: float = field(default_factory=lambda: _env_float("ASR_MAX_NO_SPEECH_PROB", 0.6))
    min_avg_logprob: float = field(default_factory=lambda: _env_float("ASR_MIN_AVG_LOGPROB", -1.0))
    num_workers: int = field(default_factory=lambda: _env_int("ASR_NUM_WORKERS", 1))

    # Domain vocabulary: names, jargon, product names. Proper nouns are where
    # recognition errors concentrate, and every backend here accepts some form
    # of context biasing, so one comma-separated list feeds all of them.
    hotwords: str = field(default_factory=lambda: _env("ASR_HOTWORDS", ""))
    # Feed the previous final transcript back as context for the next
    # utterance, capped so the model cannot start parroting it. This buys
    # cross-sentence context without the runaway loop that Whisper's own
    # condition_on_previous_text causes.
    context_prompt_chars: int = field(default_factory=lambda: _env_int("ASR_CONTEXT_PROMPT_CHARS", 200))
    # Cap on generated tokens per utterance. Without an explicit value the
    # model picks a generic default that varies per call, which spams warnings
    # and silently truncates long utterances at an arbitrary point. 256 tokens
    # is far more than a VAD-bounded utterance ever needs.
    max_new_tokens: int = field(default_factory=lambda: _env_int("ASR_MAX_NEW_TOKENS", 256))
    # Abandon a recognition pass that exceeds this. Protects against a wedged
    # model call blocking the whole caption queue.
    timeout_s: float = field(default_factory=lambda: _env_float("ASR_TIMEOUT_S", 30.0))


@dataclass
class MTConfig:
    # auto | indictrans2 | nllb | opus | none
    #   auto        - try indictrans2, fall back to opus, then passthrough
    #   indictrans2 - best Hindi quality, but IndicTransToolkit publishes no
    #                 Windows wheels, so Windows must compile it (needs MSVC)
    #   opus        - Helsinki-NLP Marian models; pure transformers, installs
    #                 everywhere, weaker on code-mixed input
    #   none        - passthrough; captions stay in the source language
    backend: str = field(default_factory=lambda: _env("MT_BACKEND", "auto"))
    indic_en_model: str = field(
        default_factory=lambda: _env("MT_INDIC_EN", "ai4bharat/indictrans2-indic-en-dist-200M")
    )
    en_indic_model: str = field(
        default_factory=lambda: _env("MT_EN_INDIC", "ai4bharat/indictrans2-en-indic-dist-200M")
    )
    # Ungated fallback when IndicTrans2 access has not been granted. CC-BY-NC:
    # coursework and research yes, commercial use no, which is why ``auto``
    # never picks it on its own.
    nllb_model: str = field(default_factory=lambda: _env("MT_NLLB", "facebook/nllb-200-distilled-600M"))
    opus_hi_en_model: str = field(default_factory=lambda: _env("MT_OPUS_HI_EN", "Helsinki-NLP/opus-mt-hi-en"))
    opus_en_hi_model: str = field(default_factory=lambda: _env("MT_OPUS_EN_HI", "Helsinki-NLP/opus-mt-en-hi"))
    device: str = field(default_factory=lambda: _env("MT_DEVICE", "auto"))
    max_new_tokens: int = field(default_factory=lambda: _env_int("MT_MAX_NEW_TOKENS", 256))
    # Beam search on the SETTLED caption. Greedy decoding is where a merely
    # weak translation becomes a wrong one: the model commits to a bad first
    # token and then has to justify it, which is how कैंसिल ends up as
    # "Cleopralate". Four beams costs roughly 60-150 ms on a GPU and buys back
    # most of the gap. Partials stay greedy - see partial_num_beams.
    num_beams: int = field(default_factory=lambda: _env_int("MT_NUM_BEAMS", 4))
    # Meeting speech repeats constantly - "haan", "theek hai", "okay", "next
    # slide". Caching translations turns those into a dict lookup instead of a
    # forward pass, which removes the MT stage from the latency path entirely
    # for a meaningful share of utterances.
    cache_size: int = field(default_factory=lambda: _env_int("MT_CACHE_SIZE", 512))
    # Translate provisional captions too. Without this the grey in-progress
    # text stays in the source language, which is useless to someone who does
    # not read it - they wait the full settle time to understand anything.
    translate_partials: bool = field(default_factory=lambda: _env_bool("MT_TRANSLATE_PARTIALS", True))
    # Greedy decoding for partials; they are provisional and will be replaced
    # within a second or so by a beam-searched final, so spending the search on
    # them delays every caption to improve text nobody finishes reading.
    partial_num_beams: int = field(default_factory=lambda: _env_int("MT_PARTIAL_NUM_BEAMS", 1))
    timeout_s: float = field(default_factory=lambda: _env_float("MT_TIMEOUT_S", 20.0))


@dataclass
class BufferConfig:
    """Context buffer: groups ASR finals into translatable units.

    Translating every ASR chunk on its own produces fragmented nonsense because
    sentence boundaries and referents straddle chunks. Grouping costs latency,
    so these three rules race each other and whichever fires first wins.
    """
    max_words: int = field(default_factory=lambda: _env_int("BUF_MAX_WORDS", 14))
    max_wait_ms: int = field(default_factory=lambda: _env_int("BUF_MAX_WAIT_MS", 2_000))
    flush_on_sentence_end: bool = field(default_factory=lambda: _env_bool("BUF_FLUSH_ON_SENTENCE", True))


@dataclass
class ServerConfig:
    host: str = field(default_factory=lambda: _env("HOST", "127.0.0.1"))
    port: int = field(default_factory=lambda: _env_int("PORT", 8765))
    # Chrome extension origins are chrome-extension://<id>; allow all by default
    # because the server only ever listens on loopback.
    allow_origins: str = field(default_factory=lambda: _env("ALLOW_ORIGINS", "*"))
    log_level: str = field(default_factory=lambda: _env("LOG_LEVEL", "INFO"))
    # Threadpool size for blocking inference. 2 keeps a partial and a final able
    # to overlap without thrashing one GPU.
    inference_workers: int = field(default_factory=lambda: _env_int("INFERENCE_WORKERS", 2))
    transcript_dir: str = field(default_factory=lambda: _env("TRANSCRIPT_DIR", "./transcripts"))
    save_transcripts: bool = field(default_factory=lambda: _env_bool("SAVE_TRANSCRIPTS", True))
    # Queue caps. Unbounded queues turn a slow GPU into unbounded memory growth
    # and captions that fall minutes behind; past the cap the OLDEST pending
    # work is dropped, because a stale caption is worse than a missing one.
    max_pending_utterances: int = field(default_factory=lambda: _env_int("MAX_PENDING_UTTERANCES", 12))
    max_pending_translations: int = field(default_factory=lambda: _env_int("MAX_PENDING_TRANSLATIONS", 12))
    # Push silence through both models at startup so the first real utterance
    # does not pay lazy-init cost - otherwise the first caption of a demo can
    # take 10 s while everything after it takes 300 ms.
    warmup: bool = field(default_factory=lambda: _env_bool("WARMUP", True))


# Coherent latency/accuracy presets. Hand-tuning eight interacting knobs is
# how people end up with a pipeline that is both slow and inaccurate, so one
# choice sets the whole bundle. Any explicit env var still wins over the
# profile, so you can start from a preset and override one value.
LATENCY_PROFILES: dict[str, dict[str, object]] = {
    # Captions as fast as this design can produce them. Sentences get cut at
    # breath pauses more often and translations see less context.
    "fast": {
        "vad.min_silence_ms": 300,
        "vad.max_utterance_ms": 8_000,
        "asr.partial_interval_ms": 350,
        "asr.beam_size_final": 1,
        "buffer.max_words": 8,
        "buffer.max_wait_ms": 900,
        "mt.num_beams": 1,
    },
    # The default. Captions land about a second behind natural speech.
    "balanced": {
        "vad.min_silence_ms": 450,
        "vad.max_utterance_ms": 12_000,
        "asr.partial_interval_ms": 500,
        "asr.beam_size_final": 5,
        # Wider than it looks like it should be, deliberately. A translator
        # handed "ऐसे सिर्फ नॉर्मल एक छोटा" has no sentence to translate and
        # will produce something arbitrary; handed the clause it came from, it
        # produces English. Fragmentation hurts output quality more than the
        # extra 200 ms hurts perceived speed.
        "buffer.max_words": 16,
        "buffer.max_wait_ms": 1_600,
        "mt.num_beams": 4,
    },
    # Best wording, noticeably laggier. Use for recorded material or when you
    # care about the saved transcript more than the live overlay.
    "quality": {
        "vad.min_silence_ms": 700,
        "vad.max_utterance_ms": 20_000,
        "asr.partial_interval_ms": 800,
        "asr.beam_size_final": 5,
        "buffer.max_words": 24,
        "buffer.max_wait_ms": 2_500,
        "mt.num_beams": 5,
    },
}


@dataclass
class Settings:
    vad: VADConfig = field(default_factory=VADConfig)
    asr: ASRConfig = field(default_factory=ASRConfig)
    mt: MTConfig = field(default_factory=MTConfig)
    buffer: BufferConfig = field(default_factory=BufferConfig)
    server: ServerConfig = field(default_factory=ServerConfig)

    # Which preset to start from. Explicit env vars always override it.
    profile: str = field(default_factory=lambda: _env("LATENCY_PROFILE", "balanced"))

    def __post_init__(self) -> None:
        self.apply_profile(self.profile)

    def apply_profile(self, name: str) -> list[str]:
        """Apply a latency preset, skipping anything the user set explicitly.

        Returns the list of fields actually changed, so startup can log exactly
        what the profile did rather than leaving it a mystery.
        """
        preset = LATENCY_PROFILES.get((name or "").lower())
        if not preset:
            return []

        changed: list[str] = []
        for path, value in preset.items():
            section_name, _, field_name = path.partition(".")
            section = getattr(self, section_name, None)
            if section is None or not hasattr(section, field_name):
                continue
            # An explicit env var is a deliberate choice and outranks the preset.
            env_key = _PROFILE_ENV_KEYS.get(path)
            if env_key and env_key in os.environ:
                continue
            if getattr(section, field_name) != value:
                setattr(section, field_name, value)
                changed.append(f"{path}={value}")
        self.profile = (name or "").lower()
        return changed

    def as_dict(self) -> dict:
        data = asdict(self)
        data["profile"] = self.profile
        return data


# Maps a profile key to the env var that overrides it, so an explicit setting
# is never silently clobbered by a preset.
_PROFILE_ENV_KEYS = {
    "vad.min_silence_ms": "VAD_MIN_SILENCE_MS",
    "vad.max_utterance_ms": "VAD_MAX_UTTERANCE_MS",
    "asr.partial_interval_ms": "ASR_PARTIAL_INTERVAL_MS",
    "asr.beam_size_final": "ASR_BEAM_FINAL",
    "buffer.max_words": "BUF_MAX_WORDS",
    "buffer.max_wait_ms": "BUF_MAX_WAIT_MS",
    "mt.num_beams": "MT_NUM_BEAMS",
}


settings = Settings()
