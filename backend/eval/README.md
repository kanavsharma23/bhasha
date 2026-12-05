# Evaluation harness

Measures ASR and translation backends on **your own** recordings. The model
cards all publish benchmark numbers; none of them was measured on your
microphone, your accent, your room, or the way the people in your meetings
actually mix Hindi and English. This is how you find out what is true for you.

## 1. Record clips

20-40 clips of 5-15 seconds each is enough to separate backends. Record the
kind of speech you actually need captioned - a meeting, not read sentences.
Save as WAV; other rates and channel counts are converted automatically.

Aim for a spread of code-mixing: some near-monolingual Hindi, some heavily
mixed, some mostly English. The harness reports a `code_mix` column per clip,
so you can plot WER against how mixed the audio is. That plot is the most
interesting single result this project can produce.

## 2. Write a manifest

See `manifest.example.jsonl`. One JSON object per line.

**Pick one transcription convention and hold it across every clip.** The usual
choice - Hindi in Devanagari, English words left in Latin - matches what these
models natively produce.

## 3. Run

```bash
cd backend

# compare recognizers
python -m eval.run_eval --manifest clips/manifest.jsonl --asr whisper nemotron srota

# add translation scoring
python -m eval.run_eval --manifest clips/manifest.jsonl \
    --asr whisper nemotron --mt indictrans2

# with domain vocabulary, as you would in a real meeting
python -m eval.run_eval --manifest clips/manifest.jsonl \
    --asr whisper --hotwords "ESP32, rosbridge, Thapar"
```

Outputs `eval_results.csv` (per clip), `eval_results.md` (a table to paste into
a report) and `eval_results.json`.

## 4. Read it honestly

| Metric | What it means |
|---|---|
| **WER** | Strict. Script preserved. "Did it produce my reference's exact convention?" |
| **WER-SA** | Script-agnostic. Devanagari and Latin collapsed to a shared consonant skeleton, so `deadline` and `डेडलाइन` stop counting as an error. Lenient by construction - a lower bound. |
| **CER** | Character error rate. Less sensitive to tokenization. |
| **chrF** | Translation quality. Character n-gram F-score; better than BLEU for morphologically rich languages and needs no Hindi tokenizer. |
| **RTF** | Realtime factor, audio seconds per wall second. Below 1.0 cannot caption live whatever its WER. |

**Report WER and WER-SA together.** The gap between them is the finding:

* **Small gap** - the model and your reference agree on convention. The WER is a
  real recognition number.
* **Large gap** - the model heard the words correctly but wrote them in a
  different script convention than you did. That is a labelling decision, not a
  model weakness, and reporting only the strict WER would misrepresent it.

Three things worth stating in any write-up that uses these numbers:

1. **Sample size.** 30 clips gives you a noisy estimate. Say so.
2. **Your own voice is not a population.** If every clip is you and two
   friends, the result is about you and two friends.
3. **RTF here is per-clip, measured offline.** The live pipeline adds VAD wait,
   context buffering and translation on top; `/metrics` during a real call is
   the number that describes the live experience.
