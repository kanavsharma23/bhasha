# BhashaCaptions

Live translated captions inside a real Google Meet call. Hindi, English, and
Hinglish (code-mixed Hindi-English), recognised and translated **entirely on
your own machine** — no cloud API, no subscription, no bot joining the meeting
as a visible participant.

Captions only. Text in, text out — no synthesised speech.

```
Google Meet tab
   │  tab audio (what the other participants are saying)
   ▼
Chrome extension (Manifest V3)
   ├── offscreen document ── WebAudio ──► 16 kHz mono PCM ──┐
   │                      └─► playback (you still hear the call)
   └── content script ◄── translated captions ◄────────────┐│
                                                           ││
                                        WebSocket (localhost)
                                                           ││
   ┌───────────────────────────────────────────────────────┘▼
   │ FastAPI backend (your machine)
   │
   │   Silero VAD ──► Nemotron / Whisper ──► context buffer ──► IndicTrans2
   │   (is anyone     (speech to text,       (group into        (hi ⇄ en)
   │    speaking?)     code-mixed)            sentences)
   └──────────────────────────────────────────────────────────────────
```

---

# Part 1 — Quick start

Six steps. Expect 20–40 minutes the first time, most of it waiting on
downloads.

### Step 1 — Check you have the prerequisites

| | |
|---|---|
| **Python** | 3.11 or 3.12 (3.13 works) |
| **Chrome** | 116 or newer |
| **GPU** | NVIDIA with 6 GB+ VRAM recommended. CPU works — see [CPU-only](#cpu-only) |
| **Disk** | ~2 GB with Nemotron, ~4 GB with Whisper |
| **Internet** | One-time model download only. Fully offline afterwards. |

No Hugging Face token. No account anywhere.

### Step 2 — Create the environment and install PyTorch

```bash
cd backend
python -m venv .venv

# Windows:        .venv\Scripts\activate
# macOS / Linux:  source .venv/bin/activate
```

**Install PyTorch first, on its own.** This is the step people get wrong: the
default PyPI wheel is CPU-only, and installing it by accident gives you a
pipeline that silently runs slower than real time.

```bash
# NVIDIA GPU (CUDA 12.x) — what you want
pip install torch --index-url https://download.pytorch.org/whl/cu124

# CPU only
pip install torch --index-url https://download.pytorch.org/whl/cpu

# Apple Silicon
pip install torch
```

Verify before moving on:

```bash
python -c "import torch; print('CUDA:', torch.cuda.is_available())"
```

If that prints `False` on a machine with an NVIDIA card, your torch install is
CPU-only. Reinstall with the CUDA index URL.

### Step 3 — Install the rest

```bash
pip install -r requirements.txt
```

Then create your config file:

```bash
cp .env.example .env          # macOS / Linux
copy .env.example .env        # Windows cmd
```

> **Don't chain these with `&&`.** On Windows `cp` doesn't exist, and if the
> install fails the copy never runs — leaving you with no `.env` and no clue
> that it's missing. Run them as two separate commands.

Everything in `requirements.txt` installs from a prebuilt wheel on every
platform. **Nothing in it needs a C++ compiler.** If you hit a compiler error
here, see [Windows notes](#windows-notes) below.

### Step 4 — Prove the pipeline works before downloading any models

```bash
python -m app.selftest --asr stub --mt none
```

This runs synthetic audio through the real VAD, segmenter, queues, translation
router and event path using canned text. It should end with
**`PASS - the backend pipeline works end to end.`**

Do this now. It takes two seconds, needs no models, and if it fails you know
the problem is your install rather than anything to do with Chrome or
Hugging Face.

### Step 5 — Start the backend

```bash
./run.sh          # macOS / Linux
run.bat           # Windows
```

(`run.bat` creates `.env` for you if you skipped that, then starts uvicorn.)

**The first run downloads model weights and takes several minutes.** Watch the
log. When it's ready you'll see a line like:

```
ready: asr=nemotron:nemotron-3.5-asr-streaming-0.6b@... on cuda/bfloat16 | mt=indictrans2-dist-200M (cuda) | vad=SileroVAD | profile=balanced
warmup complete in 2.3s
```

Confirm at <http://127.0.0.1:8765/health> — it should return `"ok": true`.

> Leave this terminal running. It **is** the captioning engine; the extension
> is just a microphone and a screen for it.

### Step 6 — Load the extension

1. Open `chrome://extensions`
2. Turn on **Developer mode** (top right)
3. Click **Load unpacked**
4. Select the `extension/` folder

No build step. No npm, no bundler — plain JavaScript, loads as-is. Pin it to
your toolbar.

---

# Part 2 — Using it in a meeting

1. **Join your Meet call** in Chrome. Use the web client at `meet.google.com`;
   the Meet *desktop app* cannot be captured by an extension.
2. Check the **backend terminal is still running**.
3. Click the **BhashaCaptions** icon. The pill at the top should read
   `backend up`.
4. Fill in the three fields:

   **They are speaking**

   | Option | When |
   |---|---|
   | **Hinglish (Hindi + English mixed)** | **Default for Indian meetings.** Recognises Hindi in Devanagari and keeps English words as English. |
   | Hindi | Call is almost entirely Hindi. |
   | English | Call is entirely English. |
   | Auto-detect | Lets the model guess per utterance. Fine for single-language calls, **weakest on mixed speech**. |

   **Show captions in** — `English` or `Hindi`. What you read.

   **Names & jargon in this meeting** — comma-separated: attendee names,
   project names, technical terms. Recognition errors cluster heavily on proper
   nouns, so this is the highest-value field in the popup. Takes ten seconds
   and visibly improves output.

5. Click **Start captions**.
6. The panel appears at the bottom of the Meet tab. Drag it by the title bar.
   `A+`/`A-` resize. `Original` toggles the source transcript above the
   translation. `×` hides the panel while captioning keeps running.

**You keep hearing the meeting normally the whole time.** Nothing is muted and
nobody else can tell the extension is running.

Click **Stop captions** when done.

### Reading the captions

**Grey italic text is provisional** — the recogniser's best guess while someone
is still talking, already translated so you can read it. It lands roughly a
second after they speak and will change. When they pause it settles into the
final transcript and the confirmed translation.

Every session is saved to `backend/transcripts/<meeting-id>.jsonl`, one JSON
object per line with timestamps and per-stage timings.

---

# Part 3 — Latency

**Roughly 1–1.5 seconds** to a readable translated caption with the defaults;
the settled version follows. Where it goes:

| Stage | Typical | Governed by |
|---|---|---|
| Waiting for a pause | 450 ms | `VAD_MIN_SILENCE_MS` |
| Recognition | 80–300 ms (Nemotron) / 300–1000 ms (Whisper) | `ASR_BACKEND` |
| Context buffering | 0–1400 ms | `BUF_MAX_WAIT_MS` |
| Translation | 100–400 ms, or ~0 on a cache hit | `MT_BACKEND` |

Four things make this much faster than a naive build, and all four are on by
default:

1. **Partials are translated.** The grey caption is readable, not just
   transcribed. This is the biggest single change in how fast it *feels* — an
   untranslated provisional caption means waiting for the settled one anyway.
2. **Nemotron over Whisper.** A 0.6B RNN-T decode instead of autoregressive
   beam search.
3. **Translation cache.** Meeting speech repeats constantly; repeats cost a
   dict lookup instead of a forward pass.
4. **Warmup at startup.** The first caption isn't 10× slower than the rest.

### Changing the trade-off

One knob, in `.env`:

```ini
LATENCY_PROFILE=fast       # snappier, more mid-sentence cuts
LATENCY_PROFILE=balanced   # default
LATENCY_PROFILE=quality    # best wording, laggier
```

Any explicit setting overrides the profile, so you can start from a preset and
change one value. The startup log prints exactly what the profile applied.

---

# Part 4 — Choosing a recognizer

```ini
ASR_BACKEND=auto       # prefer nemotron, fall back to whisper
```

| Backend | Params | Hinglish | Speed | Notes |
|---|---|---|---|---|
| **nemotron** | 0.6B | built for code-switching | fastest | Prompt-conditioned per language; follows mid-sentence switches. Needs `transformers>=5.13`. **Recommended.** |
| **whisper** | 809M (turbo) | incidental | medium | Installs anywhere. The safe fallback. |
| **srota** | 0.8B | Hinglish-specialist | medium | Natively writes Hindi in Devanagari, English in Latin. 30 s segment limit, no streaming — best for offline scoring. Needs `requirements-srota.txt`. |
| **stub** | — | — | instant | Canned text, for testing the wiring. |

Whisper is a general multilingual model doing code-mixed speech as a side
effect; published evaluations put the relative WER penalty on code-switched
input at roughly 30–50% versus monolingual. Nemotron and Srota were built for
this, which is why `auto` prefers Nemotron.

**Don't take any of that on faith — measure it on your own audio.** See Part 6.

### CPU-only

Runs, but expect to fall behind a continuous speaker:

```ini
ASR_BACKEND=nemotron       # 0.6B is far more CPU-viable than Whisper turbo
LATENCY_PROFILE=fast
ASR_ENABLE_PARTIALS=false  # partials double the recognition load
MT_BACKEND=opus
```

If Nemotron won't install, use `ASR_BACKEND=whisper` with `ASR_MODEL=small`.
Check `/metrics` during a call: a `realtime_factor` below 1.0 means this is a
post-meeting transcription tool rather than a live captioning one, and the
saved `.jsonl` transcripts are the thing to use.

---

# Part 5 — When something is wrong

**Always start here:**

```bash
python -m app.selftest --asr stub --mt none     # is the pipeline alive?
python -m app.selftest --audio myclip.wav       # does recognition work?
curl http://127.0.0.1:8765/health               # what actually loaded?
curl http://127.0.0.1:8765/metrics              # is it keeping up?
```

The selftest removes Chrome from the picture entirely. **If selftest passes and
the overlay doesn't work, the problem is the extension. If selftest fails, the
problem is the backend.** That single bisection saves most of the time people
lose debugging a two-process system.

| Symptom | Cause and fix |
|---|---|
| Popup says `backend down` | Backend isn't running, or on a different port. Check the terminal; open `/health`. If you changed `PORT`, update **Backend address** in the popup. |
| `reachable but still loading models` | Alive, reading weights. First run takes minutes. Wait. |
| "Open a Google Meet tab first" | You clicked from the wrong tab. The active tab must be the call. |
| Status says Running, no captions | Is anyone talking? Watch the backend log — it prints every utterance. Log moving → overlay problem. Log silent → capture problem. Check the popup says *capturing at 16 kHz*. |
| Meeting audio went silent | Stop and restart captions. Tab capture re-routes audio through WebAudio; if the graph fails to build, playback isn't reconnected. |
| Hindi comes out as romanized nonsense | The model auto-detected English. Set **They are speaking** to **Hinglish** or **Hindi**, not Auto-detect. |
| Translations read as fragments | Context buffer flushing too early. `LATENCY_PROFILE=quality`, or raise `BUF_MAX_WORDS` and `VAD_MIN_SILENCE_MS`. |
| Popup warns "crude energy gate" | torch isn't installed, so speech detection is a volume threshold that triggers on any noise. Install torch. |
| `/metrics` shows non-zero `dropped_utterances` | The machine can't keep up. Smaller model, `ASR_BACKEND=nemotron`, or `LATENCY_PROFILE=fast`. |
| `Microsoft Visual C++ 14.0 or greater is required` | You're installing optional IndicTrans2. See [Windows notes](#windows-notes). Not needed — `MT_BACKEND=auto` handles it. |
| Re-downloading models on every start | It shouldn't. Check `HF_HOME` isn't pointing at a temp folder, and that the cache path in [Where the models live](#model-cache) survives between runs. |
| `UserWarning: ... does not support them` (symlinks) | Benign. Caching works; it just uses ~2× disk. See [Where the models live](#model-cache). |
| `.env` settings seem ignored | Check the file is at `backend/.env`, not `backend/app/.env`. The startup log prints the profile and backends it actually resolved. |
| Log says "falling back to opus-mt" | IndicTransToolkit isn't installed. Expected on Windows; captions still translate. Set `MT_BACKEND=opus` to silence it. |
| Install aborted, nothing got installed | One package failed to build and pip rolled the whole transaction back. `requirements.txt` is now wheel-only, so re-run it. |
| Startup log says "fell back to whisper" | Nemotron couldn't load — usually `transformers<5.13`. Run `pip install -U "transformers>=5.13.0"`. Captions still work meanwhile. |
| Names and jargon transcribed wrong | Fill in the **Names & jargon** box. Note the Nemotron checkpoint ignores it (it logs this once); use `ASR_BACKEND=whisper` if context biasing matters more than speed. |
| First caption slow, rest fine | `WARMUP=false` somewhere. Set it back to `true`. |

---

<a name="model-cache"></a>
## Where the models live

Weights download **once**, to a cache outside the project folder:

| | |
|---|---|
| Windows | `C:\Users\<you>\.cache\huggingface\hub` |
| macOS / Linux | `~/.cache/huggingface/hub` |

Later runs load from there in seconds. Deleting and re-extracting the project
folder does **not** re-download anything. Switching `ASR_BACKEND` downloads that
backend's model once, then caches it too.

### Disk usage

| What | Download | On disk with symlinks | Without symlinks |
|---|---|---|---|
| Nemotron 3.5 ASR 0.6B | 2.55 GB | 2.55 GB | ~5.1 GB |
| opus-mt-hi-en | ~304 MB | ~304 MB | ~608 MB |
| opus-mt-en-hi | ~306 MB | ~306 MB | ~612 MB |
| **Total** | **~3.2 GB** | **~3.2 GB** | **~6.3 GB** |

### `UserWarning: ... your machine does not support them` (symlinks)

On Windows you will see this on first download:

```
UserWarning: `huggingface_hub` cache-system uses symlinks by default to
efficiently store duplicated files but your machine does not support them
```

**Caching still works — nothing re-downloads.** The Hub cache normally keeps one
copy of each file in `blobs/` and symlinks to it from `snapshots/`. Without
symlink permission it copies instead, so every file exists twice and the cache
takes roughly double the space.

To get symlinks and halve the disk usage, either enable **Developer Mode**
(Settings → System → For developers) or run the shell as Administrator, then
delete the cache folder and let it download once more. Entirely optional.

To silence just the warning:

```ini
HF_HUB_DISABLE_SYMLINKS_WARNING=1
```

### Moving the cache off C:

If your system drive is tight, point the cache somewhere else in `.env`:

```ini
HF_HOME=D:\hf-cache
```

### Faster downloads (optional)

```
Warning: You are sending unauthenticated requests to the HF Hub.
Please set a HF_TOKEN to enable higher rate limits and faster downloads.
```

Every model this project uses is openly licensed and needs **no account**. A
free token only raises your rate limit. If you want it, create one at
<https://huggingface.co/settings/tokens> and add to `.env`:

```ini
HF_TOKEN=hf_xxxxxxxxxxxx
```

---

<a name="windows-notes"></a>
## Windows notes

Everything works on Windows, but three things differ.

### `error: Microsoft Visual C++ 14.0 or greater is required`

If you see this during `pip install`, you are installing **IndicTrans2**, which
is optional and not in `requirements.txt`.

`IndicTransToolkit` publishes wheels for Linux and macOS arm64 only — there is
no Windows wheel and no older pure-Python release — so on Windows pip falls
back to the source archive and tries to compile a Cython extension.

**You do not need it.** The default `MT_BACKEND=auto` falls back to
`opus`, which uses Helsinki-NLP Marian models: plain transformers, a wheel on
every platform, Apache-2.0, and perfectly usable hi↔en. It is weaker on heavily
code-mixed input — so measure the gap on your own clips with
`eval/run_eval.py` before deciding a multi-gigabyte compiler install is worth
it.

If you decide you want IndicTrans2:

1. Install [Microsoft C++ Build Tools](https://visualstudio.microsoft.com/visual-cpp-build-tools/),
   choosing the **Desktop development with C++** workload.
2. `pip install -r requirements-indictrans2.txt`
3. Set `MT_BACKEND=indictrans2` in `.env`

### `.env` and how it is read

`app/config.py` reads `.env` itself, so it works however you start the server —
`run.bat`, `run.sh`, or `uvicorn` directly. Real environment variables take
precedence over the file.

### Use `copy`, not `cp`

And run commands separately rather than chaining with `&&`, so a failure in one
doesn't silently skip the next.

---

# Part 6 — Measuring it

This is the part that turns the project into a result you can defend.

```bash
cd backend
python -m eval.run_eval --manifest clips/manifest.jsonl --asr whisper nemotron srota
```

You record 20–40 clips of real code-mixed speech, write a manifest, and the
harness reports WER, script-agnostic WER, CER, chrF and realtime factor for
every backend on the same audio. Full instructions in
[`backend/eval/README.md`](backend/eval/README.md).

One methodological point that matters more than the rest. WER assumes a single
correct spelling, and code-mixed speech has none: "deadline" in a Hindi
sentence can legitimately be written `deadline` or `डेडलाइन`, and scoring one
against the other produces a substitution error that reflects a **convention
mismatch, not a recognition failure**. So the harness reports two numbers —
strict WER and a script-agnostic WER that collapses both scripts to a shared
consonant skeleton. **Report both.** A large gap between them means the model
heard correctly but wrote in a different convention than your reference, which
is a labelling finding rather than a model weakness, and reporting only the
strict number would misrepresent it.

---

# Part 7 — Running the tests

```bash
cd backend    && python -m pytest -q              # 110 tests
cd extension  && npm install && npm test          # 27 tests (jsdom)
```

The backend tests stub the models, so they run in under a second with no
downloads and no GPU. They cover the WebSocket protocol, VAD segmentation,
context-buffer flush rules, Hinglish script routing, translation dispatch and
caching, bounded queues, and the eval metrics. The extension tests drive
`content.js` in jsdom and assert the rendered shadow DOM.

---

# Part 8 — Project layout

```
backend/
  app/
    main.py              FastAPI app, model singletons, /health, /metrics
    config.py            every knob + LATENCY_PROFILE presets
    schemas.py           wire contracts (Pydantic), shared by both sides
    selftest.py          run audio through the pipeline without Chrome
    pipeline/
      asr/
        base.py          ASRResult + the backend interface
        nemotron_backend.py
        whisper_backend.py
        srota_backend.py
        stub_backend.py
        __init__.py      build_asr() factory with the auto-fallback chain
      vad.py             Silero VAD + utterance segmentation state machine
      normalize.py       script analysis, Hinglish detection, MT routing
      buffer.py          context buffer: groups fragments into sentences
      translate.py       IndicTrans2 / opus-mt / passthrough + LRU cache
      session.py         per-connection orchestration, ordered bounded queues
  run.sh / run.bat       launchers (bash / Windows)
  requirements.txt       wheel-only; no compiler needed
  requirements-indictrans2.txt   optional: IndicTrans2 (needs MSVC on Windows)
  requirements-srota.txt         optional: Srota Hinglish ASR
  eval/
    run_eval.py          WER / WER-SA / CER / chrF / RTF across backends
    normalize_text.py    Hinglish-aware scoring normalization
    README.md            how to record clips and read the numbers
  tests/                 110 tests, no models required

extension/
  manifest.json          MV3
  src/
    background.js        service worker: orchestration only
    offscreen.js         audio capture, WebAudio graph, WebSocket
    pcm-worklet.js       float32 → 16 kHz mono int16
    content.js           caption overlay (shadow DOM)
    popup.html/.js/.css  controls
  tests/                 27 jsdom tests
```

---

# Part 9 — Known limits

- **Google Meet web client only.** The desktop app can't be captured by an
  extension. Zoom's web client would need its own content script.
- **Tab audio is one mixed stream.** Every remote participant arrives blended
  together, so captions aren't attributed to a speaker. Separating them needs
  diarization, which isn't in this build.
- **Your own microphone is not captured.** Tab audio is what the *others* say.
- **Hindi and English only.** Adding a language means a locale in
  `nemotron_backend.py`, a FLORES code in `translate.py`, and a popup option.
- **Captions are assistive, not a record.** Don't treat the transcript as an
  authoritative minute.
- **Not true streaming ASR yet.** Nemotron supports cache-aware chunked
  streaming that would remove the VAD pause-wait entirely and push
  time-to-first-caption under a second. This build uses it in utterance mode
  because that fits the existing architecture without restructuring it. It is
  the obvious next step.
- **The inference timeout can't cancel a running thread.** It unblocks the
  queue so one wedged call doesn't stall every later caption, but the thread
  runs to completion in the background.

# Part 10 — Privacy

Audio never leaves your machine. The backend binds to `127.0.0.1` and makes no
outbound calls at runtime. Weights are fetched once at setup and can be
pre-downloaded elsewhere if you need the runtime fully air-gapped.

The extension's active state is visible in the meeting tab by design — it does
not run invisibly. Use the same disclosure norms you would for recording a
meeting: tell the other participants.
