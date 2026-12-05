/**
 * Popup: settings and the start/stop control.
 *
 * Deliberately thin. It reads and writes `chrome.storage.local`, asks the
 * service worker to start or stop, and polls `/health` so the user is told the
 * backend is down *before* they click start rather than after.
 */

const els = {
  pill: document.getElementById('backend-pill'),
  source: document.getElementById('source'),
  sourceHint: document.getElementById('source-hint'),
  target: document.getElementById('target'),
  toggle: document.getElementById('toggle'),
  status: document.getElementById('status'),
  showOriginal: document.getElementById('show-original'),
  fontSize: document.getElementById('font-size'),
  fontSizeOut: document.getElementById('font-size-out'),
  maxLines: document.getElementById('max-lines'),
  maxLinesOut: document.getElementById('max-lines-out'),
  hotwords: document.getElementById('hotwords'),
  backendUrl: document.getElementById('backend-url'),
  backendDetail: document.getElementById('backend-detail'),
};

const SOURCE_HINTS = {
  auto: 'Lets Whisper pick per utterance. Fine for single-language meetings, weakest on mixed speech.',
  hinglish: 'Recommended for Indian meetings. Recognises Hindi in Devanagari and keeps English words as-is.',
  hi: 'Pins recognition to Hindi. Use when the call is almost entirely Hindi.',
  en: 'Pins recognition to English.',
};

let running = false;
let busy = false;

function ask(message) {
  return chrome.runtime.sendMessage({ target: 'serviceworker', ...message });
}

function setStatus(text, kind = '') {
  els.status.textContent = text;
  els.status.className = `status${kind ? ` ${kind}` : ''}`;
}

function renderToggle() {
  els.toggle.textContent = running ? 'Stop captions' : 'Start captions';
  els.toggle.classList.toggle('running', running);
  els.toggle.disabled = busy;
}

function renderSourceHint() {
  els.sourceHint.textContent = SOURCE_HINTS[els.source.value] || '';
}

// ---------------------------------------------------------------- settings

async function loadState() {
  const state = await ask({ type: 'state' });
  if (!state || !state.ok) return;

  const { settings, session } = state;
  els.source.value = settings.source;
  els.target.value = settings.target;
  els.showOriginal.checked = settings.showOriginal;
  els.fontSize.value = settings.fontSize;
  els.fontSizeOut.value = `${settings.fontSize}px`;
  els.maxLines.value = settings.maxLines;
  els.maxLinesOut.value = settings.maxLines;
  els.hotwords.value = settings.hotwords || '';
  els.backendUrl.value = settings.backendUrl;

  running = !!(session && session.running);
  renderToggle();
  renderSourceHint();

  if (running && state.offscreen) {
    renderCaptureStatus(state.offscreen);
    startLevelPolling();
  } else if (running) {
    setStatus('Running.', 'good');
  }
}

async function saveSettings() {
  const settings = {
    source: els.source.value,
    target: els.target.value,
    showOriginal: els.showOriginal.checked,
    fontSize: Number(els.fontSize.value),
    maxLines: Number(els.maxLines.value),
    hotwords: els.hotwords.value.trim(),
    backendUrl: els.backendUrl.value.trim(),
  };
  await ask({ type: 'reconfigure', settings });
}

// ---------------------------------------------------------------- health

async function checkBackend() {
  els.pill.className = 'pill checking';
  els.pill.textContent = 'checking backend…';

  const result = await ask({ type: 'health' });
  if (result && result.ok && result.body) {
    const body = result.body;
    els.pill.className = 'pill ok';
    els.pill.textContent = 'backend up';
    const lines = [
      `asr   ${body.asr || '?'} (${body.asr_device || '?'})`,
      `mt    ${body.translator || '?'}`,
      `vad   ${body.vad || '?'}`,
    ];
    els.backendDetail.textContent = lines.join('\n');

    if (body.translator_ok === false) {
      // The backend names a translator but no translation has ever succeeded -
      // models load lazily, so a gated repo or a failed download only shows up
      // at the first forward pass. Say so here, because on screen it just looks
      // like the target language was ignored.
      const why = body.translator_error ? ` (${body.translator_error})` : '';
      setStatus(
        `Translation model failed to load${why} - captions will stay in the source language. ` +
        'Check the backend console.',
        'err',
      );
    } else if (body.vad === 'StubVAD') {
      setStatus('Silero VAD did not load, so speech detection is a crude energy gate. Install torch.', 'warn');
    } else if (body.translator && body.translator.includes('passthrough')) {
      setStatus('No translation model loaded - captions will stay in the source language.', 'warn');
    }
    return true;
  }

  els.pill.className = 'pill down';
  els.pill.textContent = 'backend down';
  els.backendDetail.textContent =
    (result && result.status === 503)
      ? 'Reachable but still loading models. Give it a minute on first run.'
      : 'No response. Start it with ./run.sh in the backend folder.';
  return false;
}

// ---------------------------------------------------------------- actions

async function onToggle() {
  busy = true;
  renderToggle();

  try {
    if (running) {
      await ask({ type: 'stop' });
      running = false;
      setStatus('Stopped.');
    } else {
      const [tab] = await chrome.tabs.query({ active: true, currentWindow: true });
      if (!tab) {
        setStatus('No active tab found.', 'err');
        return;
      }
      if (!tab.url || !tab.url.startsWith('https://meet.google.com/')) {
        setStatus('Open your Google Meet tab and run this from there.', 'err');
        return;
      }

      await saveSettings();
      const result = await ask({ type: 'start', tabId: tab.id });
      if (result && result.ok) {
        running = true;
        setStatus('Running. Captions will appear in the meeting tab.', 'good');
      } else {
        setStatus((result && result.error) || 'Could not start captions.', 'err');
      }
    }
  } catch (err) {
    setStatus(err && err.message ? err.message : String(err), 'err');
  } finally {
    busy = false;
    renderToggle();
  }
}

// ---------------------------------------------------------------- wiring

els.toggle.addEventListener('click', onToggle);

for (const el of [els.source, els.target, els.showOriginal, els.hotwords]) {
  el.addEventListener('change', saveSettings);
}
els.source.addEventListener('change', renderSourceHint);

els.fontSize.addEventListener('input', () => {
  els.fontSizeOut.value = `${els.fontSize.value}px`;
  saveSettings();
});
els.maxLines.addEventListener('input', () => {
  els.maxLinesOut.value = els.maxLines.value;
  saveSettings();
});
els.backendUrl.addEventListener('change', async () => {
  await saveSettings();
  await checkBackend();
});

function renderCaptureStatus(info) {
  const mb = (info.bytesSent / 1048576).toFixed(1);
  const peak = info.recentPeak || 0;

  // Byte counts alone cannot tell you whether the audio is silent - a muted
  // tab streams zeros at a perfectly healthy rate. The level is what actually
  // answers "is it hearing anything".
  if (peak < 0.002) {
    setStatus(
      `Running, but hearing SILENCE (level ${peak.toFixed(3)}). ` +
      `${mb} MB sent. Is anyone else speaking in the call? Your own mic is not captured.`,
      'warn',
    );
    return;
  }

  const bars = '\u2588'.repeat(Math.max(1, Math.min(10, Math.round(peak * 20))));
  setStatus(`Running - hearing audio ${bars} (peak ${peak.toFixed(2)}), ${mb} MB sent.`, 'good');
}

let levelTimer = null;

function startLevelPolling() {
  if (levelTimer) return;
  levelTimer = setInterval(async () => {
    try {
      const state = await ask({ type: 'state' });
      if (state && state.ok && state.offscreen && state.session && state.session.running) {
        renderCaptureStatus(state.offscreen);
      } else {
        clearInterval(levelTimer);
        levelTimer = null;
      }
    } catch {
      clearInterval(levelTimer);
      levelTimer = null;
    }
  }, 1000);
}

window.addEventListener('unload', () => {
  if (levelTimer) clearInterval(levelTimer);
});

// Live status relayed from the offscreen document while the popup is open.
chrome.runtime.onMessage.addListener((message) => {
  if (!message || message.target !== 'popup') return;
  if (message.type === 'status') {
    if (message.state === 'reconnecting') {
      setStatus(`Backend connection dropped - retrying (attempt ${message.attempt}).`, 'warn');
    } else if (message.state === 'running' || message.state === 'connected') {
      running = true;
      renderToggle();
      setStatus('Running.', 'good');
    } else if (message.state === 'stopped') {
      running = false;
      renderToggle();
      setStatus(message.reason ? `Stopped: ${message.reason}` : 'Stopped.');
    }
  } else if (message.type === 'error') {
    setStatus(message.message, 'err');
  }
});

(async () => {
  await loadState();
  await checkBackend();
})();
