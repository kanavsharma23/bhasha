/**
 * Offscreen document: owns the audio capture, the WebAudio graph and the
 * WebSocket for the whole session.
 *
 * All long-lived state lives here rather than in the service worker, because
 * MV3 terminates idle service workers and any state they hold dies with them.
 * The worker only orchestrates: start, stop, relay.
 *
 * Two AudioContexts run on the same captured stream, deliberately:
 *
 *   playbackCtx  native rate  -> destination   (the user keeps hearing the call)
 *   captureCtx   16 kHz       -> PCM worklet   (what the backend consumes)
 *
 * The playback leg is not optional. Consuming a tab via getUserMedia with
 * `chromeMediaSource: 'tab'` silences the tab for the user, so the stream has
 * to be routed back to a destination or the meeting goes mute. Keeping capture
 * in a separate 16 kHz context means Chrome's own resampler does the rate
 * conversion at full quality, and the user still hears the call at native rate
 * instead of a 16 kHz telephone-grade downmix.
 */

const WORKLET_URL = chrome.runtime.getURL('src/pcm-worklet.js');
const SAMPLE_RATE = 16000;

const state = {
  stream: null,
  playbackCtx: null,
  captureCtx: null,
  worklet: null,
  socket: null,
  tabId: null,
  config: { source: 'auto', target: 'en', hotwords: '', meetingId: null },
  backendUrl: 'ws://127.0.0.1:8765/ws/captions',
  running: false,
  reconnectAttempts: 0,
  reconnectTimer: null,
  bytesSent: 0,
  pendingFrames: [],
  // Peak amplitude of the audio actually being sent, 0.0-1.0. The whole point
  // is to distinguish "no audio arriving" from "audio arriving but silent" -
  // a distinction that cost hours when only byte counts were visible.
  peakLevel: 0,
  recentPeak: 0,
  recentPeakAt: 0,
};

const MAX_RECONNECT_ATTEMPTS = 6;
const MAX_PENDING_FRAMES = 150; // ~10 s of audio held while reconnecting

function report(type, payload = {}) {
  chrome.runtime.sendMessage({ target: 'background', type, ...payload }).catch(() => {});
}

function log(...args) {
  console.log('[bhasha:offscreen]', ...args);
}

// ---------------------------------------------------------------- websocket

function connect() {
  return new Promise((resolve, reject) => {
    let socket;
    try {
      socket = new WebSocket(state.backendUrl);
    } catch (err) {
      reject(err);
      return;
    }
    socket.binaryType = 'arraybuffer';
    let settled = false;

    socket.onopen = () => {
      log('websocket open');
      state.socket = socket;
      state.reconnectAttempts = 0;
      sendConfig();
      flushPending();
      report('status', { state: 'connected' });
      if (!settled) { settled = true; resolve(socket); }
    };

    socket.onmessage = (event) => {
      if (typeof event.data !== 'string') return;
      let msg;
      try { msg = JSON.parse(event.data); } catch { return; }
      // Caption events go straight to the overlay in the meeting tab.
      report('caption', { event: msg, tabId: state.tabId });
    };

    socket.onerror = () => {
      if (!settled) { settled = true; reject(new Error('could not reach the backend')); }
    };

    socket.onclose = (event) => {
      log('websocket closed', event.code);
      if (state.socket === socket) state.socket = null;
      if (!settled) { settled = true; reject(new Error(`backend closed the connection (${event.code})`)); }
      else if (state.running) scheduleReconnect();
    };
  });
}

function scheduleReconnect() {
  if (state.reconnectTimer) return;
  if (state.reconnectAttempts >= MAX_RECONNECT_ATTEMPTS) {
    report('error', { message: 'Lost the backend connection. Is run.sh still running?' });
    stop();
    return;
  }
  // Exponential backoff, capped. Audio keeps buffering in the meantime.
  const delay = Math.min(8000, 400 * 2 ** state.reconnectAttempts);
  state.reconnectAttempts += 1;
  report('status', { state: 'reconnecting', attempt: state.reconnectAttempts });
  state.reconnectTimer = setTimeout(async () => {
    state.reconnectTimer = null;
    if (!state.running) return;
    try { await connect(); } catch { scheduleReconnect(); }
  }, delay);
}

function sendConfig() {
  if (!state.socket || state.socket.readyState !== WebSocket.OPEN) return;
  state.socket.send(JSON.stringify({
    type: 'config',
    source: state.config.source,
    target: state.config.target,
    hotwords: state.config.hotwords || null,
    meeting_id: state.config.meetingId,
  }));
}

function flushPending() {
  if (!state.socket || state.socket.readyState !== WebSocket.OPEN) return;
  while (state.pendingFrames.length > 0) {
    state.socket.send(state.pendingFrames.shift());
  }
}

function trackLevel(buffer) {
  const samples = new Int16Array(buffer);
  let peak = 0;
  // Every 7th sample is plenty to find a peak and keeps this off the hot path.
  for (let i = 0; i < samples.length; i += 7) {
    const v = Math.abs(samples[i]);
    if (v > peak) peak = v;
  }
  const level = peak / 32768;
  state.peakLevel = Math.max(state.peakLevel, level);

  // Rolling 3-second window, so the popup shows what is happening now rather
  // than the loudest thing since the session began.
  const now = Date.now();
  if (now - state.recentPeakAt > 3000) {
    state.recentPeak = level;
    state.recentPeakAt = now;
  } else {
    state.recentPeak = Math.max(state.recentPeak, level);
  }
}

function sendAudio(buffer) {
  if (state.socket && state.socket.readyState === WebSocket.OPEN) {
    state.socket.send(buffer);
    state.bytesSent += buffer.byteLength;
    return;
  }
  // Hold a bounded amount while reconnecting, then drop the oldest. Dropping
  // old audio is right: stale captions are worse than missing ones.
  state.pendingFrames.push(buffer);
  while (state.pendingFrames.length > MAX_PENDING_FRAMES) state.pendingFrames.shift();
}

// ---------------------------------------------------------------- capture

async function startCapture(streamId) {
  state.stream = await navigator.mediaDevices.getUserMedia({
    audio: {
      mandatory: {
        chromeMediaSource: 'tab',
        chromeMediaSourceId: streamId,
      },
    },
    video: false,
  });

  // ONE AudioContext, ONE source node, fanned out to two destinations.
  //
  // This used to be two contexts - one at native rate for playback, one forced
  // to 16 kHz so Chrome would do the resampling - each calling
  // createMediaStreamSource() on the same MediaStream. That is the bug that
  // produced a perfectly steady 1.0x stream of pure silence: in Chrome, two
  // MediaStreamAudioSourceNodes built from the same stream do not both receive
  // samples. Playback won, capture got zeros, and because zeros still arrive at
  // exactly real time every metric looked healthy while VAD never once fired.
  //
  // A single source node fanning out to several destinations is ordinary,
  // well-defined WebAudio. The cost is that the context runs at the hardware
  // rate, so the worklet resamples to 16 kHz itself instead of Chrome doing it -
  // which it is built for, with a box-average anti-alias filter.
  state.captureCtx = new AudioContext();
  if (state.captureCtx.state === 'suspended') await state.captureCtx.resume();

  const source = state.captureCtx.createMediaStreamSource(state.stream);

  // Leg 1: hand the user their audio back. Not optional - consuming a tab via
  // getUserMedia silences it, so without this the meeting goes mute.
  source.connect(state.captureCtx.destination);

  // Leg 2: 16 kHz mono int16 for the recogniser.
  await state.captureCtx.audioWorklet.addModule(WORKLET_URL);
  state.worklet = new AudioWorkletNode(state.captureCtx, 'pcm-downsampler', {
    numberOfInputs: 1,
    numberOfOutputs: 0,
    processorOptions: { targetRate: SAMPLE_RATE, chunkSamples: 1024 },
  });
  state.worklet.port.onmessage = (event) => {
    trackLevel(event.data);
    sendAudio(event.data);
  };

  source.connect(state.worklet);
  state.playbackCtx = null;   // kept for teardown compatibility

  // If the user stops sharing or closes the tab, tear down cleanly.
  for (const track of state.stream.getAudioTracks()) {
    track.addEventListener('ended', () => {
      log('capture track ended');
      stop();
      report('status', { state: 'stopped', reason: 'capture ended' });
    });
  }

  log('capture running at', state.captureCtx.sampleRate, 'Hz');
}

// ---------------------------------------------------------------- lifecycle

async function start({ streamId, tabId, config, backendUrl }) {
  if (state.running) await stop();

  state.tabId = tabId;
  state.config = { ...state.config, ...config };
  if (backendUrl) state.backendUrl = backendUrl;
  state.running = true;
  state.bytesSent = 0;
  state.pendingFrames = [];
  state.peakLevel = 0;
  state.recentPeak = 0;
  state.recentPeakAt = 0;

  // Connect first: a failure here should surface before we hijack the audio.
  await connect();
  try {
    await startCapture(streamId);
  } catch (err) {
    state.running = false;
    teardownAudio();
    if (state.socket) { state.socket.close(); state.socket = null; }
    throw err;
  }
  report('status', { state: 'running' });
}

function teardownAudio() {
  if (state.worklet) {
    try { state.worklet.port.postMessage('close'); } catch {}
    try { state.worklet.disconnect(); } catch {}
    state.worklet = null;
  }
  for (const key of ['captureCtx', 'playbackCtx']) {
    const ctx = state[key];
    if (ctx) { try { ctx.close(); } catch {} state[key] = null; }
  }
  if (state.stream) {
    for (const track of state.stream.getTracks()) { try { track.stop(); } catch {} }
    state.stream = null;
  }
}

async function stop() {
  state.running = false;
  if (state.reconnectTimer) { clearTimeout(state.reconnectTimer); state.reconnectTimer = null; }

  // Ask the backend to finish what it is holding before we disconnect, so the
  // last sentence of the meeting still reaches the overlay.
  if (state.socket && state.socket.readyState === WebSocket.OPEN) {
    try {
      state.socket.send(JSON.stringify({ type: 'drain', timeout_ms: 4000 }));
      await new Promise((resolve) => {
        const timer = setTimeout(resolve, 4500);
        const onMessage = (event) => {
          if (typeof event.data !== 'string') return;
          try {
            if (JSON.parse(event.data).type === 'drained') {
              clearTimeout(timer);
              state.socket.removeEventListener('message', onMessage);
              resolve();
            }
          } catch {}
        };
        state.socket.addEventListener('message', onMessage);
      });
    } catch {}
  }

  teardownAudio();
  if (state.socket) { try { state.socket.close(1000); } catch {} state.socket = null; }
  report('status', { state: 'stopped' });
}

function reconfigure(config) {
  state.config = { ...state.config, ...config };
  sendConfig();
}

function sendControl(frame) {
  if (state.socket && state.socket.readyState === WebSocket.OPEN) {
    state.socket.send(JSON.stringify(frame));
  }
}

// ---------------------------------------------------------------- messaging

chrome.runtime.onMessage.addListener((message, _sender, sendResponse) => {
  if (!message || message.target !== 'offscreen') return undefined;

  (async () => {
    try {
      switch (message.type) {
        case 'start':
          await start(message);
          sendResponse({ ok: true });
          break;
        case 'stop':
          await stop();
          sendResponse({ ok: true });
          break;
        case 'reconfigure':
          reconfigure(message.config || {});
          sendResponse({ ok: true });
          break;
        case 'flush':
          sendControl({ type: 'flush' });
          sendResponse({ ok: true });
          break;
        case 'stats':
          sendControl({ type: 'stats' });
          sendResponse({ ok: true });
          break;
        case 'state':
          sendResponse({
            ok: true,
            running: state.running,
            connected: !!state.socket && state.socket.readyState === WebSocket.OPEN,
            tabId: state.tabId,
            config: state.config,
            bytesSent: state.bytesSent,
            captureRate: state.captureCtx ? state.captureCtx.sampleRate : null,
            peakLevel: state.peakLevel,
            recentPeak: state.recentPeak,
          });
          break;
        default:
          sendResponse({ ok: false, error: `unknown message ${message.type}` });
      }
    } catch (err) {
      console.error('[bhasha:offscreen]', err);
      sendResponse({ ok: false, error: err && err.message ? err.message : String(err) });
    }
  })();

  return true; // keep the channel open for the async reply
});
