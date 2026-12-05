/**
 * MV3 service worker: orchestration only.
 *
 * It starts and stops capture, creates the offscreen document, and relays
 * caption events to the meeting tab's overlay and to the popup. It holds no
 * session state of consequence, because the worker is terminated whenever
 * Chrome feels like it. The authoritative state lives in the offscreen
 * document; a mirror is kept in `chrome.storage.session` purely so a freshly
 * respawned worker and a newly opened popup can render the right thing.
 */

const OFFSCREEN_PATH = 'src/offscreen.html';
const DEFAULTS = {
  backendUrl: 'ws://127.0.0.1:8765/ws/captions',
  source: 'auto',
  target: 'en',
  showOriginal: true,
  fontSize: 20,
  maxLines: 4,
  hotwords: '',
};

// ---------------------------------------------------------------- settings

async function getSettings() {
  const stored = await chrome.storage.local.get(DEFAULTS);
  return { ...DEFAULTS, ...stored };
}

async function getSession() {
  const { captureState } = await chrome.storage.session.get({ captureState: null });
  return captureState;
}

async function setSession(value) {
  await chrome.storage.session.set({ captureState: value });
}

// ---------------------------------------------------------------- offscreen

async function hasOffscreenDocument() {
  // getContexts is the only reliable check; createDocument throws if one exists.
  if (chrome.runtime.getContexts) {
    const contexts = await chrome.runtime.getContexts({
      contextTypes: ['OFFSCREEN_DOCUMENT'],
      documentUrls: [chrome.runtime.getURL(OFFSCREEN_PATH)],
    });
    return contexts.length > 0;
  }
  return false;
}

let creatingOffscreen = null;

async function ensureOffscreenDocument() {
  if (await hasOffscreenDocument()) return;
  if (creatingOffscreen) { await creatingOffscreen; return; }
  creatingOffscreen = chrome.offscreen.createDocument({
    url: OFFSCREEN_PATH,
    reasons: ['USER_MEDIA', 'AUDIO_PLAYBACK'],
    justification:
      'Capture meeting tab audio, keep it audible, and hold the WebSocket to the local caption backend.',
  });
  try {
    await creatingOffscreen;
  } finally {
    creatingOffscreen = null;
  }
}

function toOffscreen(message) {
  return chrome.runtime.sendMessage({ target: 'offscreen', ...message });
}

// ---------------------------------------------------------------- capture

async function startCapture(tabId) {
  const settings = await getSettings();

  const tab = await chrome.tabs.get(tabId);
  if (!tab || !tab.url || !tab.url.startsWith('https://meet.google.com/')) {
    throw new Error('Open a Google Meet tab first, then start captions.');
  }

  // The stream id must be minted while the user gesture from the popup click is
  // still live, and it is consumed inside the offscreen document.
  const streamId = await chrome.tabCapture.getMediaStreamId({ targetTabId: tabId });

  await ensureOffscreenDocument();

  const meetingId = (tab.url.match(/meet\.google\.com\/([a-z0-9-]+)/i) || [])[1] || null;

  const response = await toOffscreen({
    type: 'start',
    streamId,
    tabId,
    backendUrl: settings.backendUrl,
    config: {
      source: settings.source,
      target: settings.target,
      hotwords: settings.hotwords,
      meetingId,
    },
  });

  if (!response || !response.ok) {
    throw new Error((response && response.error) || 'capture failed to start');
  }

  await setSession({ running: true, tabId, startedAt: Date.now() });
  await chrome.action.setBadgeText({ text: 'ON' });
  await chrome.action.setBadgeBackgroundColor({ color: '#1a7f5a' });

  await sendToOverlay(tabId, {
    type: 'overlay:show',
    settings: {
      showOriginal: settings.showOriginal,
      fontSize: settings.fontSize,
      maxLines: settings.maxLines,
      target: settings.target,
    },
  });
  return { tabId };
}

async function stopCapture() {
  const session = await getSession();
  try {
    await toOffscreen({ type: 'stop' });
  } catch {
    // Offscreen document may already be gone; nothing to stop.
  }
  if (session && session.tabId != null) {
    await sendToOverlay(session.tabId, { type: 'overlay:hide' });
  }
  await setSession(null);
  await chrome.action.setBadgeText({ text: '' });
  if (await hasOffscreenDocument()) {
    try { await chrome.offscreen.closeDocument(); } catch {}
  }
}

// ---------------------------------------------------------------- relaying

async function sendToOverlay(tabId, payload) {
  if (tabId == null) return;
  try {
    await chrome.tabs.sendMessage(tabId, payload);
  } catch {
    // No content script in that tab (navigated away, or not a Meet page).
  }
}

function broadcastToPopup(payload) {
  // Fails harmlessly when the popup is closed, which is most of the time.
  chrome.runtime.sendMessage({ target: 'popup', ...payload }).catch(() => {});
}

chrome.runtime.onMessage.addListener((message, _sender, sendResponse) => {
  if (!message) return undefined;

  // ---- from the offscreen document ----
  if (message.target === 'background') {
    (async () => {
      if (message.type === 'caption') {
        const session = await getSession();
        const tabId = message.tabId ?? (session && session.tabId);
        await sendToOverlay(tabId, { type: 'overlay:event', event: message.event });
        broadcastToPopup({ type: 'caption', event: message.event });
      } else if (message.type === 'status') {
        broadcastToPopup({ type: 'status', ...message });
        if (message.state === 'stopped') {
          await setSession(null);
          await chrome.action.setBadgeText({ text: '' });
        }
      } else if (message.type === 'error') {
        broadcastToPopup({ type: 'error', message: message.message });
        await chrome.action.setBadgeText({ text: '!' });
        await chrome.action.setBadgeBackgroundColor({ color: '#b3261e' });
      }
    })();
    return undefined;
  }

  // ---- from the popup ----
  if (message.target !== 'serviceworker') return undefined;

  (async () => {
    try {
      switch (message.type) {
        case 'start': {
          const result = await startCapture(message.tabId);
          sendResponse({ ok: true, ...result });
          break;
        }
        case 'stop':
          await stopCapture();
          sendResponse({ ok: true });
          break;
        case 'reconfigure': {
          await chrome.storage.local.set(message.settings || {});
          const settings = await getSettings();
          const session = await getSession();
          if (session && session.running) {
            await toOffscreen({
              type: 'reconfigure',
              config: {
                source: settings.source,
                target: settings.target,
                hotwords: settings.hotwords,
              },
            });
            await sendToOverlay(session.tabId, {
              type: 'overlay:settings',
              settings: {
                showOriginal: settings.showOriginal,
                fontSize: settings.fontSize,
                maxLines: settings.maxLines,
                target: settings.target,
              },
            });
          }
          sendResponse({ ok: true, settings });
          break;
        }
        case 'state': {
          const session = await getSession();
          const settings = await getSettings();
          let offscreenState = null;
          if (session && session.running) {
            try { offscreenState = await toOffscreen({ type: 'state' }); } catch {}
          }
          sendResponse({ ok: true, session, settings, offscreen: offscreenState });
          break;
        }
        case 'health': {
          // Probe the backend over HTTP so the popup can say something useful
          // before the user tries to start a capture.
          const settings = await getSettings();
          const httpUrl = settings.backendUrl
            .replace(/^ws:/, 'http:')
            .replace(/^wss:/, 'https:')
            .replace(/\/ws\/captions$/, '/health');
          try {
            const res = await fetch(httpUrl, { cache: 'no-store' });
            sendResponse({ ok: res.ok, status: res.status, body: await res.json() });
          } catch (err) {
            sendResponse({ ok: false, error: 'backend unreachable' });
          }
          break;
        }
        default:
          sendResponse({ ok: false, error: `unknown message ${message.type}` });
      }
    } catch (err) {
      console.error('[bhasha:sw]', err);
      sendResponse({ ok: false, error: err && err.message ? err.message : String(err) });
    }
  })();

  return true;
});

// If the captured tab goes away or navigates off Meet, stop rather than
// streaming silence into the recogniser.
chrome.tabs.onRemoved.addListener(async (tabId) => {
  const session = await getSession();
  if (session && session.tabId === tabId) await stopCapture();
});

chrome.tabs.onUpdated.addListener(async (tabId, changeInfo) => {
  if (!changeInfo.url) return;
  const session = await getSession();
  if (session && session.tabId === tabId && !changeInfo.url.startsWith('https://meet.google.com/')) {
    await stopCapture();
  }
});

chrome.runtime.onStartup.addListener(async () => {
  await setSession(null);
  await chrome.action.setBadgeText({ text: '' });
});
