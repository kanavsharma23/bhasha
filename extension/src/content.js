/**
 * Caption overlay injected into the Google Meet tab.
 *
 * This script renders and nothing else: no audio, no WebSocket, no pipeline
 * state. That is on purpose. It is the one part of the extension coupled to a
 * page Google controls and reshapes without notice, so the less it knows, the
 * less a Meet front-end change can break. It attaches a single fixed-position
 * host element and never queries Meet's own DOM, so a layout change upstream
 * cannot break injection - at worst the panel sits somewhere less convenient.
 *
 * Everything lives inside a shadow root. Meet ships aggressive global styles
 * and a light-DOM panel would inherit them unpredictably; a shadow root makes
 * the overlay's appearance independent of whatever Google ships next week.
 *
 * Rendering model: a "block" is one translation unit. Finals append to the open
 * block's original text, a partial renders as a greyed tail on it, and the
 * matching translation closes it and opens the next. That mirrors the backend's
 * context buffer, which groups several ASR finals into one translated unit.
 */

const HOST_ID = 'bhasha-captions-root';

const settings = {
  showOriginal: true,
  fontSize: 20,
  maxLines: 4,
  target: 'en',
};

let host = null;
let shadow = null;
let elements = {};
let blocks = [];      // { utts:[], original:'', translation:null }
let openBlock = null;
let partialText = '';
let partialTranslation = '';
let dragState = null;

// ---------------------------------------------------------------- styles

const STYLES = `
  :host { all: initial; }
  * { box-sizing: border-box; }

  .panel {
    position: fixed;
    left: 50%;
    bottom: 104px;
    transform: translateX(-50%);
    width: min(880px, calc(100vw - 48px));
    max-height: 42vh;
    display: flex;
    flex-direction: column;
    z-index: 2147483000;
    font-family: "Noto Sans", "Noto Sans Devanagari", Roboto, system-ui, sans-serif;
    color: #f5f5f5;
    background: rgba(16, 18, 22, 0.86);
    backdrop-filter: blur(14px);
    -webkit-backdrop-filter: blur(14px);
    border: 1px solid rgba(255, 255, 255, 0.12);
    border-radius: 14px;
    box-shadow: 0 12px 40px rgba(0, 0, 0, 0.45);
    overflow: hidden;
  }
  .panel[hidden] { display: none; }

  .bar {
    display: flex;
    align-items: center;
    gap: 10px;
    padding: 7px 10px 7px 12px;
    background: rgba(255, 255, 255, 0.05);
    border-bottom: 1px solid rgba(255, 255, 255, 0.08);
    cursor: grab;
    user-select: none;
    flex: 0 0 auto;
  }
  .bar.dragging { cursor: grabbing; }

  .dot {
    width: 8px; height: 8px; border-radius: 50%;
    background: #35c48b; flex: 0 0 auto;
    box-shadow: 0 0 0 3px rgba(53, 196, 139, 0.18);
  }
  .dot.warn { background: #e8b931; box-shadow: 0 0 0 3px rgba(232, 185, 49, 0.18); }
  .dot.err  { background: #e5484d; box-shadow: 0 0 0 3px rgba(229, 72, 77, 0.18); }

  .title { font-size: 11px; font-weight: 600; letter-spacing: 0.06em;
           text-transform: uppercase; color: rgba(255,255,255,0.62); }
  .spacer { flex: 1 1 auto; }

  .btn {
    appearance: none; border: 1px solid rgba(255,255,255,0.16);
    background: rgba(255,255,255,0.06); color: #e9e9e9;
    border-radius: 7px; padding: 3px 9px;
    font-size: 11px; font-family: inherit; cursor: pointer; line-height: 1.6;
  }
  .btn:hover { background: rgba(255,255,255,0.13); }
  .btn.on { background: rgba(53,196,139,0.2); border-color: rgba(53,196,139,0.45); color: #9ff0cd; }

  .lines { overflow-y: auto; padding: 12px 14px 14px; flex: 1 1 auto; scroll-behavior: smooth; }
  .lines::-webkit-scrollbar { width: 8px; }
  .lines::-webkit-scrollbar-thumb { background: rgba(255,255,255,0.18); border-radius: 4px; }

  .block { margin: 0 0 12px; }
  .block:last-child { margin-bottom: 0; }

  .src {
    font-size: 0.74em;
    line-height: 1.45;
    color: rgba(255,255,255,0.52);
    margin-bottom: 2px;
    word-wrap: break-word;
  }
  .dst {
    font-size: 1em;
    line-height: 1.5;
    font-weight: 500;
    color: #ffffff;
    word-wrap: break-word;
  }
  .dst.pending { color: rgba(255,255,255,0.45); font-style: italic; font-weight: 400; }
  .partial { color: rgba(255,255,255,0.4); }

  .empty {
    font-size: 13px; color: rgba(255,255,255,0.4);
    text-align: center; padding: 18px 8px; line-height: 1.6;
  }
`;

// ---------------------------------------------------------------- build

function build() {
  if (host) return;

  host = document.createElement('div');
  host.id = HOST_ID;
  shadow = host.attachShadow({ mode: 'open' });

  const style = document.createElement('style');
  style.textContent = STYLES;

  const panel = document.createElement('div');
  panel.className = 'panel';
  panel.hidden = true;
  panel.innerHTML = `
    <div class="bar" part="bar">
      <span class="dot"></span>
      <span class="title">BhashaCaptions</span>
      <span class="spacer"></span>
      <button class="btn" data-act="toggle-original" title="Show or hide the original transcript">Original</button>
      <button class="btn" data-act="smaller" title="Smaller text">A-</button>
      <button class="btn" data-act="bigger" title="Larger text">A+</button>
      <button class="btn" data-act="clear" title="Clear the transcript on screen">Clear</button>
      <button class="btn" data-act="hide" title="Hide the overlay (captions keep running)">&times;</button>
    </div>
    <div class="lines"><div class="empty">Listening&hellip;<br>Captions appear here once someone speaks.</div></div>
  `;

  shadow.append(style, panel);
  document.documentElement.appendChild(host);

  elements = {
    panel,
    bar: panel.querySelector('.bar'),
    dot: panel.querySelector('.dot'),
    lines: panel.querySelector('.lines'),
    originalBtn: panel.querySelector('[data-act="toggle-original"]'),
  };

  panel.querySelector('.bar').addEventListener('click', onBarClick);
  elements.bar.addEventListener('pointerdown', onDragStart);
  applySettings();
}

// ---------------------------------------------------------------- controls

function onBarClick(event) {
  const button = event.target.closest('button');
  if (!button) return;
  event.stopPropagation();

  switch (button.dataset.act) {
    case 'toggle-original':
      settings.showOriginal = !settings.showOriginal;
      applySettings();
      render();
      break;
    case 'bigger':
      settings.fontSize = Math.min(34, settings.fontSize + 2);
      applySettings();
      break;
    case 'smaller':
      settings.fontSize = Math.max(12, settings.fontSize - 2);
      applySettings();
      break;
    case 'clear':
      blocks = [];
      openBlock = null;
      partialText = '';
      partialTranslation = '';
      render();
      break;
    case 'hide':
      elements.panel.hidden = true;
      break;
  }
}

function applySettings() {
  if (!elements.panel) return;
  elements.panel.style.fontSize = `${settings.fontSize}px`;
  elements.originalBtn.classList.toggle('on', settings.showOriginal);
}

// Drag by the title bar. Pointer events so it works with touch and pen too.
function onDragStart(event) {
  if (event.target.closest('button')) return;
  const rect = elements.panel.getBoundingClientRect();
  dragState = {
    offsetX: event.clientX - rect.left,
    offsetY: event.clientY - rect.top,
    width: rect.width,
  };
  elements.bar.classList.add('dragging');
  elements.bar.setPointerCapture(event.pointerId);
  elements.bar.addEventListener('pointermove', onDragMove);
  elements.bar.addEventListener('pointerup', onDragEnd, { once: true });
  elements.bar.addEventListener('pointercancel', onDragEnd, { once: true });
}

function onDragMove(event) {
  if (!dragState) return;
  const left = Math.max(8, Math.min(window.innerWidth - dragState.width - 8, event.clientX - dragState.offsetX));
  const top = Math.max(8, Math.min(window.innerHeight - 80, event.clientY - dragState.offsetY));
  Object.assign(elements.panel.style, {
    left: `${left}px`,
    top: `${top}px`,
    bottom: 'auto',
    transform: 'none',
  });
}

function onDragEnd() {
  dragState = null;
  elements.bar.classList.remove('dragging');
  elements.bar.removeEventListener('pointermove', onDragMove);
}

// ---------------------------------------------------------------- rendering

function escapeHtml(text) {
  return String(text).replace(/[&<>"']/g, (ch) => (
    { '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[ch]
  ));
}

function render() {
  if (!elements.lines) return;

  const visible = blocks.slice(-Math.max(1, settings.maxLines));
  if (visible.length === 0 && !partialText) {
    elements.lines.innerHTML =
      '<div class="empty">Listening&hellip;<br>Captions appear here once someone speaks.</div>';
    return;
  }

  const html = visible.map((block) => {
    // The provisional tail belongs to whichever block is still open.
    const isOpen = block === openBlock;
    const tail = isOpen && partialText ? partialText : '';
    const tailTranslation = isOpen && partialTranslation ? partialTranslation : '';

    let sourceHtml = escapeHtml(block.original);
    if (tail) {
      sourceHtml += `${sourceHtml ? ' ' : ''}<span class="partial">${escapeHtml(tail)}</span>`;
    }

    const parts = [];
    if (block.translation) {
      if (settings.showOriginal && sourceHtml) {
        parts.push(`<div class="src">${sourceHtml}</div>`);
      }
      parts.push(`<div class="dst">${escapeHtml(block.translation)}</div>`);
    } else if (tailTranslation) {
      // Translated provisional caption. This is the fast path the viewer
      // actually reads: it lands about a second after someone speaks, instead
      // of the two-to-five seconds a settled translation takes. Shown greyed
      // because it will be replaced.
      if (settings.showOriginal && sourceHtml) {
        parts.push(`<div class="src">${sourceHtml}</div>`);
      }
      const settled = escapeHtml(block.original ? `${block.original} ` : '');
      parts.push(
        `<div class="dst pending">${settled}` +
        `<span class="partial">${escapeHtml(tailTranslation)}</span></div>`
      );
    } else {
      // Nothing translated yet. Render the source once, in the main slot, so
      // the panel is never blank while the MT model runs and never shows the
      // same words twice. The `pending` class marks it as not-yet-translated.
      parts.push(`<div class="dst pending">${sourceHtml || '&hellip;'}</div>`);
    }
    return `<div class="block">${parts.join('')}</div>`;
  }).join('');

  elements.lines.innerHTML = html;
  elements.lines.scrollTop = elements.lines.scrollHeight;
}

function setStatus(kind) {
  if (!elements.dot) return;
  elements.dot.className = `dot${kind ? ` ${kind}` : ''}`;
}

// ---------------------------------------------------------------- events

function ensureOpenBlock() {
  if (!openBlock) {
    openBlock = { utts: [], original: '', translation: null };
    blocks.push(openBlock);
    // Keep memory bounded on a long meeting; the backend keeps the full
    // transcript on disk, so the overlay only needs recent history.
    if (blocks.length > 200) blocks = blocks.slice(-200);
  }
  return openBlock;
}

function handleEvent(event) {
  switch (event.type) {
    case 'ready':
      settings.target = event.target || settings.target;
      setStatus('');
      break;

    case 'partial':
      partialText = event.text || '';
      // A provisional caption is only useful if the viewer can read it, so the
      // backend translates partials too. Fall back to the source text when
      // partial translation is off or the model was too slow.
      partialTranslation = event.translation || '';
      ensureOpenBlock();
      render();
      break;

    case 'final': {
      const block = ensureOpenBlock();
      block.utts.push(event.utt);
      block.original = block.original ? `${block.original} ${event.text}` : event.text;
      partialText = '';
      partialTranslation = '';
      render();
      break;
    }

    case 'translation': {
      // Attach to the block holding these utterances; normally the open one.
      let target = openBlock;
      if (!target || !event.utts.some((u) => target.utts.includes(u))) {
        target = blocks.find((b) => event.utts.some((u) => b.utts.includes(u))) || ensureOpenBlock();
      }
      target.translation = event.text;
      if (!target.original && event.source_text) target.original = event.source_text;
      if (target === openBlock) openBlock = null;   // closed; next final opens a new one
      partialText = '';
      partialTranslation = '';
      render();
      break;
    }

    case 'error':
      setStatus('err');
      break;

    case 'status':
      setStatus('');
      break;

    default:
      break;
  }
}

chrome.runtime.onMessage.addListener((message) => {
  if (!message) return;

  switch (message.type) {
    case 'overlay:show':
      build();
      if (message.settings) Object.assign(settings, message.settings);
      applySettings();
      elements.panel.hidden = false;
      setStatus('');
      render();
      break;

    case 'overlay:hide':
      if (elements.panel) elements.panel.hidden = true;
      break;

    case 'overlay:settings':
      if (message.settings) Object.assign(settings, message.settings);
      applySettings();
      render();
      break;

    case 'overlay:event':
      if (!host) build();
      if (elements.panel) elements.panel.hidden = false;
      handleEvent(message.event || {});
      break;

    default:
      break;
  }
});
