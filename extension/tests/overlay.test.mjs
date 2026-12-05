/**
 * Drives content.js inside jsdom with a fake `chrome`, then asserts the
 * rendered shadow DOM. Tests the block state machine: how finals, partials and
 * translations combine into what the viewer actually reads.
 */
import { JSDOM } from 'jsdom';
import { readFileSync } from 'node:fs';
import assert from 'node:assert/strict';

import { dirname, join } from 'node:path';
import { fileURLToPath } from 'node:url';

const SRC = join(dirname(fileURLToPath(import.meta.url)), '..', 'src', 'content.js');

function harness() {
  const dom = new JSDOM('<!DOCTYPE html><html><body></body></html>', {
    url: 'https://meet.google.com/abc-defg-hij',
    pretendToBeVisual: true,
    // window.eval must run inside the window's scope, not Node's, so the fake
    // `chrome` global and the DOM are both visible to content.js.
    runScripts: 'outside-only',
  });
  const { window } = dom;
  const listeners = [];
  window.chrome = {
    runtime: { onMessage: { addListener: (fn) => listeners.push(fn) } },
  };
  window.eval(readFileSync(SRC, 'utf8'));
  const send = (msg) => listeners.forEach((fn) => fn(msg));
  const shadow = () => window.document.getElementById('bhasha-captions-root').shadowRoot;
  return { window, send, shadow };
}

function show(send, settings = {}) {
  send({ type: 'overlay:show', settings: { showOriginal: true, fontSize: 20, maxLines: 4, target: 'en', ...settings } });
}
const ev = (send, event) => send({ type: 'overlay:event', event });

const results = [];
function test(name, fn) {
  try { fn(); results.push(['PASS', name]); }
  catch (err) { results.push(['FAIL', name, err.message]); }
}

// ---------------------------------------------------------------- tests

test('overlay mounts into a shadow root and starts hidden-then-shown', () => {
  const { send, shadow, window } = harness();
  show(send);
  const host = window.document.getElementById('bhasha-captions-root');
  assert.ok(host, 'host element missing');
  assert.ok(host.shadowRoot, 'must use a shadow root so Meet CSS cannot leak in');
  assert.equal(shadow().querySelector('.panel').hidden, false);
});

test('empty state shows a listening placeholder', () => {
  const { send, shadow } = harness();
  show(send);
  assert.match(shadow().querySelector('.lines').textContent, /Listening/);
});

test('a final renders as pending until its translation arrives', () => {
  const { send, shadow } = harness();
  show(send);
  ev(send, { type: 'final', utt: 1, text: 'कल का deadline slip हो गया है', lang: 'hi' });
  const dst = shadow().querySelector('.dst');
  assert.ok(dst.classList.contains('pending'), 'should be marked provisional');
  assert.match(dst.textContent, /deadline/);
});

test('translation replaces the pending text and keeps the original above', () => {
  const { send, shadow } = harness();
  show(send);
  ev(send, { type: 'final', utt: 1, text: 'कल का deadline slip हो गया है', lang: 'hi' });
  ev(send, { type: 'translation', utts: [1], source_text: 'कल का deadline slip हो गया है',
             text: "yesterday's deadline slipped", target: 'en', route: 'indic_en:code-mixed' });
  const sh = shadow();
  assert.equal(sh.querySelectorAll('.block').length, 1);
  assert.match(sh.querySelector('.dst').textContent, /deadline slipped/);
  assert.ok(!sh.querySelector('.dst').classList.contains('pending'));
  assert.match(sh.querySelector('.src').textContent, /कल का/);
});

test('several finals group into ONE block until the translation closes it', () => {
  const { send, shadow } = harness();
  show(send);
  ev(send, { type: 'final', utt: 1, text: 'कल का deadline', lang: 'hi' });
  ev(send, { type: 'final', utt: 2, text: 'slip हो गया है', lang: 'hi' });
  assert.equal(shadow().querySelectorAll('.block').length, 1,
    'the context buffer groups these, so the overlay must too');
  ev(send, { type: 'translation', utts: [1, 2], source_text: 'कल का deadline slip हो गया है',
             text: 'the deadline slipped', target: 'en' });
  ev(send, { type: 'final', utt: 3, text: 'अगला point', lang: 'hi' });
  assert.equal(shadow().querySelectorAll('.block').length, 2,
    'a final after a translation must open a NEW block');
});

test('partial renders greyed and is cleared by the final', () => {
  const { send, shadow } = harness();
  show(send);
  ev(send, { type: 'partial', utt: 1, text: 'कल का dead', lang: 'hi' });
  assert.ok(shadow().querySelector('.partial'), 'partial needs its own muted style');
  ev(send, { type: 'final', utt: 1, text: 'कल का deadline slip हो गया है', lang: 'hi' });
  assert.equal(shadow().querySelector('.partial'), null, 'stale partial must disappear');
});

test('maxLines caps what is on screen', () => {
  const { send, shadow } = harness();
  show(send, { maxLines: 2 });
  for (let i = 1; i <= 5; i += 1) {
    ev(send, { type: 'final', utt: i, text: `line ${i}` });
    ev(send, { type: 'translation', utts: [i], source_text: `line ${i}`, text: `trans ${i}`, target: 'en' });
  }
  const blocks = shadow().querySelectorAll('.block');
  assert.equal(blocks.length, 2);
  assert.match(blocks[1].textContent, /trans 5/, 'must keep the most recent, not the oldest');
});

test('hiding the original removes the source line but keeps the translation', () => {
  const { send, shadow } = harness();
  show(send, { showOriginal: false });
  ev(send, { type: 'final', utt: 1, text: 'कल का deadline' });
  ev(send, { type: 'translation', utts: [1], source_text: 'कल का deadline', text: 'the deadline', target: 'en' });
  assert.equal(shadow().querySelector('.src'), null);
  assert.match(shadow().querySelector('.dst').textContent, /the deadline/);
});

test('an out-of-order translation attaches to the right earlier block', () => {
  const { send, shadow } = harness();
  show(send);
  ev(send, { type: 'final', utt: 1, text: 'first' });
  ev(send, { type: 'translation', utts: [1], source_text: 'first', text: 'TR-first', target: 'en' });
  ev(send, { type: 'final', utt: 2, text: 'second' });
  // a late translation for utterance 1 must not clobber block 2
  ev(send, { type: 'translation', utts: [1], source_text: 'first', text: 'TR-first-revised', target: 'en' });
  const blocks = shadow().querySelectorAll('.block');
  assert.match(blocks[0].textContent, /TR-first-revised/);
  assert.match(blocks[1].textContent, /second/);
  assert.ok(!blocks[1].textContent.includes('TR-first'));
});

test('HTML in a transcript is escaped, not injected', () => {
  const { send, shadow } = harness();
  show(send);
  const nasty = '<img src=x onerror="window.__pwned=1">';
  ev(send, { type: 'final', utt: 1, text: nasty });
  const sh = shadow();
  assert.equal(sh.querySelector('img'), null, 'transcript text must never become live DOM');
  assert.match(sh.querySelector('.dst').textContent, /onerror/, 'but should still be readable');
});

test('clear button empties the transcript', () => {
  const { send, shadow } = harness();
  show(send);
  ev(send, { type: 'final', utt: 1, text: 'something' });
  shadow().querySelector('[data-act="clear"]').click();
  assert.match(shadow().querySelector('.lines').textContent, /Listening/);
});

test('A+ / A- change the caption font size within bounds', () => {
  const { send, shadow } = harness();
  show(send, { fontSize: 20 });
  const panel = shadow().querySelector('.panel');
  shadow().querySelector('[data-act="bigger"]').click();
  assert.equal(panel.style.fontSize, '22px');
  for (let i = 0; i < 20; i += 1) shadow().querySelector('[data-act="smaller"]').click();
  assert.equal(panel.style.fontSize, '12px', 'must clamp at the minimum');
});

test('original toggle button reflects and flips state', () => {
  const { send, shadow } = harness();
  show(send, { showOriginal: true });
  const btn = shadow().querySelector('[data-act="toggle-original"]');
  assert.ok(btn.classList.contains('on'));
  btn.click();
  assert.ok(!btn.classList.contains('on'));
});

test('close button hides the panel without losing the transcript', () => {
  const { send, shadow } = harness();
  show(send);
  ev(send, { type: 'final', utt: 1, text: 'kept' });
  shadow().querySelector('[data-act="hide"]').click();
  assert.equal(shadow().querySelector('.panel').hidden, true);
  ev(send, { type: 'final', utt: 2, text: 'new text' });
  assert.equal(shadow().querySelector('.panel').hidden, false, 'a new caption re-shows it');
  assert.match(shadow().querySelector('.lines').textContent, /kept/, 'history survived');
});

test('overlay:hide and overlay:settings are honoured', () => {
  const { send, shadow } = harness();
  show(send);
  send({ type: 'overlay:hide' });
  assert.equal(shadow().querySelector('.panel').hidden, true);
  send({ type: 'overlay:settings', settings: { fontSize: 30, showOriginal: false, maxLines: 4 } });
  assert.equal(shadow().querySelector('.panel').style.fontSize, '30px');
});

test('an error event flags the status dot', () => {
  const { send, shadow } = harness();
  show(send);
  ev(send, { type: 'error', msg: 'translation failed' });
  assert.ok(shadow().querySelector('.dot').classList.contains('err'));
});

test('unknown backend events are ignored safely', () => {
  const { send, shadow } = harness();
  show(send);
  for (const t of ['metrics', 'pong', 'drained', 'something-new']) ev(send, { type: t });
  assert.ok(shadow().querySelector('.panel'), 'must not throw or tear down');
});

test('a caption arriving before overlay:show still builds the panel', () => {
  const { send, shadow } = harness();
  ev(send, { type: 'final', utt: 1, text: 'early' });
  assert.match(shadow().querySelector('.lines').textContent, /early/);
});


test('source text is never shown twice while a translation is pending', () => {
  const { send, shadow } = harness();
  show(send, { showOriginal: true });
  ev(send, { type: 'final', utt: 1, text: 'unique-token-xyz' });
  const occurrences = shadow().querySelector('.block').textContent.split('unique-token-xyz').length - 1;
  assert.equal(occurrences, 1, 'the same words must not appear in both src and dst slots');
});

test('a partial with no preceding final is still styled as provisional', () => {
  const { send, shadow } = harness();
  show(send, { showOriginal: true });
  ev(send, { type: 'partial', utt: 1, text: 'half a sent' });
  const span = shadow().querySelector('.partial');
  assert.ok(span, 'the first partial of an utterance needs provisional styling too');
  assert.match(span.textContent, /half a sent/);
});

test('partial appends after an existing final in the same block', () => {
  const { send, shadow } = harness();
  show(send, { showOriginal: true });
  ev(send, { type: 'final', utt: 1, text: 'first part' });
  ev(send, { type: 'partial', utt: 2, text: 'second par' });
  const block = shadow().querySelector('.block').textContent;
  assert.ok(block.indexOf('first part') < block.indexOf('second par'), 'order must be preserved');
  assert.ok(shadow().querySelector('.partial'));
});


// ---------------------------------------------------------------- translated partials

test('a translated partial shows the translation, not the source', () => {
  const { send, shadow } = harness();
  show(send, { showOriginal: false });
  ev(send, { type: 'partial', utt: 1, text: 'कल का dead', translation: "yesterday's dead" });
  const dst = shadow().querySelector('.dst');
  assert.match(dst.textContent, /yesterday/, 'the viewer must read the translation');
  assert.ok(!dst.textContent.includes('कल का'), 'not the untranslated source');
  assert.ok(shadow().querySelector('.partial'), 'and it must be marked provisional');
});

test('a translated partial still shows the source when Original is on', () => {
  const { send, shadow } = harness();
  show(send, { showOriginal: true });
  ev(send, { type: 'partial', utt: 1, text: 'कल का dead', translation: "yesterday's dead" });
  assert.match(shadow().querySelector('.src').textContent, /कल का/);
  assert.match(shadow().querySelector('.dst').textContent, /yesterday/);
});

test('an untranslated partial falls back to showing the source', () => {
  const { send, shadow } = harness();
  show(send, { showOriginal: true });
  ev(send, { type: 'partial', utt: 1, text: 'कल का dead', translation: null });
  assert.match(shadow().querySelector('.dst').textContent, /कल का dead/);
});

test('settled translation replaces the provisional one', () => {
  const { send, shadow } = harness();
  show(send, { showOriginal: false });
  ev(send, { type: 'partial', utt: 1, text: 'कल का dead', translation: "yesterday's dead" });
  ev(send, { type: 'final', utt: 1, text: 'कल का deadline slip हो गया है' });
  ev(send, { type: 'translation', utts: [1], source_text: 'कल का deadline slip हो गया है',
             text: "yesterday's deadline slipped", target: 'en' });
  const dst = shadow().querySelector('.dst');
  assert.match(dst.textContent, /deadline slipped/);
  assert.ok(!dst.classList.contains('pending'), 'settled text is not provisional');
  assert.equal(shadow().querySelector('.partial'), null, 'stale partial must be gone');
});

test('partial translation appends after already-settled text in the block', () => {
  const { send, shadow } = harness();
  show(send, { showOriginal: false });
  ev(send, { type: 'final', utt: 1, text: 'पहला हिस्सा' });
  ev(send, { type: 'partial', utt: 2, text: 'दूसरा', translation: 'second' });
  const text = shadow().querySelector('.dst').textContent;
  assert.ok(text.indexOf('पहला') < text.indexOf('second'), 'order must be preserved');
});

test('clear wipes the provisional translation too', () => {
  const { send, shadow } = harness();
  show(send);
  ev(send, { type: 'partial', utt: 1, text: 'कल का dead', translation: "yesterday's dead" });
  shadow().querySelector('[data-act="clear"]').click();
  assert.match(shadow().querySelector('.lines').textContent, /Listening/);
  assert.equal(shadow().querySelector('.partial'), null);
});

// ---------------------------------------------------------------- report

let failed = 0;
for (const [status, name, msg] of results) {
  console.log(`${status}  ${name}${msg ? `\n        ${msg}` : ''}`);
  if (status === 'FAIL') failed += 1;
}
console.log(`\n${results.length - failed}/${results.length} overlay tests passed`);
process.exit(failed ? 1 : 0);
