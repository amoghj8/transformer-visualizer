import './style.css';
import { inject } from '@vercel/analytics';
import { Tiktoken } from 'js-tiktoken/lite';
import cl100k_base from 'js-tiktoken/ranks/cl100k_base';
import * as M from './math.js';

inject();

const enc = new Tiktoken(cl100k_base);

// ---------- toy model ----------
const D = 8; // vector size (Qwen3 4B uses 2,560)
const MAX_TOKENS = 14;
const SCORE_SCALE = 2; // sharpen the toy attention so patterns are visible
const Wq = M.randMatrix(D, D, 11, 1 / Math.sqrt(D));
const Wk = M.randMatrix(D, D, 22, 1 / Math.sqrt(D));
const Wv = M.randMatrix(D, D, 33, 1 / Math.sqrt(D));
const embedId = (id) => M.randVec(D, Math.imul(id + 1, 2654435761) >>> 0);
const embedWord = (w) => M.randVec(D, M.hashString(w));

function attention(tokens, { rope, causal }) {
  const xs = tokens.map((t) => embedId(t.id));
  const qRaw = xs.map((x) => M.matVec(Wq, x));
  const kRaw = xs.map((x) => M.matVec(Wk, x));
  const vs = xs.map((x) => M.matVec(Wv, x));
  const qs = rope ? qRaw.map((q, i) => M.rope(q, i)) : qRaw;
  const ks = rope ? kRaw.map((k, i) => M.rope(k, i)) : kRaw;
  const scores = qs.map((q, i) =>
    ks.map((k, j) => (causal && j > i ? -Infinity : (M.dot(q, k) / Math.sqrt(D)) * SCORE_SCALE))
  );
  const weights = scores.map((r) => M.softmax(r));
  const outs = weights.map((w) => vs[0].map((_, d) => w.reduce((s, wj, j) => s + wj * vs[j][d], 0)));
  return { xs, qRaw, qs, ks, vs, scores, weights, outs };
}

// ---------- state ----------
const state = {
  tokens: [],
  rope: true,
  causal: true,
  selected: null,
  kvStep: 1,
  kvTimer: null,
  ffn: { desk: 0.6, bedroom: 0, off: 0.3 },
  residual: 'add',
  T: 0.7,
  gen: { words: ['the'], last: null, done: false },
  genTimer: null,
  hist: null,
};

// ---------- helpers ----------
const $ = (s) => document.querySelector(s);
const $$ = (s) => document.querySelectorAll(s);
const esc = (s) => s.replace(/[&<>"']/g, (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' })[c]);
const show = (t) => esc(t).replace(/ /g, '<span class="sp">␣</span>').replace(/\n/g, '↵');
const fmt = (v, d = 2) => (Math.abs(v) < 0.005 ? 0 : v).toFixed(d);

function heat(v, range = 2) {
  const a = Math.min(1, Math.abs(v) / range) * 0.85;
  return v >= 0 ? `rgba(99,102,241,${a})` : `rgba(249,115,22,${a})`;
}
const vecCells = (v, range = 2) =>
  v.map((x) => `<td class="cell" style="background:${heat(x, range)}" title="${fmt(x)}">${fmt(x, 1)}</td>`).join('');
const hue = (id) => (id * 47) % 360;
const chip = (tok, extra = '') =>
  `<span class="token ${extra}" data-id="${tok.id}" style="background:hsl(${hue(tok.id)} 62% 52%)">${show(tok.text)}</span>`;

function bars(items, { max = 1 } = {}) {
  return (
    '<div class="bars">' +
    items
      .map((it) => {
        const w = max > 0 ? Math.min(100, (Math.abs(it.value) / max) * 100) : 0;
        return `<div class="bar-row ${it.hl ? 'hl' : ''} ${it.dim ? 'dim' : ''}">
          <span class="bar-label">${it.label}</span>
          <span class="bar-track"><span class="bar-fill ${it.value < 0 ? 'neg' : ''} ${it.color || ''}" style="width:${w}%"></span></span>
          <span class="bar-val">${it.text ?? fmt(it.value)}</span></div>`;
      })
      .join('') +
    '</div>'
  );
}

// ---------- input ----------
function setText(text) {
  let ids = enc.encode(text);
  const truncated = ids.length > MAX_TOKENS;
  ids = ids.slice(0, MAX_TOKENS);
  state.tokens = ids.map((id) => ({ id, text: enc.decode([id]) }));
  state.selected = null;
  const note = $('#trunc-note');
  note.hidden = !truncated;
  note.textContent = truncated ? `Only the first ${MAX_TOKENS} tokens are shown so the tables stay readable.` : '';
  const n = Math.max(1, state.tokens.length);
  $('#kv-step').max = n;
  state.kvStep = Math.min(state.kvStep, n) || 1;
  $('#kv-step').value = state.kvStep;
  renderAll();
}

function renderAll() {
  renderTokens();
  renderRope();
  renderAttention();
  renderKV();
}

// ---------- 1. tokens ----------
function renderTokens() {
  const t = state.tokens;
  if (!t.length) {
    $('#tok-chips').innerHTML = '<span class="muted">Type something above.</span>';
    $('#tok-table').innerHTML = '';
    $('#tok-note').innerHTML = '';
    return;
  }
  $('#tok-chips').innerHTML = t.map((x) => chip(x)).join('');
  $('#tok-table').innerHTML = `<table class="heat">
    <thead><tr><th>pos</th><th>token</th><th>ID</th><th colspan="${D}">embedding row: ${D} numbers here, 2,560 in Qwen3 4B, a small open model</th></tr></thead>
    <tbody>${t
      .map(
        (x, i) =>
          `<tr class="row" data-id="${x.id}"><td class="muted">${i}</td><td class="mono">${show(x.text)}</td><td class="mono id">${x.id}</td>${vecCells(embedId(x.id))}</tr>`
      )
      .join('')}</tbody></table>`;
  const counts = {};
  t.forEach((x) => (counts[x.id] = (counts[x.id] || 0) + 1));
  const dups = Object.keys(counts).filter((id) => counts[id] > 1);
  $('#tok-note').innerHTML = dups.length
    ? `${dups.map((id) => `<b class="mono">${show(enc.decode([+id]))}</b> (ID ${id})`).join(', ')} appears more than once. Hover over it: the rows are <b>identical</b>. Same ID, same row.`
    : 'No repeated tokens here. Try <i>the cat sat on the mat</i>: both <b>␣the</b> tokens get exactly the same row. (<b>the</b> at the very start has no leading space, so it is a different token!)';
}

// ---------- 2. RoPE ----------
function dial(angle0, rot) {
  const r = 12;
  const p = (a) => `x2="${(15 + r * Math.cos(a)).toFixed(2)}" y2="${(15 - r * Math.sin(a)).toFixed(2)}"`;
  return `<svg width="30" height="30" viewBox="0 0 30 30"><circle cx="15" cy="15" r="${r + 1}" class="ring"/>
    <line x1="15" y1="15" ${p(angle0)} class="ghost"/><line x1="15" y1="15" ${p(angle0 + rot)} class="hand"/></svg>`;
}

function renderRope() {
  const t = state.tokens;
  const rows = t
    .map((x, i) => {
      const q = M.matVec(Wq, embedId(x.id));
      const after = state.rope ? M.rope(q, i) : q;
      const dials = Array.from({ length: D / 2 }, (_, p) =>
        dial(Math.atan2(q[2 * p + 1], q[2 * p]), state.rope ? i * M.ropeFreq(p, D) : 0)
      ).join('');
      return `<tr class="row" data-id="${x.id}"><td class="muted">${i}</td><td class="mono">${show(x.text)}</td>${vecCells(q)}<td class="dials">${dials}</td>${vecCells(after)}</tr>`;
    })
    .join('');
  $('#rope-table').innerHTML = t.length
    ? `<table class="heat"><thead><tr><th>pos</th><th>token</th><th colspan="${D}">q before</th><th>rotation per pair</th><th colspan="${D}">q after RoPE</th></tr></thead><tbody>${rows}</tbody></table>`
    : '';

  const sentences = ['dog bites man', 'man bites dog', 'dog man bites'];
  const res = sentences.map((s) => {
    const w = s.split(' ');
    const iDog = w.indexOf('dog');
    const iMan = w.indexOf('man');
    let q = M.matVec(Wq, embedWord('dog'));
    let k = M.matVec(Wk, embedWord('man'));
    if (state.rope) {
      q = M.rope(q, iDog);
      k = M.rope(k, iMan);
    }
    return { s, score: (M.dot(q, k) / Math.sqrt(D)) * SCORE_SCALE };
  });
  const same = res.every((r) => Math.abs(r.score - res[0].score) < 1e-9);
  const max = Math.max(...res.map((r) => Math.abs(r.score)), 0.01);
  $('#dog-demo').innerHTML =
    bars(
      res.map((r) => ({ label: `<span class="mono">${r.s}</span>`, value: r.score, color: same ? 'grey' : '' })),
      { max }
    ) +
    `<p class="verdict ${same ? 'bad' : 'good'}">${
      same
        ? 'RoPE off: all three scores are <b>identical</b>. The model sees a bag of words and cannot tell who bit whom.'
        : 'RoPE on: the scores <b>differ</b>, because the rotation depends on how far apart dog and man are. Word order is now visible.'
    }</p>`;
}

// ---------- 3. attention ----------
function renderAttention() {
  const t = state.tokens;
  if (!t.length) {
    $('#attn-matrix').innerHTML = '';
    $('#attn-detail').innerHTML = '';
    return;
  }
  const A = attention(t, state);
  const sel = state.selected ?? t.length - 1;
  const head = `<tr><th class="corner">q ↓ · k →</th>${t.map((x) => `<th class="mono colh">${show(x.text)}</th>`).join('')}</tr>`;
  const body = t
    .map(
      (x, i) =>
        `<tr class="attn-row ${i === sel ? 'sel' : ''}" data-row="${i}"><th class="mono rowh">${show(x.text)}</th>${A.weights[i]
          .map((w, j) =>
            A.scores[i][j] === -Infinity
              ? '<td class="cell masked" title="masked: future token">·</td>'
              : `<td class="cell" style="background:rgba(99,102,241,${(w * 0.9).toFixed(3)});color:${w > 0.5 ? '#fff' : '#1f2937'}" title="weight ${fmt(w)}">${fmt(w)}</td>`
          )
          .join('')}</tr>`
    )
    .join('');
  $('#attn-matrix').innerHTML = `<table class="heat attn">${head}${body}</table>
    <p class="note">Each row adds up to 1. ${state.causal ? 'Grey dots are future tokens, hidden by the causal mask.' : 'Mask off: every token can see the future. A generating model cannot do this, because the future does not exist yet.'}</p>`;

  const w = A.weights[sel];
  $('#attn-detail').innerHTML = `<h3>Token <span class="mono">${show(t[sel].text)}</span> is asking</h3>
    <p class="note">score = q · k / √d → softmax → weight</p>
    ${bars(
      t.map((x, j) => ({
        label: `<span class="mono">${show(x.text)}</span>`,
        value: w[j],
        text: A.scores[sel][j] === -Infinity ? 'masked' : `${fmt(w[j])}`,
        dim: A.scores[sel][j] === -Infinity,
        hl: j === w.indexOf(Math.max(...w)),
      }))
    )}
    <p class="note">New vector = Σ weight × V:</p>
    <table class="heat"><tr>${vecCells(A.outs[sel])}</tr></table>`;
}

// ---------- 4. KV cache ----------
function renderKV() {
  const t = state.tokens;
  if (!t.length) {
    $('#kv-view').innerHTML = '';
    $('#kv-label').textContent = '';
    return;
  }
  const step = Math.min(state.kvStep, t.length);
  const A = attention(t, { rope: state.rope, causal: true });
  $('#kv-label').textContent = `step ${step} of ${t.length}`;
  const cacheRows = (arr) =>
    t
      .slice(0, step)
      .map(
        (x, i) =>
          `<tr class="${i === step - 1 ? 'new' : 'reused'}"><td class="mono">${show(x.text)}</td>${vecCells(arr[i])}<td class="tag">${i === step - 1 ? 'new: computed now' : 'reused from cache'}</td></tr>`
      )
      .join('');
  const withCache = step;
  const without = (step * (step + 1)) / 2;
  const w = A.weights[step - 1].slice(0, step);
  $('#kv-view').innerHTML = `
    <div class="tokens-visual">${t.map((x, i) => chip(x, i < step ? (i === step - 1 ? 'newest' : '') : 'future')).join('')}</div>
    <div class="kv-grid">
      <div><h3>K cache</h3><div class="scroll"><table class="heat">${cacheRows(A.ks)}</table></div></div>
      <div><h3>V cache</h3><div class="scroll"><table class="heat">${cacheRows(A.vs)}</table></div></div>
    </div>
    <div class="kv-grid">
      <div><h3>New token <span class="mono">${show(t[step - 1].text)}</span>: its q looks at the cache</h3>
        ${bars(t.slice(0, step).map((x, j) => ({ label: `<span class="mono">${show(x.text)}</span>`, value: w[j], hl: j === step - 1 })))}</div>
      <div><h3>K/V rows computed so far</h3>
        ${bars(
          [
            { label: 'with cache', value: withCache, text: String(withCache), color: 'green' },
            { label: 'without cache', value: without, text: String(without), color: 'red' },
          ],
          { max: (t.length * (t.length + 1)) / 2 }
        )}
        <p class="note">With the cache: 1 new row per step. Without it: all ${step} rows are recomputed every step.
        For a 1,000-token chat that's 1,000 rows vs 500,500.</p></div>
    </div>`;
}

// ---------- 5. feed-forward ----------
const FEATURES = ['lamp', 'desk', 'bedroom', 'off', 'switchable', '=DESK LAMP', '=BEDROOM LAMP'];
const DETECTORS = ['desk + lamp?', 'bedroom + lamp?', 'is a lamp?', 'capital of France?'];
const W1 = [
  [1, 1, 0, 0, 0, 0, 0],
  [1, 0, 1, 0, 0, 0, 0],
  [1, 0, 0, 0, 0, 0, 0],
  [0, 0, 0, 0, 0, 0, 0],
];
const B1 = [-1.2, -1.2, -0.5, -0.5];
const W2 = [
  [0, 0, 0, 0],
  [0, 0, 0, 0],
  [0, 0, 0, 0],
  [0, 0, 0, 0],
  [0, 0, 1, 0],
  [2, 0, 0, 0],
  [0, 2, 0, 0],
];

function ffn() {
  const { desk, bedroom, off } = state.ffn;
  const x = [1, desk, bedroom, off, 0, 0, 0];
  const pre = M.add(M.matVec(W1, x), B1);
  const h = M.relu(pre);
  const added = M.matVec(W2, h);
  return { x, pre, h, added, out: M.add(x, added) };
}

const featBars = (v, hlFrom) =>
  bars(
    FEATURES.map((f, i) => ({ label: f, value: v[i], hl: hlFrom && hlFrom[i] > 0.001 })),
    { max: 2 }
  );

function renderFFN() {
  for (const [k, id] of [['desk', 'desk'], ['bedroom', 'bed'], ['off', 'off']]) {
    $(`#ffn-${id}`).value = state.ffn[k];
    $(`#ffn-${id}-v`).textContent = state.ffn[k].toFixed(2);
  }
  const F = ffn();
  $('#ffn-view').innerHTML = `
    <div class="flow-box"><h3>① “lamp” going in</h3>${featBars(F.x)}</div>
    <div class="flow-box"><h3>② detectors <span class="op">W1·x + b → ReLU</span></h3>${bars(
      DETECTORS.map((d, i) => ({
        label: d,
        value: F.h[i],
        text: F.pre[i] <= 0 ? `${fmt(F.pre[i])} → 0` : fmt(F.h[i]),
        dim: F.h[i] === 0,
        color: F.h[i] > 0 ? 'green' : '',
      }))
    )}</div>
    <div class="flow-box"><h3>③ what it ADDS <span class="op">W2·h</span></h3>${featBars(F.added, F.added)}</div>`;
  renderResidual();
}

// ---------- 6. residual ----------
function renderResidual() {
  const F = ffn();
  const final = state.residual === 'add' ? F.out : F.added;
  const [, , , off, , dl, bl] = final;
  const name = dl > 0.3 && dl >= bl ? 'Desk lamp' : bl > 0.3 ? 'Bedroom lamp' : null;
  const action = off > 0.15 ? 'off' : null;
  const ok = name && action;
  const problems = [];
  if (!action) problems.push(state.residual === 'replace' ? 'the action <b>“off”</b> was erased, because feed-forward never copied it forward' : 'no action in the sentence (slide <b>off</b> up in step 5)');
  if (!name) problems.push('it can\'t tell <b>which lamp</b>: no desk/bedroom detector fired');
  $('#res-view').innerHTML = `
    <div><h3>Vector after this layer</h3>${featBars(final)}</div>
    <div class="toolcall-box"><h3>Command the assistant can build</h3>
      <pre class="toolcall ${ok ? 'ok' : 'bad'}">control_device(
  name="${name ?? '???'}",
  action="${action ?? '???'}"
)</pre>
      <p class="verdict ${ok ? 'good' : 'bad'}">${ok ? 'Everything is still there: the original words plus the new knowledge.' : 'Broken: ' + problems.join('; and ') + '.'}</p>
    </div>`;
}

// ---------- 7. generation ----------
const BIGRAM = {
  the: { lamp: 2.0, desk: 1.2, light: 0.6, bedroom: 0.4 },
  desk: { lamp: 2.5, light: 0.8 },
  bedroom: { lamp: 1.5, light: 1.4 },
  light: { is: 2.0, turns: 0.6 },
  lamp: { is: 2.2, turns: 1.0 },
  turns: { off: 1.8, on: 1.2 },
  is: { now: 1.6, off: 1.2, on: 1.0 },
  now: { off: 2.0, on: 1.0, dark: 0.5 },
  off: { and: 1.4, '.': 1.0 },
  on: { and: 1.3, '.': 1.1 },
  dark: { '.': 1.5, and: 0.8 },
  and: { the: 2.0, it: 0.6 },
  it: { is: 1.4, turns: 0.8 },
};

function hasLoop(words) {
  for (let n = 3; n <= 8; n++) {
    if (words.length < 2 * n) continue;
    const a = words.slice(-n).join(' ');
    const b = words.slice(-2 * n, -n).join(' ');
    if (a === b) return true;
  }
  return false;
}

function genStep() {
  const g = state.gen;
  if (g.done) return;
  const prev = g.words[g.words.length - 1];
  const table = BIGRAM[prev];
  const cands = Object.keys(table);
  const probs = M.softmax(cands.map((c) => table[c]), state.T);
  const idx = M.sampleIndex(probs);
  g.words.push(cands[idx]);
  g.last = { prev, cands, probs, idx };
  if (cands[idx] === '.' || g.words.length >= 40 || (state.T === 0 && hasLoop(g.words))) g.done = true;
  renderGen();
}

function stopGenTimer() {
  clearInterval(state.genTimer);
  state.genTimer = null;
  $('#gen-auto').textContent = '▶ Auto';
}

function renderGen() {
  const g = state.gen;
  const loop = hasLoop(g.words);
  if (g.done) stopGenTimer();
  const dist = g.last
    ? `<h3>Last step: after <span class="mono">“${g.last.prev}”</span>, the next-token probabilities were</h3>${bars(
        g.last.cands.map((c, i) => ({ label: `<span class="mono">${esc(c)}</span>`, value: g.last.probs[i], hl: i === g.last.idx, text: `${(g.last.probs[i] * 100).toFixed(0)}%` }))
      )}<p class="note">Highlighted = the token that was picked${state.T === 0 ? ' (greedy: always the top one)' : ' (by a weighted dice roll)'}.</p>`
    : '<p class="muted">Press “Next token” to generate.</p>';
  $('#gen-view').innerHTML = `<div class="gen-text">${g.words
    .map((w, i) => `<span class="gword ${i === g.words.length - 1 && g.last ? 'newest' : ''}">${esc(w)}</span>`)
    .join(' ')}</div>
    ${loop ? '<p class="verdict bad">🔁 Loop detected! At temperature 0 it always takes the top word, so it repeats forever. Raise the temperature and reset.</p>' : ''}
    ${g.done && !loop ? '<p class="verdict good">Finished.</p>' : ''}
    ${dist}`;
}

// ---------- 8. sampling ----------
const CANDS = ['off', 'dark', 'on', 'glowing', 'purple', 'banana'];
const LOGITS = [4.0, 1.5, 0.8, 0.3, -1.0, -2.5];

function renderSampling() {
  const p = M.softmax(LOGITS, state.T);
  $('#samp-probs').innerHTML = bars(
    CANDS.map((c, i) => ({ label: `<span class="mono">${c}</span>`, value: p[i], text: `${(p[i] * 100).toFixed(1)}%`, hl: i === 0 })),
    { max: 1 }
  );
  if (state.hist) {
    $('#samp-hist').innerHTML = bars(
      CANDS.map((c, i) => ({ label: `<span class="mono">${c}</span>`, value: state.hist[i], text: String(state.hist[i]), color: 'green' })),
      { max: 100 }
    );
  } else {
    $('#samp-hist').innerHTML = '<p class="muted">Press “Roll 100 times”.</p>';
  }
  const T = state.T;
  $('#samp-note').innerHTML =
    T === 0
      ? '<b>T = 0, greedy:</b> always “off”. Fully predictable, but text generated this way loops (see step 7).'
      : T <= 0.3
      ? `<b>T = ${T.toFixed(2)}:</b> almost always “off”. Good for <b>actions</b> like tool calls, where an assistant must reliably pick “off” and never “purple”. Agents often use about 0.2 here.`
      : T <= 1
      ? `<b>T = ${T.toFixed(2)}:</b> mostly “off” with a little variety. A common default for chatting.`
      : `<b>T = ${T.toFixed(2)}:</b> the dice get wild. “purple” and even “banana” start to show up. This is where hallucination-like nonsense comes from.`;
}

function setTemp(T) {
  state.T = T;
  state.hist = null;
  $$('.temp').forEach((el) => (el.value = T));
  $$('.temp-v').forEach((el) => (el.textContent = T === 0 ? '0 (greedy)' : T.toFixed(2)));
  renderSampling();
}

// ---------- events ----------
let debounce;
$('#input').addEventListener('input', (e) => {
  clearTimeout(debounce);
  debounce = setTimeout(() => setText(e.target.value), 120);
});
$$('[data-preset]').forEach((b) =>
  b.addEventListener('click', () => {
    $('#input').value = b.dataset.preset;
    setText(b.dataset.preset);
  })
);

document.addEventListener('mouseover', (e) => {
  const el = e.target.closest('[data-id]');
  $$('.same').forEach((n) => n.classList.remove('same'));
  if (el) $$(`[data-id="${el.dataset.id}"]`).forEach((n) => n.classList.add('same'));
});

$('#rope-toggle').addEventListener('change', (e) => {
  state.rope = e.target.checked;
  renderAll();
});
$('#causal-toggle').addEventListener('change', (e) => {
  state.causal = e.target.checked;
  renderAttention();
});
$('#attn-matrix').addEventListener('click', (e) => {
  const row = e.target.closest('[data-row]');
  if (!row) return;
  state.selected = +row.dataset.row;
  renderAttention();
});

$('#kv-step').addEventListener('input', (e) => {
  state.kvStep = +e.target.value;
  renderKV();
});
$('#kv-play').addEventListener('click', () => {
  if (state.kvTimer) {
    clearInterval(state.kvTimer);
    state.kvTimer = null;
    $('#kv-play').textContent = '▶ Play';
    return;
  }
  $('#kv-play').textContent = '⏸ Pause';
  if (state.kvStep >= state.tokens.length) state.kvStep = 0;
  const tick = () => {
    state.kvStep = state.kvStep >= state.tokens.length ? 1 : state.kvStep + 1;
    $('#kv-step').value = state.kvStep;
    renderKV();
  };
  tick();
  state.kvTimer = setInterval(tick, 1100);
});

for (const [k, id] of [['desk', 'desk'], ['bedroom', 'bed'], ['off', 'off']]) {
  $(`#ffn-${id}`).addEventListener('input', (e) => {
    state.ffn[k] = +e.target.value;
    renderFFN();
  });
}
$('#ffn-none').addEventListener('click', () => {
  state.ffn = { desk: 0, bedroom: 0, off: 0 };
  renderFFN();
});
$('#ffn-from-text').addEventListener('click', () => {
  const s = $('#input').value.toLowerCase();
  state.ffn = {
    desk: /\bdesk\b/.test(s) ? 0.6 : 0,
    bedroom: /\bbedroom\b/.test(s) ? 0.6 : 0,
    off: /\boff\b/.test(s) ? 0.3 : 0,
  };
  renderFFN();
});
$$('input[name="res"]').forEach((r) =>
  r.addEventListener('change', (e) => {
    state.residual = e.target.value;
    renderResidual();
  })
);

$('#gen-step').addEventListener('click', genStep);
$('#gen-reset').addEventListener('click', () => {
  stopGenTimer();
  state.gen = { words: ['the'], last: null, done: false };
  renderGen();
});
$('#gen-auto').addEventListener('click', () => {
  if (state.genTimer) return stopGenTimer();
  if (state.gen.done) state.gen = { words: ['the'], last: null, done: false };
  $('#gen-auto').textContent = '⏸ Pause';
  genStep();
  state.genTimer = setInterval(genStep, 600);
});

$$('.temp').forEach((el) => el.addEventListener('input', (e) => setTemp(+e.target.value)));
$('#roll').addEventListener('click', () => {
  const p = M.softmax(LOGITS, state.T);
  const h = CANDS.map(() => 0);
  for (let i = 0; i < 100; i++) h[M.sampleIndex(p)]++;
  state.hist = h;
  renderSampling();
});

// highlight the current step in the pipeline nav
const links = [...$$('#pipeline a')];
const obs = new IntersectionObserver(
  (entries) =>
    entries.forEach((en) => {
      if (en.isIntersecting) links.forEach((a) => a.classList.toggle('active', a.getAttribute('href') === `#${en.target.id}`));
    }),
  { rootMargin: '-40% 0px -55% 0px' }
);
$$('section.step').forEach((s) => obs.observe(s));

// ---------- start ----------
setText($('#input').value);
renderFFN();
setTemp(state.T);
renderGen();
