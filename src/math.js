// Tiny linear-algebra helpers for the toy transformer.
// Everything is deterministic (seeded) so the same input always gives the same picture.

export function mulberry32(a) {
  return function () {
    a |= 0;
    a = (a + 0x6d2b79f5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

export function hashString(s) {
  let h = 2166136261;
  for (const c of s) {
    h ^= c.codePointAt(0);
    h = Math.imul(h, 16777619);
  }
  return h >>> 0;
}

function gaussian(rng) {
  let u = 0;
  while (u === 0) u = rng();
  const v = rng();
  return Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * v);
}

export function randVec(n, seed, scale = 1) {
  const r = mulberry32(seed);
  return Array.from({ length: n }, () => gaussian(r) * scale);
}

export function randMatrix(rows, cols, seed, scale = 1) {
  const r = mulberry32(seed);
  return Array.from({ length: rows }, () =>
    Array.from({ length: cols }, () => gaussian(r) * scale)
  );
}

export const dot = (a, b) => a.reduce((s, x, i) => s + x * b[i], 0);
export const matVec = (M, v) => M.map((row) => dot(row, v));
export const add = (a, b) => a.map((x, i) => x + b[i]);
export const relu = (v) => v.map((x) => Math.max(0, x));

// Softmax with temperature. T <= 0 means greedy: all probability on the top score.
// -Infinity entries (masked) get probability 0.
export function softmax(logits, T = 1) {
  if (T <= 0) {
    let bi = 0;
    logits.forEach((x, i) => {
      if (x > logits[bi]) bi = i;
    });
    return logits.map((_, i) => (i === bi ? 1 : 0));
  }
  const s = logits.map((x) => x / T);
  const m = Math.max(...s);
  const e = s.map((x) => (x === -Infinity ? 0 : Math.exp(x - m)));
  const z = e.reduce((a, b) => a + b, 0);
  return e.map((x) => x / z);
}

// RoPE: rotate each pair of numbers (2i, 2i+1) by an angle that grows with position.
// Low pairs spin fast, high pairs spin slowly. (Real models use a far larger base.)
export const ROPE_BASE = 100;
export const ropeFreq = (i, d) => Math.pow(ROPE_BASE, (-2 * i) / d);

export function rope(v, pos) {
  const d = v.length;
  const out = v.slice();
  for (let i = 0; i < d / 2; i++) {
    const th = pos * ropeFreq(i, d);
    const c = Math.cos(th);
    const s = Math.sin(th);
    const x = v[2 * i];
    const y = v[2 * i + 1];
    out[2 * i] = x * c - y * s;
    out[2 * i + 1] = x * s + y * c;
  }
  return out;
}

export function sampleIndex(probs, rng = Math.random) {
  const r = rng();
  let acc = 0;
  for (let i = 0; i < probs.length; i++) {
    acc += probs[i];
    if (r < acc) return i;
  }
  return probs.length - 1;
}
