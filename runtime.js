// Dialogue Forge runtime. Pairs with model.onnx and model.meta.json.
// npm i onnxruntime-web   (or onnxruntime-node)
import * as ort from 'onnxruntime-web';

function makeCore() {
  const MULT = { w: 1, b: 1, c: 0.45 };
  const CTX_W = 0.25;
  function fnv(s) {
    let h = 0x811c9dc5;
    for (let i = 0; i < s.length; i++) { h ^= s.charCodeAt(i); h = Math.imul(h, 0x01000193); }
    return h >>> 0;
  }
  function tokens(text) {
    return String(text || '').toLowerCase().normalize('NFKD')
      .replace(/[̀-ͯ]/g, '')
      .replace(/['’]/g, '')
      .replace(/(.)\1{2,}/g, '$1$1')
      .replace(/(\p{Extended_Pictographic})/gu, ' $1 ')
      .split(/[^\p{L}\p{N}\p{Extended_Pictographic}]+/u)
      .filter(Boolean);
  }
  function counts(text, D) {
    const m = new Map();
    const add = (k, w) => { const i = fnv(k) % D; m.set(i, (m.get(i) || 0) + w); };
    const t = tokens(text);
    for (let i = 0; i < t.length; i++) {
      add('w|' + t[i], MULT.w);
      if (i + 1 < t.length) add('b|' + t[i] + ' ' + t[i + 1], MULT.b);
      const p = '<' + t[i] + '>';
      if (p.length >= 5) for (let j = 0; j + 3 <= p.length; j++) add('c|' + p.slice(j, j + 3), MULT.c);
    }
    return { m, n: t.length };
  }
  function weigh(m, idf) {
    const keys = Array.from(m.keys()).sort((a, b) => a - b);
    const val = new Float32Array(keys.length);
    let s = 0;
    for (let k = 0; k < keys.length; k++) { const v = Math.log1p(m.get(keys[k])) * idf[keys[k]]; val[k] = v; s += v * v; }
    s = Math.sqrt(s) || 1;
    for (let k = 0; k < val.length; k++) val[k] /= s;
    return { idx: Int32Array.from(keys), val };
  }
  function merge(a, b, w) {
    const m = new Map();
    for (let k = 0; k < a.idx.length; k++) m.set(a.idx[k], a.val[k]);
    for (let k = 0; k < b.idx.length; k++) m.set(b.idx[k], (m.get(b.idx[k]) || 0) + w * b.val[k]);
    const keys = Array.from(m.keys()).sort((x, y) => x - y);
    const val = new Float32Array(keys.length);
    let s = 0;
    for (let k = 0; k < keys.length; k++) { const v = m.get(keys[k]); val[k] = v; s += v * v; }
    s = Math.sqrt(s) || 1;
    for (let k = 0; k < val.length; k++) val[k] /= s;
    return { idx: Int32Array.from(keys), val };
  }
  function vectorize(text, ctx, D, idf) {
    const q = weigh(counts(text, D).m, idf);
    if (!ctx || !q.idx.length) return q;
    return merge(q, weigh(counts(ctx, D).m, idf), CTX_W);
  }
  return { MULT, CTX_W, fnv, tokens, counts, weigh, merge, vectorize };
}

const core = makeCore();

export async function loadModel(onnxUrl, metaUrl) {
  const meta = await (await fetch(metaUrl)).json();
  const session = await ort.InferenceSession.create(onnxUrl);
  return { meta, session, idf: Float32Array.from(meta.idf) };
}

export async function reply(model, text, prevBot = "") {
  const { meta, session, idf } = model;
  const short = core.tokens(text).length <= 4;
  const v = core.vectorize(text, short ? prevBot : "", meta.D, idf);
  const x = new Float32Array(meta.D);
  for (let k = 0; k < v.idx.length; k++) x[v.idx[k]] = v.val[k];
  const out = await session.run({ features: new ort.Tensor("float32", x, [1, meta.D]) });
  const scores = out.top_scores.data, ids = out.top_indices.data;
  if (!scores.length || scores[0] < meta.threshold) return { fallback: true, text: meta.fallbacks[Math.floor(Math.random() * meta.fallbacks.length)] };
  const pool = [];
  for (let i = 0; i < scores.length; i++) if (scores[i] >= scores[0] - 0.04) pool.push(Number(ids[i]));
  const row = meta.rows[pool[Math.floor(Math.random() * pool.length)]];
  return { fallback: false, text: row.a, score: scores[0], matched: row.q, domain: row.dom };
}
