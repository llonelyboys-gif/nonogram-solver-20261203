// Nonogram solver v5: v4 exact (DP line solver + propagation + probing + DFS)
// for small/medium puzzles, plus two-sided (R,C) Gibbs sampling with slow
// annealing for large puzzles where propagation stalls. Budgets are counted
// in work (line solves / nodes / sweeps), never in wall time, so two runs
// are byte-identical. Plain JS in a .ts file (Node 22).
import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';
const IN = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const OUT = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';
const PRE = new Uint8Array(71 * 71), SUF = new Uint8Array(71 * 71);
const PREF = new Int16Array(72), DIFF = new Int16Array(72);
const WK = { n: 0, cap: 1500000 }; // global line-solve budget

function parse(t) {
  const ls = t.trim().split('\n');
  const [W, H] = ls[0].split(' ').map(Number);
  const clue = (l) => (l.trim() === '0' ? [] : l.trim().split(' ').map(Number));
  return { W, H, rows: ls.slice(1, 1 + H).map(clue), cols: ls.slice(1 + H, 1 + H + W).map(clue) };
}


function hashStr(s) { let h = 2166136261; for (let i = 0; i < s.length; i++) { h ^= s.charCodeAt(i); h = Math.imul(h, 16777619); } return h >>> 0; }
function mulberry32(seed) {
  let a = seed >>> 0;
  return function () {
    a |= 0; a = (a + 0x6D2B79F5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}
// Line solver: cells 0=unknown 1=filled 2=empty. Returns the line with every
// forced cell applied, or null when no placement of `blocks` fits.
function line(n, blocks, cells) {
  WK.n++;
  const k = blocks.length, s = k + 1, size = (n + 1) * s;
  const at = (i, j) => i * s + j;
  PRE.fill(0, 0, size); SUF.fill(0, 0, size);
  PREF[0] = 0;
  for (let i = 0; i < n; i++) PREF[i + 1] = PREF[i] + (cells[i] === 2 ? 1 : 0);
  const fits = (a, b) => PREF[b] - PREF[a] === 0;
  PRE[at(0, 0)] = 1;
  for (let i = 1; i <= n; i++) PRE[at(i, 0)] = cells[i - 1] !== 1 && PRE[at(i - 1, 0)] ? 1 : 0;
  for (let j = 1; j <= k; j++) {
    const b = blocks[j - 1];
    for (let i = 1; i <= n; i++) {
      let v = 0;
      if (cells[i - 1] !== 1 && PRE[at(i - 1, j)]) v = 1;
      else if (i >= b && fits(i - b, i)) {
        if (i - b === 0) v = PRE[at(0, j - 1)];
        else if (cells[i - b - 1] !== 1) v = PRE[at(i - b - 1, j - 1)];
      }
      PRE[at(i, j)] = v;
    }
  }
  SUF[at(n, k)] = 1;
  for (let i = n - 1; i >= 0; i--) SUF[at(i, k)] = cells[i] !== 1 && SUF[at(i + 1, k)] ? 1 : 0;
  for (let j = k - 1; j >= 0; j--) {
    const b = blocks[j];
    for (let i = n - 1; i >= 0; i--) {
      let v = 0;
      if (cells[i] !== 1 && SUF[at(i + 1, j)]) v = 1;
      else if (i + b <= n && fits(i, i + b)) {
        if (i + b === n) v = SUF[at(n, j + 1)];
        else if (cells[i + b] !== 1) v = SUF[at(i + b + 1, j + 1)];
      }
      SUF[at(i, j)] = v;
    }
  }
  if (!PRE[at(n, k)]) return null;
  const out = cells.slice();
  DIFF.fill(0, 0, n + 1);
  for (let j = 0; j < k; j++) {
    const b = blocks[j];
    for (let s0 = 0; s0 + b <= n; s0++) {
      if (!fits(s0, s0 + b)) continue;
      const before = s0 === 0 ? PRE[at(0, j)] : (cells[s0 - 1] !== 1 && PRE[at(s0 - 1, j)]);
      if (!before) continue;
      const after = s0 + b === n ? SUF[at(n, j + 1)] : (cells[s0 + b] !== 1 && SUF[at(s0 + b + 1, j + 1)]);
      if (!after) continue;
      DIFF[s0]++; DIFF[s0 + b]--;
    }
  }
  let cov = 0;
  for (let p = 0; p < n; p++) {
    cov += DIFF[p];
    if (cells[p] !== 0) continue;
    const canF = cov > 0;
    let canE = false;
    for (let j = 0; j <= k; j++) if (PRE[at(p, j)] && SUF[at(p + 1, j)]) { canE = true; break; }
    if (!canF && !canE) return null;
    if (canF && !canE) out[p] = 1;
    else if (!canF && canE) out[p] = 2;
  }
  return out;
}

// Propagate to a fixed point from the seeded lines (all lines if seeds null).
function prop(g, W, H, rows, cols, seedR, seedC) {
  const rq = seedR ? [...seedR] : [...Array(H).keys()];
  const cq = seedC ? [...seedC] : [...Array(W).keys()];
  const inR = new Uint8Array(H), inC = new Uint8Array(W);
  for (const r of rq) inR[r] = 1;
  for (const c of cq) inC[c] = 1;
  const ln = new Int8Array(70);
  while (rq.length || cq.length) {
    while (rq.length) {
      const r = rq.pop(); inR[r] = 0;
      for (let x = 0; x < W; x++) ln[x] = g[r * W + x];
      const o = line(W, rows[r], ln.subarray(0, W));
      if (!o) return false;
      for (let x = 0; x < W; x++) if (o[x] !== 0 && g[r * W + x] === 0) {
        g[r * W + x] = o[x];
        if (!inC[x]) { cq.push(x); inC[x] = 1; }
      }
    }
    while (cq.length) {
      const c = cq.pop(); inC[c] = 0;
      for (let y = 0; y < H; y++) ln[y] = g[y * W + c];
      const o = line(H, cols[c], ln.subarray(0, H));
      if (!o) return false;
      for (let y = 0; y < H; y++) if (o[y] !== 0 && g[y * W + c] === 0) {
        g[y * W + c] = o[y];
        if (!inR[y]) { rq.push(y); inR[y] = 1; }
      }
    }
  }
  return true;
}

const unk = (g) => { let u = 0; for (const v of g) if (v === 0) u++; return u; };

// One probing pass: try each value of every unknown cell; a contradiction
// forces the other value. Returns -1 on contradiction, else cells forced.
function probe(g, W, H, rows, cols, st) {
  let forced = 0;
  for (let r = 0; r < H; r++) for (let c = 0; c < W; c++) {
    if (g[r * W + c] !== 0) continue;
    if (st.pb > st.pc || WK.n > WK.cap) return forced;
    st.pb++;
    const g2 = g.slice(); g2[r * W + c] = 1;
    if (!prop(g2, W, H, rows, cols, [r], [c])) {
      g[r * W + c] = 2;
      if (!prop(g, W, H, rows, cols, [r], [c])) return -1;
      forced++; continue;
    }
    st.pb++;
    const g3 = g.slice(); g3[r * W + c] = 2;
    if (!prop(g3, W, H, rows, cols, [r], [c])) {
      g[r * W + c] = 1;
      if (!prop(g, W, H, rows, cols, [r], [c])) return -1;
      forced++;
    }
  }
  return forced;
}

function probeFix(g, W, H, rows, cols, rounds, st) {
  for (let i = 0; i < rounds; i++) {
    if (st.pb > st.pc || WK.n > WK.cap) return true;
    const before = unk(g);
    const f = probe(g, W, H, rows, cols, st);
    if (f < 0) return false;
    if (f === 0) return true;
    if (f < Math.max(2, 0.002 * before)) return true; // diminishing returns
  }
  return true;
}

// DFS over single cells; grid is at a fixed point on entry.
function dfs(g, W, H, rows, cols, budget, st) {
  if (++st.nd > budget || WK.n > WK.cap) { st.ov = true; return null; }
  let bi = -1, bj = -1, best = -1;
  for (let r = 0; r < H; r++) {
    let known = 0, u = -1;
    for (let x = 0; x < W; x++) {
      if (g[r * W + x] === 0) { if (u < 0) u = x; }
      else known++;
    }
    if (u >= 0 && known > best) { best = known; bi = r; bj = u; }
  }
  if (bi < 0) return g;
  for (const v of [1, 2]) {
    const g2 = g.slice(); g2[bi * W + bj] = v;
    if (!prop(g2, W, H, rows, cols, [bi], [bj])) continue;
    const res = dfs(g2, W, H, rows, cols, budget, st);
    if (res) return res;
    if (st.ov) return null;
  }
  return null;
}

function makeBufs() {
  const S = 71;
  return {
    FA: new Float64Array(71 * S), FB: new Float64Array(71 * S),
    ch: new Uint8Array(71 * S),
    p0: new Int16Array(72), p1: new Int16Array(72),
    et: new Float64Array(256),
    IA: new Float64Array(71 * S), IB: new Float64Array(71 * S),
  };
}

// Sample a placement of blocks b (length n) where cell i has disagreement
// flags bad0[i], bad1[i] (0/1). Weight = exp(-beta * total disagreements).
function sampleLineRC(n, b, bad0, bad1, et, rng, out, buf) {
  const k = b.length, S = k + 1;
  const { FA, FB, p0, p1 } = buf;
  p0[0] = 0; p1[0] = 0;
  for (let i = 0; i < n; i++) { p0[i + 1] = p0[i] + bad0[i]; p1[i + 1] = p1[i] + bad1[i]; }
  for (let j = 0; j <= k; j++) { FA[j] = 0; FB[j] = 0; }
  FA[0] = 1;
  for (let i = 1; i <= n; i++) {
    FA[i * S] = et[p0[i]]; FB[i * S] = 0;
    const e0 = et[bad0[i - 1]];
    for (let j = 1; j <= k; j++) {
      const bb = b[j - 1];
      FA[i * S + j] = (FA[(i - 1) * S + j] + FB[(i - 1) * S + j]) * e0;
      let bv = 0;
      if (i >= bb) bv = FA[(i - bb) * S + j - 1] * et[p1[i] - p1[i - bb]];
      FB[i * S + j] = bv;
    }
  }
  let tot = FA[n * S + k] + FB[n * S + k];
  if (!(tot > 0) || !isFinite(tot)) {
    return argmaxLineRC(n, b, bad0, bad1, out, buf);
  }
  let i = n, j = k;
  let state = (rng() * tot < FA[n * S + k]) ? 0 : 1;
  while (i > 0) {
    if (j === 0) { out[i - 1] = 0; i--; state = 0; continue; }
    if (state === 1) {
      const bb = b[j - 1];
      for (let t = i - bb; t < i; t++) out[t] = 1;
      i -= bb; j--; state = 0;
    } else {
      const fa = FA[(i - 1) * S + j], fb = FB[(i - 1) * S + j];
      const s = fa + fb;
      state = (rng() * s < fa) ? 0 : 1;
      out[i - 1] = 0; i--;
    }
  }
  return out;
}

// Argmax placement: minimize total disagreements. Integer DP + traceback.
function argmaxLineRC(n, b, bad0, bad1, out, buf) {
  const k = b.length, S = k + 1;
  const { IA, IB, ch, p0, p1 } = buf;
  p0[0] = 0; p1[0] = 0;
  for (let i = 0; i < n; i++) { p0[i + 1] = p0[i] + bad0[i]; p1[i + 1] = p1[i] + bad1[i]; }
  const INF = 1e9;
  for (let j = 0; j <= k; j++) { IA[j] = INF; IB[j] = INF; }
  IA[0] = 0;
  for (let i = 1; i <= n; i++) {
    IA[i * S] = p0[i]; IB[i * S] = INF; ch[i * S] = 0;
    for (let j = 1; j <= k; j++) {
      const bb = b[j - 1];
      const a1 = IA[(i - 1) * S + j], b1 = IB[(i - 1) * S + j];
      if (a1 <= b1) { IA[i * S + j] = a1 + bad0[i - 1]; ch[i * S + j] = 0; }
      else { IA[i * S + j] = b1 + bad0[i - 1]; ch[i * S + j] = 1; }
      IB[i * S + j] = i >= bb ? IA[(i - bb) * S + j - 1] + (p1[i] - p1[i - bb]) : INF;
    }
  }
  let i = n, j = k;
  let state = IA[n * S + k] <= IB[n * S + k] ? 0 : 1;
  while (i > 0) {
    if (j === 0) { out[i - 1] = 0; i--; state = 0; continue; }
    if (state === 1) {
      const bb = b[j - 1];
      for (let t = i - bb; t < i; t++) out[t] = 1;
      i -= bb; j--; state = 0;
    } else {
      state = ch[i * S + j];
      out[i - 1] = 0; i--;
    }
  }
  return out;
}

function rcSolve(p, opts = {}) {
  const { W, H, rows, cols } = p;
  const beta0 = opts.beta0 ?? 0.5, beta1 = opts.beta1 ?? 8;
  const anneal = opts.annealSweeps ?? 200, hold = opts.holdSweeps ?? 0;
  const cycles = opts.cycles ?? 1, restarts = opts.restarts ?? 1;
  const greedySweeps = opts.greedySweeps ?? 0;
  const trace = opts.trace ?? false, traceEvery = opts.traceEvery ?? 20;
  const buf = makeBufs();
  const R = new Uint8Array(W * H), C = new Uint8Array(W * H);
  const bad0 = new Uint8Array(Math.max(W, H)), bad1 = new Uint8Array(Math.max(W, H));
  const lineOut = new Uint8Array(Math.max(W, H));
  const zero = new Uint8Array(Math.max(W, H));
  const et = buf.et;
  const traceD = [];
  let bestD = Infinity, bestR = null, bestC = null, totalSweeps = 0;

  const disagreements = () => {
    let d = 0;
    for (let r = 0; r < H; r++) for (let c = 0; c < W; c++) if (R[r * W + c] !== C[c * H + r]) d++;
    return d;
  };
  const setEt = (beta) => { for (let d = 0; d < 256; d++) et[d] = Math.exp(-beta * d); };
  const snapshotBest = (D) => { if (D < bestD) { bestD = D; bestR = R.slice(); bestC = C.slice(); } };

  for (let rs = 0; rs < restarts; rs++) {
    const rng = mulberry32((opts.seed ?? 12345) + rs * 7919);
    setEt(0);
    for (let r = 0; r < H; r++) {
      sampleLineRC(W, rows[r], zero, zero, et, rng, lineOut, buf);
      for (let c = 0; c < W; c++) R[r * W + c] = lineOut[c];
    }
    for (let c = 0; c < W; c++) {
      sampleLineRC(H, cols[c], zero, zero, et, rng, lineOut, buf);
      for (let r = 0; r < H; r++) C[c * H + r] = lineOut[r];
    }
    for (let cy = 0; cy < cycles; cy++) {
      const cycLen = anneal + hold;
      for (let sw = 0; sw < cycLen; sw++) {
        totalSweeps++;
        const frac = anneal > 0 ? Math.min(1, sw / anneal) : 1;
        const beta = beta0 * Math.pow(beta1 / beta0, frac);
        setEt(beta);
        let D = disagreements();
        if (trace && sw % traceEvery === 0) traceD.push([rs, cy, sw, beta, D]);
        if (D === 0) return { grid: R.slice(), gridC: C.slice(), solved: true, D: 0, sweeps: totalSweeps, restartsUsed: rs + 1, cyclesUsed: cy + 1, traceD };
        snapshotBest(D);
        for (let r = 0; r < H; r++) {
          for (let c = 0; c < W; c++) { const cc = C[c * H + r]; bad0[c] = cc === 1 ? 1 : 0; bad1[c] = cc === 0 ? 1 : 0; }
          sampleLineRC(W, rows[r], bad0, bad1, et, rng, lineOut, buf);
          for (let c = 0; c < W; c++) R[r * W + c] = lineOut[c];
        }
        D = disagreements();
        if (D === 0) return { grid: R.slice(), gridC: C.slice(), solved: true, D: 0, sweeps: totalSweeps, restartsUsed: rs + 1, cyclesUsed: cy + 1, traceD };
        snapshotBest(D);
        for (let c = 0; c < W; c++) {
          for (let r = 0; r < H; r++) { const rr = R[r * W + c]; bad0[r] = rr === 1 ? 1 : 0; bad1[r] = rr === 0 ? 1 : 0; }
          sampleLineRC(H, cols[c], bad0, bad1, et, rng, lineOut, buf);
          for (let r = 0; r < H; r++) C[c * H + r] = lineOut[r];
        }
      }
      for (let gs = 0; gs < greedySweeps; gs++) {
        totalSweeps++;
        for (let r = 0; r < H; r++) {
          for (let c = 0; c < W; c++) { const cc = C[c * H + r]; bad0[c] = cc === 1 ? 1 : 0; bad1[c] = cc === 0 ? 1 : 0; }
          argmaxLineRC(W, rows[r], bad0, bad1, lineOut, buf);
          for (let c = 0; c < W; c++) R[r * W + c] = lineOut[c];
        }
        let D = disagreements();
        if (D === 0) return { grid: R.slice(), gridC: C.slice(), solved: true, D: 0, sweeps: totalSweeps, restartsUsed: rs + 1, cyclesUsed: cy + 1, traceD };
        snapshotBest(D);
        for (let c = 0; c < W; c++) {
          for (let r = 0; r < H; r++) { const rr = R[r * W + c]; bad0[r] = rr === 1 ? 1 : 0; bad1[r] = rr === 0 ? 1 : 0; }
          argmaxLineRC(H, cols[c], bad0, bad1, lineOut, buf);
          for (let r = 0; r < H; r++) C[c * H + r] = lineOut[r];
        }
        D = disagreements();
        if (D === 0) return { grid: R.slice(), gridC: C.slice(), solved: true, D: 0, sweeps: totalSweeps, restartsUsed: rs + 1, cyclesUsed: cy + 1, traceD };
        snapshotBest(D);
      }
    }
  }
  return { grid: bestR, gridC: bestC, solved: false, D: bestD, sweeps: totalSweeps, restartsUsed: restarts, cyclesUsed: cycles, traceD };
}


// (R,C)-Gibbs sweep budget for large puzzles (work-counted, deterministic).
const RC_SWEEPS = 2500;
const RC_SWEEPS_SMALL = 1500;

function solveOne(p, puzzleText) {
  const { W, H, rows, cols } = p;
  const g = new Uint8Array(W * H);
  if (WK.n > WK.cap) return g;
  if (!prop(g, W, H, rows, cols)) return g;
  if (unk(g) === 0) return g;
  if (W * H <= 2600) {
    const st = { nd: 0, ov: false, pb: 0, pc: 80000 + 25 * W * H };
    if (!probeFix(g, W, H, rows, cols, 10, st)) return g;
    const u = unk(g);
    if (u === 0) return g;
    const solved = dfs(g, W, H, rows, cols, u <= 150 ? 100000 : 800, st);
    if (solved) return solved;
    // v4 could not finish a small/medium puzzle: fall back to (R,C)-Gibbs.
    const res = rcSolve(p, { seed: hashStr(puzzleText), beta0: 0.5, beta1: 8, annealSweeps: RC_SWEEPS_SMALL, holdSweeps: 0, cycles: 1, restarts: 1, greedySweeps: 0 });
    return res.solved ? res.grid : (res.grid ?? g);
  }
  // Large puzzle: propagation stalls; (R,C)-Gibbs with slow annealing.
  const res = rcSolve(p, { seed: hashStr(puzzleText), beta0: 0.5, beta1: 8, annealSweeps: RC_SWEEPS, holdSweeps: 0, cycles: 1, restarts: 1, greedySweeps: 0 });
  return res.solved ? res.grid : (res.grid ?? g);
}

function render(g, W, H) {
  const lines = [];
  for (let r = 0; r < H; r++) {
    let s = '';
    for (let x = 0; x < W; x++) s += g[r * W + x] === 1 ? '#' : '.';
    lines.push(s);
  }
  return lines.join('\n') + '\n';
}

for (const id of readdirSync(IN).sort()) {
  const text = readFileSync(join(IN, id, 'puzzle.txt'), 'utf8');
  const p = parse(text);
  mkdirSync(join(OUT, id), { recursive: true });
  writeFileSync(join(OUT, id, 'solution.txt'), render(solveOne(p, text), p.W, p.H));
}
