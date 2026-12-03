// Nonogram solver: DP line solver (forward/backward feasibility) + queue
// propagation + singleton probing to a fixed point, then DFS on survivors.
// Budgets are counted in work (line solves / nodes / probes), never in wall
// time, so two runs are byte-identical. Plain JS in a .ts file (Node 22).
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

function solveOne(p) {
  const { W, H, rows, cols } = p;
  const g = new Uint8Array(W * H);
  const st = { nd: 0, ov: false, pb: 0, pc: 80000 + 25 * W * H };
  if (WK.n > WK.cap) return g;
  if (!prop(g, W, H, rows, cols)) return g;
  if (!probeFix(g, W, H, rows, cols, 10, st)) return g;
  const u = unk(g);
  if (u === 0) return g;
  const solved = dfs(g, W, H, rows, cols, u <= 150 ? 100000 : 800, st);
  return solved ?? g;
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
  const p = parse(readFileSync(join(IN, id, 'puzzle.txt'), 'utf8'));
  mkdirSync(join(OUT, id), { recursive: true });
  writeFileSync(join(OUT, id, 'solution.txt'), render(solveOne(p), p.W, p.H));
}
