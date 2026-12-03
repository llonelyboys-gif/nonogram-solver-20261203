// Nonogram solver v2, written from the puzzle spec (clue format + checker contract).
// Strategy: DP line solver (forward/backward feasibility, prefix-sum block
// checks) + queue propagation + probing (try a cell's value, propagate; a
// contradiction forces the other value) to a fixed point, then deterministic
// DFS on the few cells that survive. All budgets are counted in nodes/work,
// never in wall-clock time, so two runs are byte-identical.
// Plain JavaScript in a .ts file (Node 22 strips types).
import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const IN = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const OUT = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';

// Scratch tables reused by the line solver. A line is at most 70 cells with
// at most 70 blocks, so (n+1)*(k+1) <= 71*71 entries.
const PRE = new Uint8Array(71 * 71);
const SUF = new Uint8Array(71 * 71);
const PREF = new Int16Array(72);

function parsePuzzle(text) {
  const ls = text.trim().split('\n');
  const [W, H] = ls[0].split(' ').map(Number);
  const clue = (l) => (l.trim() === '0' ? [] : l.trim().split(' ').map(Number));
  return { W, H, rows: ls.slice(1, 1 + H).map(clue), cols: ls.slice(1 + H, 1 + H + W).map(clue) };
}

// Line solver. cells: Int8Array length n, 0 = unknown, 1 = filled, 2 = empty.
// Returns a new Int8Array with every forced cell applied, or null when no
// placement of `blocks` is consistent with the known cells.
function solveLine(n, blocks, cells) {
  const k = blocks.length, stride = k + 1, size = (n + 1) * stride;
  const at = (i, j) => i * stride + j;
  PRE.fill(0, 0, size);
  SUF.fill(0, 0, size);
  PREF[0] = 0;
  for (let i = 0; i < n; i++) PREF[i + 1] = PREF[i] + (cells[i] === 2 ? 1 : 0);
  const fits = (a, b) => PREF[b] - PREF[a] === 0;
  // Forward: PRE[i][j] = first j blocks fit in the first i cells.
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
  // Backward: SUF[i][j] = blocks j..k-1 fit in cells i..n-1.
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
  for (let p = 0; p < n; p++) {
    if (cells[p] !== 0) continue;
    let canE = false;
    for (let j = 0; j <= k; j++) {
      if (PRE[at(p, j)] && SUF[at(p + 1, j)]) { canE = true; break; }
    }
    let canF = false;
    outer: for (let j = 0; j < k; j++) {
      const b = blocks[j];
      for (let s = p - b + 1; s <= p; s++) {
        if (s < 0 || s + b > n || !fits(s, s + b)) continue;
        const before = s === 0 ? PRE[at(0, j)] : (cells[s - 1] !== 1 && PRE[at(s - 1, j)]);
        if (!before) continue;
        const after = s + b === n ? SUF[at(n, j + 1)] : (cells[s + b] !== 1 && SUF[at(s + b + 1, j + 1)]);
        if (after) { canF = true; break outer; }
      }
    }
    if (!canF && !canE) return null;
    if (canF && !canE) out[p] = 1;
    else if (!canF && canE) out[p] = 2;
  }
  return out;
}

// Propagate rows/columns to a fixed point, starting from the seeded lines
// (all lines when the seed lists are empty). Mutates grid in place.
// Returns false on contradiction.
function propagate(grid, W, H, rows, cols, seedR, seedC) {
  const rowQ = seedR ? [...seedR] : [...Array(H).keys()];
  const colQ = seedC ? [...seedC] : [...Array(W).keys()];
  const inR = new Uint8Array(H), inC = new Uint8Array(W);
  for (const r of rowQ) inR[r] = 1;
  for (const c of colQ) inC[c] = 1;
  const line = new Int8Array(70);
  while (rowQ.length || colQ.length) {
    while (rowQ.length) {
      const r = rowQ.pop(); inR[r] = 0;
      for (let x = 0; x < W; x++) line[x] = grid[r * W + x];
      const out = solveLine(W, rows[r], line.subarray(0, W));
      if (!out) return false;
      for (let x = 0; x < W; x++) {
        if (out[x] !== 0 && grid[r * W + x] === 0) {
          grid[r * W + x] = out[x];
          if (!inC[x]) { colQ.push(x); inC[x] = 1; }
        }
      }
    }
    while (colQ.length) {
      const c = colQ.pop(); inC[c] = 0;
      for (let y = 0; y < H; y++) line[y] = grid[y * W + c];
      const out = solveLine(H, cols[c], line.subarray(0, H));
      if (!out) return false;
      for (let y = 0; y < H; y++) {
        if (out[y] !== 0 && grid[y * W + c] === 0) {
          grid[y * W + c] = out[y];
          if (!inR[y]) { rowQ.push(y); inR[y] = 1; }
        }
      }
    }
  }
  return true;
}

function countUnknown(grid) {
  let u = 0;
  for (const v of grid) if (v === 0) u++;
  return u;
}

// One probing pass: for every unknown cell, try each value with propagation
// seeded at that cell's row/column; a contradiction forces the other value.
// Returns -1 on contradiction, else the number of cells forced.
function probeRound(grid, W, H, rows, cols, state) {
  let forced = 0;
  for (let r = 0; r < H; r++) {
    for (let c = 0; c < W; c++) {
      if (grid[r * W + c] !== 0) continue;
      if (state.probes > state.probeCap) return forced;
      state.probes++;
      const g2 = grid.slice();
      g2[r * W + c] = 1;
      if (!propagate(g2, W, H, rows, cols, [r], [c])) {
        grid[r * W + c] = 2;
        if (!propagate(grid, W, H, rows, cols, [r], [c])) return -1;
        forced++;
        continue;
      }
      state.probes++;
      const g3 = grid.slice();
      g3[r * W + c] = 2;
      if (!propagate(g3, W, H, rows, cols, [r], [c])) {
        grid[r * W + c] = 1;
        if (!propagate(grid, W, H, rows, cols, [r], [c])) return -1;
        forced++;
      }
    }
  }
  return forced;
}

// Repeat probing passes until a pass forces nothing. Returns false on
// contradiction (or when the probe budget is exhausted, it just stops).
function probeFixpoint(grid, W, H, rows, cols, maxRounds, state) {
  for (let round = 0; round < maxRounds; round++) {
    if (state.probes > state.probeCap) return true;
    const f = probeRound(grid, W, H, rows, cols, state);
    if (f < 0) return false;
    if (f === 0) return true;
  }
  return true;
}

// Depth-first search over single-cell branches after propagation + probing.
// Returns the solved grid (1 = filled, 2 = empty) or null.
function dfs(grid, W, H, rows, cols, budget, state) {
  if (++state.nodes > budget) { state.over = true; return null; }
  if (!propagate(grid, W, H, rows, cols)) return null;
  if (!probeFixpoint(grid, W, H, rows, cols, 10, state)) return null;
  if (state.over) return null;
  // Branch on the first unknown cell of the row with the most known cells.
  let bi = -1, bj = -1, best = -1;
  for (let r = 0; r < H; r++) {
    let known = 0, unk = -1;
    for (let x = 0; x < W; x++) {
      if (grid[r * W + x] === 0) { if (unk < 0) unk = x; }
      else known++;
    }
    if (unk >= 0 && known > best) { best = known; bi = r; bj = unk; }
  }
  if (bi < 0) return grid;
  for (const v of [1, 2]) {
    const g2 = grid.slice();
    g2[bi * W + bj] = v;
    const res = dfs(g2, W, H, rows, cols, budget, state);
    if (res) return res;
    if (state.over) return null;
  }
  return null;
}

function solveOne(p) {
  const { W, H, rows, cols } = p;
  const grid = new Uint8Array(W * H);
  const state = { nodes: 0, over: false, probes: 0, probeCap: 400000 };
  // Node budget per puzzle: deterministic work cap, no wall clock.
  const solved = dfs(grid, W, H, rows, cols, 20000, state);
  const g = solved ?? grid;
  const lines = [];
  for (let r = 0; r < H; r++) {
    let s = '';
    for (let x = 0; x < W; x++) s += g[r * W + x] === 1 ? '#' : '.';
    lines.push(s);
  }
  return lines.join('\n') + '\n';
}

for (const id of readdirSync(IN).sort()) {
  const p = parsePuzzle(readFileSync(join(IN, id, 'puzzle.txt'), 'utf8'));
  mkdirSync(join(OUT, id), { recursive: true });
  writeFileSync(join(OUT, id, 'solution.txt'), solveOne(p));
}
