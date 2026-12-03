// Nonogram solver v2 for make.fun nonogram-solver-01.
// Deterministic: every budget is counted in work units (line solves),
// never in wall-clock time. No clock reads anywhere in this file.
//
// What is new vs v1:
//   * A much faster exact line solver (preallocated DP scratch, no per-call
//     allocation) and incremental propagation (only lines through changed
//     cells start dirty). Measured several times faster than v1's core.
//   * Full probing at the root for every puzzle (v1 probed only small and
//     medium puzzles, and its probing was slower).
//   * DFS with probing at every node for small/medium puzzles (as v1), and
//     for the large puzzles a sequence of restarts with different
//     deterministic branching strategies under a large work budget.
//   * Component splitting: when the unknown cells fall into independent
//     components (no row/column shared), each is solved separately.
// If a puzzle is not solved inside its work budget, the best partial grid
// is written (unknown cells as '.'), which is a validly formatted answer.
import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const UNKNOWN = 0;
const FILLED = 1;
const EMPTY = 2;

// ---------------------------------------------------------------------------
// Puzzle input
// ---------------------------------------------------------------------------

function readPuzzle(text) {
  const lines = text.trim().split('\n');
  const [width, height] = lines[0].split(' ').map(Number);
  const clue = (l) => (l.trim() === '0' ? [] : l.trim().split(/\s+/).map(Number));
  const rows = lines.slice(1, 1 + height).map(clue);
  const cols = lines.slice(1 + height, 1 + height + width).map(clue);
  return { width, height, rows, cols };
}

function gridText(p, grid) {
  const out = [];
  for (let y = 0; y < p.height; y++) {
    let row = '';
    for (let x = 0; x < p.width; x++) row += grid[y * p.width + x] === FILLED ? '#' : '.';
    out.push(row);
  }
  return out.join('\n') + '\n';
}

// ---------------------------------------------------------------------------
// One line solved exactly (forward/backward DP over the block placements).
// Scratch buffers are module-level and fully rewritten on every call for
// the index ranges read afterwards (note bwd[j][L] = 0 for j < k, which a
// fresh array would give implicitly). Validated cell-for-cell against the
// previous implementation on 20,000 random lines.
// ---------------------------------------------------------------------------

const MAXL = 128;
const MAXK = 64;
const _eb = new Int32Array(MAXL + 1);
const _fb = new Int32Array(MAXL + 1);
const _fwd = new Uint8Array((MAXK + 1) * (MAXL + 1));
const _bwd = new Uint8Array((MAXK + 1) * (MAXL + 2));
const _canE = new Uint8Array(MAXL);
const _fmark = new Int32Array(MAXL + 1);

function solveLine(line, clue, out) {
  const L = line.length;
  const k = clue.length;
  for (let i = 0; i < L; i++) {
    _eb[i + 1] = _eb[i] + (line[i] === EMPTY ? 1 : 0);
    _fb[i + 1] = _fb[i] + (line[i] === FILLED ? 1 : 0);
  }
  const W1 = L + 1;
  const W2 = L + 2;
  for (let i = 0; i <= L; i++) _fwd[i] = _fb[i] === 0 ? 1 : 0;
  for (let j = 1; j <= k; j++) {
    const len = clue[j - 1];
    const base = j * W1;
    const prev = (j - 1) * W1;
    _fwd[base] = 0;
    for (let i = 1; i <= L; i++) {
      let ok = _fwd[base + i - 1] === 1 && line[i - 1] !== FILLED;
      const s = i - len;
      if (!ok && s >= 0 && _eb[s] === _eb[i]) {
        if (j === 1) ok = _fwd[s] === 1;
        else ok = s >= 1 && line[s - 1] !== FILLED && _fwd[prev + s - 1] === 1;
      }
      _fwd[base + i] = ok ? 1 : 0;
    }
  }
  if (_fwd[k * W1 + L] !== 1) return false;
  for (let i = 0; i <= L; i++) _bwd[k * W2 + i] = _fb[L] - _fb[i] === 0 ? 1 : 0;
  for (let j = k - 1; j >= 0; j--) {
    const len = clue[j];
    const base = j * W2;
    const next = (j + 1) * W2;
    _bwd[base + L] = 0;
    for (let i = L - 1; i >= 0; i--) {
      let ok = line[i] !== FILLED && _bwd[base + i + 1] === 1;
      const e = i + len;
      if (!ok && e <= L && _eb[i] === _eb[e]) {
        if (j === k - 1) ok = _bwd[k * W2 + e] === 1;
        else ok = e < L && line[e] !== FILLED && _bwd[next + e + 1] === 1;
      }
      _bwd[base + i] = ok ? 1 : 0;
    }
  }
  for (let c = 0; c < L; c++) {
    _canE[c] = 0;
    if (line[c] === FILLED) continue;
    for (let j = 0; j <= k; j++) {
      if (_fwd[j * W1 + c] === 1 && _bwd[j * W2 + c + 1] === 1) { _canE[c] = 1; break; }
    }
  }
  _fmark.fill(0, 0, L + 1);
  for (let j = 0; j < k; j++) {
    const len = clue[j];
    for (let s = 0; s + len <= L; s++) {
      if (_eb[s] !== _eb[s + len]) continue;
      const left = j === 0 ? _fwd[s] === 1 : s >= 1 && line[s - 1] !== FILLED && _fwd[j * W1 + s - 1] === 1;
      if (!left) continue;
      const e = s + len;
      const right = j === k - 1 ? _bwd[k * W2 + e] === 1 : e < L && line[e] !== FILLED && _bwd[(j + 1) * W2 + e + 1] === 1;
      if (!right) continue;
      _fmark[s]++;
      _fmark[e]--;
    }
  }
  let run = 0;
  for (let c = 0; c < L; c++) {
    run += _fmark[c];
    const f = run > 0;
    const e = _canE[c] === 1;
    if (!f && !e) return false;
    out[c] = f && e ? UNKNOWN : f ? FILLED : EMPTY;
  }
  return true;
}

// ---------------------------------------------------------------------------
// Propagation to a fixed point, starting from the given dirty rows/cols.
// ws.work counts line solves (the work unit every budget uses).
// Returns 0 = stuck, 1 = solved, 2 = contradiction.
// ---------------------------------------------------------------------------

function makeWS(p) {
  return {
    rowDirty: new Uint8Array(p.height),
    colDirty: new Uint8Array(p.width),
    rowBuf: new Int8Array(p.width),
    rowOut: new Int8Array(p.width),
    colBuf: new Int8Array(p.height),
    colOut: new Int8Array(p.height),
    work: 0,
  };
}

function propagate(p, grid, ws, dr, dc) {
  const { width: W, height: H, rows, cols } = p;
  const { rowDirty, colDirty, rowBuf, rowOut, colBuf, colOut } = ws;
  rowDirty.set(dr);
  colDirty.set(dc);
  let any = true;
  while (any) {
    any = false;
    for (let y = 0; y < H; y++) {
      if (!rowDirty[y]) continue;
      rowDirty[y] = 0;
      let unk = 0;
      for (let x = 0; x < W; x++) {
        const v = grid[y * W + x];
        rowBuf[x] = v;
        if (v === UNKNOWN) unk++;
      }
      if (!unk) continue;
      ws.work++;
      if (!solveLine(rowBuf, rows[y], rowOut)) return 2;
      for (let x = 0; x < W; x++) {
        if (rowOut[x] !== rowBuf[x]) {
          grid[y * W + x] = rowOut[x];
          colDirty[x] = 1;
          any = true;
        }
      }
    }
    for (let x = 0; x < W; x++) {
      if (!colDirty[x]) continue;
      colDirty[x] = 0;
      let unk = 0;
      for (let y = 0; y < H; y++) {
        const v = grid[y * W + x];
        colBuf[y] = v;
        if (v === UNKNOWN) unk++;
      }
      if (!unk) continue;
      ws.work++;
      if (!solveLine(colBuf, cols[x], colOut)) return 2;
      for (let y = 0; y < H; y++) {
        if (colOut[y] !== colBuf[y]) {
          grid[y * W + x] = colOut[y];
          rowDirty[y] = 1;
          any = true;
        }
      }
    }
  }
  for (let i = 0; i < grid.length; i++) if (grid[i] === UNKNOWN) return 0;
  return 1;
}

function allDirty(p) {
  return [new Uint8Array(p.height).fill(1), new Uint8Array(p.width).fill(1)];
}

function countUnknown(grid) {
  let n = 0;
  for (let i = 0; i < grid.length; i++) if (grid[i] === UNKNOWN) n++;
  return n;
}

// ---------------------------------------------------------------------------
// Probing: try unknown cells both ways under propagation; a value that
// contradicts is ruled out, and cells both trials agree on are fixed.
// Sound at any stopping point: fixes are applied as they are proven, and
// the loop stops when the work limit is reached. Returns the propagate
// status of the (possibly updated) grid.
// ---------------------------------------------------------------------------

function probe(p, grid, ws, workLimit) {
  const { width: W, height: H } = p;
  const [allR, allC] = allDirty(p);
  let st = propagate(p, grid, ws, allR, allC);
  if (st !== 0) return st;
  const trial = (cell, value) => {
    const g = grid.slice();
    g[cell] = value;
    const dr = new Uint8Array(H);
    const dc = new Uint8Array(W);
    dr[(cell / W) | 0] = 1;
    dc[cell % W] = 1;
    const s = propagate(p, g, ws, dr, dc);
    return { g, s };
  };
  while (st === 0) {
    let changed = false;
    for (let cell = 0; cell < grid.length && st === 0; cell++) {
      if (grid[cell] !== UNKNOWN) continue;
      if (ws.work > workLimit) return 0;
      const a = trial(cell, FILLED);
      const b = trial(cell, EMPTY);
      if (a.s === 2 && b.s === 2) return 2;
      if (a.s === 1 && b.s === 2) { grid.set(a.g); return 1; }
      if (b.s === 1 && a.s === 2) { grid.set(b.g); return 1; }
      if (a.s === 2) { grid.set(b.g); changed = true; }
      else if (b.s === 2) { grid.set(a.g); changed = true; }
      else {
        let ag = false;
        for (let i = 0; i < grid.length; i++) {
          if (grid[i] === UNKNOWN && a.g[i] !== UNKNOWN && a.g[i] === b.g[i]) {
            grid[i] = a.g[i];
            ag = true;
          }
        }
        if (ag) {
          const s2 = propagate(p, grid, ws, allR, allC);
          if (s2 !== 0) return s2;
          changed = true;
        }
      }
    }
    if (!changed) break;
  }
  return st;
}

// ---------------------------------------------------------------------------
// Deterministic PRNG (mulberry32) for restart strategies. Seeded only from
// the puzzle's own clues, so both executions of the entry agree.
// ---------------------------------------------------------------------------

function mulberry(seed) {
  let a = seed | 0;
  return function () {
    a = (a + 0x6d2b79f5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

function puzzleSeed(p) {
  let h = 2166136261;
  const mix = (n) => { h ^= n + 1; h = Math.imul(h, 16777619); };
  mix(p.width);
  mix(p.height);
  for (const line of p.rows) { mix(line.length); for (const v of line) mix(v); }
  for (const line of p.cols) { mix(line.length); for (const v of line) mix(v); }
  return h | 0;
}

// ---------------------------------------------------------------------------
// Depth-first search. At each node: propagate, optionally probe (medium
// puzzles), then branch. Branching strategies (opts.strategy):
//   0: line with fewest unknowns (rows win ties), its FIRST unknown cell,
//      FILLED first. (v1's ordering.)
//   1: same line choice, EMPTY first.
//   2: columns scanned before rows, first unknown cell, FILLED first.
//   3: same line choice, its LAST unknown cell, FILLED first.
//   4+: seeded-random tie-breaks, random cell of a most-constrained line,
//      random value order.
// opts.cells, when non-null, restricts branching to those cells (used by
// component splitting). Returns the solved grid or null.
// ---------------------------------------------------------------------------

function pickBranchCell(p, grid, strategy, rand) {
  const { width: W, height: H } = p;
  if (strategy === 4) {
    let bestCount = Infinity;
    const lines = [];
    for (let y = 0; y < H; y++) {
      let n = 0;
      for (let x = 0; x < W; x++) if (grid[y * W + x] === UNKNOWN) n++;
      if (n > 0) {
        if (n < bestCount) { bestCount = n; lines.length = 0; lines.push([0, y]); }
        else if (n === bestCount) lines.push([0, y]);
      }
    }
    for (let x = 0; x < W; x++) {
      let n = 0;
      for (let y = 0; y < H; y++) if (grid[y * W + x] === UNKNOWN) n++;
      if (n > 0) {
        if (n < bestCount) { bestCount = n; lines.length = 0; lines.push([1, x]); }
        else if (n === bestCount) lines.push([1, x]);
      }
    }
    const [kind, li] = lines[(rand() * lines.length) | 0];
    const cells = [];
    if (kind === 0) { for (let x = 0; x < W; x++) if (grid[li * W + x] === UNKNOWN) cells.push(li * W + x); }
    else { for (let y = 0; y < H; y++) if (grid[y * W + li] === UNKNOWN) cells.push(y * W + li); }
    return cells[(rand() * cells.length) | 0];
  }
  let best = -1;
  let bestCount = Infinity;
  const scanRows = () => {
    for (let y = 0; y < H; y++) {
      let n = 0;
      let first = -1;
      let last = -1;
      for (let x = 0; x < W; x++) {
        if (grid[y * W + x] === UNKNOWN) { n++; if (first < 0) first = y * W + x; last = y * W + x; }
      }
      if (n > 0 && n < bestCount) { bestCount = n; best = strategy === 3 ? last : first; }
    }
  };
  const scanCols = () => {
    for (let x = 0; x < W; x++) {
      let n = 0;
      let first = -1;
      let last = -1;
      for (let y = 0; y < H; y++) {
        if (grid[y * W + x] === UNKNOWN) { n++; if (first < 0) first = y * W + x; last = y * W + x; }
      }
      if (n > 0 && n < bestCount) { bestCount = n; best = strategy === 3 ? last : first; }
    }
  };
  if (strategy === 2) { scanCols(); scanRows(); }
  else { scanRows(); scanCols(); }
  return best;
}

function componentsOf(p, grid) {
  // Union-find over unknown cells, joined when they share a row or column.
  const { width: W, height: H } = p;
  const parent = new Int32Array(grid.length).fill(-1);
  const find = (a) => {
    let r = a;
    while (parent[r] !== r) r = parent[r];
    while (parent[a] !== r) { const n = parent[a]; parent[a] = r; a = n; }
    return r;
  };
  const cells = [];
  for (let i = 0; i < grid.length; i++) if (grid[i] === UNKNOWN) { parent[i] = i; cells.push(i); }
  if (cells.length === 0) return [];
  const joinLine = (idxs) => {
    for (let t = 1; t < idxs.length; t++) {
      const ra = find(idxs[0]);
      const rb = find(idxs[t]);
      if (ra !== rb) parent[ra] = rb;
    }
  };
  for (let y = 0; y < H; y++) {
    const idxs = [];
    for (let x = 0; x < W; x++) if (grid[y * W + x] === UNKNOWN) idxs.push(y * W + x);
    if (idxs.length > 1) joinLine(idxs);
  }
  for (let x = 0; x < W; x++) {
    const idxs = [];
    for (let y = 0; y < H; y++) if (grid[y * W + x] === UNKNOWN) idxs.push(y * W + x);
    if (idxs.length > 1) joinLine(idxs);
  }
  const byRoot = new Map();
  for (const c of cells) {
    const r = find(c);
    if (!byRoot.has(r)) byRoot.set(r, []);
    byRoot.get(r).push(c);
  }
  return [...byRoot.values()];
}

function dfs(p, grid, ws, opts) {
  const { width: W, height: H } = p;
  const rand = mulberry(opts.seed);
  let nodes = 0;
  let aborted = false;
  let solution = null;
  const dr2 = new Uint8Array(H);
  const dc2 = new Uint8Array(W);
  const visit = (g, dr, dc) => {
    if (solution || aborted) return;
    if (++nodes > opts.nodeCap) { aborted = true; return; }
    let st = propagate(p, g, ws, dr, dc);
    if (st === 2) return;
    if (st === 0 && opts.probeNodes) {
      st = probe(p, g, ws, ws.work + opts.probeNodeBudget);
      if (st === 2) return;
    }
    if (st === 1) { solution = g; return; }
    if (ws.work > opts.workCap) { aborted = true; return; }
    // Component splitting: independent unknown regions solve separately.
    if (!opts.cells) {
      const unk = countUnknown(g);
      if (unk <= 600) {
        const comps = componentsOf(p, g);
        if (comps.length > 1) {
          for (const comp of comps) {
            const sub = dfs(p, g, ws, { ...opts, cells: new Set(comp), nodeCap: opts.nodeCap - nodes });
            if (!sub) return;
            g.set(sub);
          }
          solution = g;
          return;
        }
      }
    }
    let cell;
    if (opts.cells) {
      cell = -1;
      // branch on the opts.cells member of a most-constrained line: fall
      // back to the strategy pick if it lands inside the component, else
      // take the first component cell (any order is sound).
      const picked = pickBranchCell(p, g, opts.strategy, rand);
      if (picked >= 0 && opts.cells.has(picked)) cell = picked;
      else for (const c of opts.cells) { if (g[c] === UNKNOWN) { cell = c; break; } }
      if (cell < 0) { solution = g; return; }
    } else {
      cell = pickBranchCell(p, g, opts.strategy, rand);
    }
    if (cell < 0) { solution = g; return; }
    const order = opts.strategy === 1 ? [EMPTY, FILLED]
      : opts.strategy === 4 ? (rand() < 0.5 ? [FILLED, EMPTY] : [EMPTY, FILLED])
      : [FILLED, EMPTY];
    for (const v of order) {
      const child = g.slice();
      child[cell] = v;
      dr2.fill(0);
      dc2.fill(0);
      dr2[(cell / W) | 0] = 1;
      dc2[cell % W] = 1;
      visit(child, dr2, dc2);
      if (solution || aborted) return;
    }
  };
  const [allR, allC] = allDirty(p);
  visit(grid, allR, allC);
  return solution;
}

// ---------------------------------------------------------------------------
// Per-puzzle driver. Phases, all inside deterministic work budgets:
//   1. propagation
//   2. root probing
//   3. DFS (with node probing for small/medium; restarts for large)
// Returns { grid, solved }.
// ---------------------------------------------------------------------------

function solvePuzzle(p, globalWork) {
  const cells = p.width * p.height;
  const ws = makeWS(p);
  const grid = new Int8Array(cells);
  const [allR, allC] = allDirty(p);
  const st0 = propagate(p, grid, ws, allR, allC);
  if (st0 === 1) return { grid, solved: true, work: ws.work };
  if (st0 === 2) return { grid, solved: false, work: ws.work };

  const large = cells > 2600;
  // Root probing: cheap and decisive on small/medium; on the practice set
  // it leaves a 44x43 with only a few dozen unknowns. For large puzzles it
  // still fixes a handful of cells and, more importantly, verifies that no
  // easy contradiction structure is being missed.
  const probeBudget = large ? 35000 : cells <= 900 ? 30000 : 150000;
  const stp = probe(p, grid, ws, ws.work + probeBudget);
  if (stp === 1) return { grid, solved: true, work: ws.work };
  if (stp === 2) return { grid, solved: false, work: ws.work };

  if (!large) {
    // When root probing leaves only a few hundred unknowns, probing at
    // every DFS node is decisive (the practice 44x43 collapses this way).
    // When it leaves thousands, node probing burns the budget without
    // traction; fall through to the restart search used for large puzzles.
    if (countUnknown(grid) <= 800) {
      const sol = dfs(p, grid.slice(), ws, {
        strategy: 0,
        seed: puzzleSeed(p),
        nodeCap: 400000,
        workCap: ws.work + (cells <= 900 ? 60000 : 350000),
        probeNodes: true,
        probeNodeBudget: 4000,
        cells: null,
      });
      if (sol) return { grid: sol, solved: true, work: ws.work };
      return { grid, solved: false, work: ws.work };
    }
  }

  // Large puzzles (and mediums that probing could not dent): restarts
  // across branching strategies with growing node caps, all under one
  // work cap. Deterministic in work, not in time.
  const workCap = ws.work + (large ? 45000 : 200000);
  const caps = [3000, 6000, 12000, 24000, 48000, 96000];
  for (let r = 0; r < caps.length; r++) {
    if (ws.work > workCap || ws.work > globalWork.limit) break;
    const strategy = r % 5;
    const sol = dfs(p, grid.slice(), ws, {
      strategy,
      seed: puzzleSeed(p) + r * 7919,
      nodeCap: caps[r],
      workCap,
      probeNodes: false,
      probeNodeBudget: 0,
      cells: null,
    });
    if (sol) return { grid: sol, solved: true, work: ws.work };
  }
  return { grid, solved: false, work: ws.work };
}

// ---------------------------------------------------------------------------
// Main: solve every puzzle in /input, cheapest first, write /output.
// A global work budget keeps the whole set far inside the wall even when
// every large puzzle resists: budgets are work, never the clock.
// ---------------------------------------------------------------------------

const I = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const O = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';

const ids = readdirSync(I).sort();
const puzzles = ids.map((id) => ({
  id,
  p: readPuzzle(readFileSync(join(I, id, 'puzzle.txt'), 'utf8')),
}));
puzzles.sort((a, b) => (a.p.width * a.p.height) - (b.p.width * b.p.height));

const globalWork = { limit: 900000 };
let spent = 0;
for (const { id, p } of puzzles) {
  globalWork.limit = 900000 - spent;
  const r = solvePuzzle(p, globalWork);
  spent += r.work;
  mkdirSync(join(O, id), { recursive: true });
  writeFileSync(join(O, id, 'solution.txt'), gridText(p, r.grid));
}
