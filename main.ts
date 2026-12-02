// Nonogram solver for make.fun nonogram-solver-01.
// Deterministic: budgets are counted in work units (line solves / search nodes),
// never in wall-clock time. No clock reads anywhere in this file.
//
// Strategy, per puzzle (cheapest first):
//   1. Constraint propagation: every row/column solved exactly by a
//      forward/backward DP, to a fixed point.
//   2. Probing: every unknown cell tried both ways (small/medium puzzles);
//      a value that contradicts is ruled out, cells both trials agree on
//      are fixed. Repeats until nothing moves.
//   3. Depth-first search over the most constrained line's first unknown
//      cell, with propagation at every node.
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
// `line` holds UNKNOWN/FILLED/EMPTY, `clue` the block lengths. Writes the
// cells every consistent placement agrees on into `out`. Returns false on
// contradiction (no placement fits).
// ---------------------------------------------------------------------------

function solveLine(line, clue, out) {
  const L = line.length;
  const k = clue.length;
  // Prefix sums of fixed cells, for O(1) "no EMPTY / no FILLED in [a,b)".
  const emptyBefore = new Int32Array(L + 1);
  const filledBefore = new Int32Array(L + 1);
  for (let i = 0; i < L; i++) {
    emptyBefore[i + 1] = emptyBefore[i] + (line[i] === EMPTY ? 1 : 0);
    filledBefore[i + 1] = filledBefore[i] + (line[i] === FILLED ? 1 : 0);
  }
  const noEmpty = (a, b) => emptyBefore[b] - emptyBefore[a] === 0;
  const noFilled = (a, b) => filledBefore[b] - filledBefore[a] === 0;

  // fwd[j*(L+1)+i]: blocks 0..j-1 fit in cells [0, i).
  const W1 = L + 1;
  const fwd = new Uint8Array((k + 1) * W1);
  for (let i = 0; i <= L; i++) fwd[i] = noFilled(0, i) ? 1 : 0;
  for (let j = 1; j <= k; j++) {
    const len = clue[j - 1];
    const base = j * W1;
    const prev = (j - 1) * W1;
    for (let i = 1; i <= L; i++) {
      let ok = fwd[base + i - 1] === 1 && line[i - 1] !== FILLED;
      const s = i - len;
      if (!ok && s >= 0 && noEmpty(s, i)) {
        if (j === 1) ok = fwd[s] === 1;
        else ok = s >= 1 && line[s - 1] !== FILLED && fwd[prev + s - 1] === 1;
      }
      fwd[base + i] = ok ? 1 : 0;
    }
  }
  if (fwd[k * W1 + L] !== 1) return false;

  // bwd[j*(L+2)+i]: blocks j..k-1 fit in cells [i, L).
  const W2 = L + 2;
  const bwd = new Uint8Array((k + 1) * W2);
  for (let i = 0; i <= L; i++) bwd[k * W2 + i] = noFilled(i, L) ? 1 : 0;
  for (let j = k - 1; j >= 0; j--) {
    const len = clue[j];
    const base = j * W2;
    const next = (j + 1) * W2;
    for (let i = L - 1; i >= 0; i--) {
      let ok = line[i] !== FILLED && bwd[base + i + 1] === 1;
      const e = i + len;
      if (!ok && e <= L && noEmpty(i, e)) {
        if (j === k - 1) ok = bwd[k * W2 + e] === 1;
        else ok = e < L && line[e] !== FILLED && bwd[next + e + 1] === 1;
      }
      bwd[base + i] = ok ? 1 : 0;
    }
  }

  // A cell can be empty iff some split of the blocks fits around it.
  const canEmpty = new Uint8Array(L);
  for (let c = 0; c < L; c++) {
    if (line[c] === FILLED) continue;
    for (let j = 0; j <= k; j++) {
      if (fwd[j * W1 + c] === 1 && bwd[j * W2 + c + 1] === 1) { canEmpty[c] = 1; break; }
    }
  }
  // A cell can be filled iff some block covers it in a fitting placement.
  // fillMark is a difference array over the cells covered by some placement.
  const fillMark = new Int32Array(L + 1);
  for (let j = 0; j < k; j++) {
    const len = clue[j];
    for (let s = 0; s + len <= L; s++) {
      if (!noEmpty(s, s + len)) continue;
      const left = j === 0 ? fwd[s] === 1 : s >= 1 && line[s - 1] !== FILLED && fwd[j * W1 + s - 1] === 1;
      if (!left) continue;
      const e = s + len;
      const right = j === k - 1 ? bwd[k * W2 + e] === 1 : e < L && line[e] !== FILLED && bwd[(j + 1) * W2 + e + 1] === 1;
      if (!right) continue;
      fillMark[s]++;
      fillMark[e]--;
    }
  }
  let run = 0;
  for (let c = 0; c < L; c++) {
    run += fillMark[c];
    const f = run > 0;
    const e = canEmpty[c] === 1;
    if (!f && !e) return false;
    out[c] = f && e ? UNKNOWN : f ? FILLED : EMPTY;
  }
  return true;
}

// ---------------------------------------------------------------------------
// Propagation to a fixed point.
// Returns { status: 'solved' | 'stuck' | 'contradiction', work }.
// `budget` caps the line solves spent; hitting it reports 'stuck'.
// ---------------------------------------------------------------------------

function lineSolve(p, grid, budget, dirtyRows, dirtyCols) {
  const { width: W, height: H, rows, cols } = p;
  const rowDirty = dirtyRows ?? new Uint8Array(H).fill(1);
  const colDirty = dirtyCols ?? new Uint8Array(W).fill(1);
  const rowBuf = new Int8Array(W);
  const rowOut = new Int8Array(W);
  const colBuf = new Int8Array(H);
  const colOut = new Int8Array(H);
  let work = 0;
  for (let more = true; more;) {
    more = false;
    for (let y = 0; y < H; y++) {
      if (!rowDirty[y]) continue;
      rowDirty[y] = 0;
      let unknown = 0;
      for (let x = 0; x < W; x++) {
        rowBuf[x] = grid[y * W + x];
        if (rowBuf[x] === UNKNOWN) unknown++;
      }
      if (unknown === 0) continue;
      if (++work > budget) return { status: 'stuck', work };
      if (!solveLine(rowBuf, rows[y], rowOut)) return { status: 'contradiction', work };
      for (let x = 0; x < W; x++) {
        if (rowOut[x] !== rowBuf[x]) {
          grid[y * W + x] = rowOut[x];
          colDirty[x] = 1;
          more = true;
        }
      }
    }
    for (let x = 0; x < W; x++) {
      if (!colDirty[x]) continue;
      colDirty[x] = 0;
      let unknown = 0;
      for (let y = 0; y < H; y++) {
        colBuf[y] = grid[y * W + x];
        if (colBuf[y] === UNKNOWN) unknown++;
      }
      if (unknown === 0) continue;
      if (++work > budget) return { status: 'stuck', work };
      if (!solveLine(colBuf, cols[x], colOut)) return { status: 'contradiction', work };
      for (let y = 0; y < H; y++) {
        if (colOut[y] !== colBuf[y]) {
          grid[y * W + x] = colOut[y];
          rowDirty[y] = 1;
          more = true;
        }
      }
    }
  }
  for (let i = 0; i < grid.length; i++) {
    if (grid[i] === UNKNOWN) return { status: 'stuck', work };
  }
  return { status: verify(p, grid) ? 'solved' : 'contradiction', work };
}

function lineClue(cells) {
  const out = [];
  let run = 0;
  for (const c of cells) {
    if (c === FILLED) run++;
    else if (run > 0) { out.push(run); run = 0; }
  }
  if (run > 0) out.push(run);
  return out;
}

function verify(p, grid) {
  const { width: W, height: H, rows, cols } = p;
  const same = (a, b) => a.length === b.length && a.every((v, i) => v === b[i]);
  for (let y = 0; y < H; y++) {
    if (!same(lineClue(grid.subarray(y * W, (y + 1) * W)), rows[y])) return false;
  }
  for (let x = 0; x < W; x++) {
    if (!same(lineClue(Array.from({ length: H }, (_, y) => grid[y * W + x])), cols[x])) return false;
  }
  return true;
}

// ---------------------------------------------------------------------------
// Probing: try every unknown cell both ways; a value that contradicts is
// ruled out, cells both trials agree on are fixed. Repeats to a fixed point.
// ---------------------------------------------------------------------------

function trial(p, grid, cell, value, budget) {
  const g = grid.slice();
  g[cell] = value;
  const { width: W, height: H } = p;
  const dr = new Uint8Array(H);
  const dc = new Uint8Array(W);
  dr[(cell / W) | 0] = 1;
  dc[cell % W] = 1;
  const r = lineSolve(p, g, budget, dr, dc);
  return { grid: g, status: r.status, work: r.work };
}

function probe(p, grid, budget) {
  let work = 0;
  const r = lineSolve(p, grid, budget);
  work += r.work;
  if (r.status !== 'stuck' || work > budget) return { status: r.status, work };
  for (let moved = true; moved;) {
    moved = false;
    for (let cell = 0; cell < grid.length; cell++) {
      if (grid[cell] !== UNKNOWN) continue;
      const a = trial(p, grid, cell, FILLED, budget - work);
      work += a.work;
      if (a.status === 'solved') {
        grid.set(a.grid);
        return { status: 'solved', work };
      }
      const b = trial(p, grid, cell, EMPTY, budget - work);
      work += b.work;
      if (work > budget) return { status: 'stuck', work };
      if (b.status === 'solved' && a.status === 'contradiction') {
        grid.set(b.grid);
        return { status: 'solved', work };
      }
      if (a.status === 'contradiction' && b.status === 'contradiction') {
        return { status: 'contradiction', work };
      }
      let changed = false;
      if (a.status === 'contradiction') {
        grid.set(b.grid);
        changed = true;
      } else if (b.status === 'contradiction') {
        grid.set(a.grid);
        changed = true;
      } else {
        for (let i = 0; i < grid.length; i++) {
          if (grid[i] === UNKNOWN && a.grid[i] !== UNKNOWN && a.grid[i] === b.grid[i]) {
            grid[i] = a.grid[i];
            changed = true;
          }
        }
        if (changed) {
          const rr = lineSolve(p, grid, budget - work);
          work += rr.work;
          if (rr.status !== 'stuck') return { status: rr.status, work };
        }
      }
      if (changed) moved = true;
    }
  }
  return { status: 'stuck', work };
}

// ---------------------------------------------------------------------------
// Depth-first search: propagation (optionally probing) at every node, branch
// on the first unknown cell of the line with the fewest unknown cells.
// ---------------------------------------------------------------------------

function branchCell(p, grid) {
  const { width: W, height: H } = p;
  let best = -1;
  let bestCount = Infinity;
  for (let y = 0; y < H; y++) {
    let n = 0;
    let first = -1;
    for (let x = 0; x < W; x++) {
      if (grid[y * W + x] === UNKNOWN) {
        n++;
        if (first < 0) first = y * W + x;
      }
    }
    if (n > 0 && n < bestCount) { bestCount = n; best = first; }
  }
  for (let x = 0; x < W; x++) {
    let n = 0;
    let first = -1;
    for (let y = 0; y < H; y++) {
      if (grid[y * W + x] === UNKNOWN) {
        n++;
        if (first < 0) first = y * W + x;
      }
    }
    if (n > 0 && n < bestCount) { bestCount = n; best = first; }
  }
  return best;
}

function search(p, opts) {
  const budget = opts.budget;
  const useProbe = opts.probing;
  let work = 0;
  let out = false;
  let solution = null;
  const settle = (grid) => {
    const r = useProbe ? probe(p, grid, budget - work) : lineSolve(p, grid, budget - work);
    work += r.work;
    if (work > budget) out = true;
    return r.status;
  };
  const visit = (grid) => {
    if (out || solution) return;
    const status = settle(grid);
    if (out || status === 'contradiction') return;
    if (status === 'solved') {
      solution = grid;
      return;
    }
    const cell = branchCell(p, grid);
    for (const v of [FILLED, EMPTY]) {
      const g = grid.slice();
      g[cell] = v;
      visit(g);
      if (out || solution) return;
    }
  };
  visit(new Int8Array(p.width * p.height));
  return { solution, work, complete: !out };
}

// ---------------------------------------------------------------------------
// Per-puzzle driver: exact solver inside a work budget; on failure the
// partial grid (unknowns as empty) is returned so the answer is always
// in the required format.
// ---------------------------------------------------------------------------

function solvePuzzle(p, budget) {
  const cells = p.width * p.height;
  // 1. Propagation alone.
  const grid = new Int8Array(cells);
  const first = lineSolve(p, grid, budget);
  if (first.status === 'solved') return { grid, solved: true, work: first.work, method: 'lines' };
  if (first.status === 'contradiction') return { grid, solved: false, work: first.work, method: 'lines' };
  let work = first.work;
  // 2. Probing + DFS for puzzles where probing can bite (small/medium).
  //    For the largest puzzles probing fixes almost nothing, so the DFS
  //    gets a small budget and the remaining work goes to local search.
  const probing = cells <= 2600;
  const r = search(p, { budget: budget - work, probing });
  work += r.work;
  if (r.solution) return { grid: r.solution, solved: true, work, method: probing ? 'probe+dfs' : 'dfs' };
  // 3. Unfinished: keep the best partial grid we have (the propagated one).
  //    Unknown cells are written as '.' by gridText, so the answer is
  //    always in format.
  return { grid, solved: false, work, method: probing ? 'probe+dfs' : 'dfs' };
}

// ---------------------------------------------------------------------------
// Main: solve every puzzle in /input, cheapest first, write /output.
// Work budgets are per puzzle, scaled by size, and counted in line solves.
// ---------------------------------------------------------------------------

const I = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const O = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';

const ids = readdirSync(I).sort();
const puzzles = ids.map((id) => ({
  id,
  p: readPuzzle(readFileSync(join(I, id, 'puzzle.txt'), 'utf8')),
}));
// Cheapest first so a hard puzzle can never starve the easy points.
puzzles.sort((a, b) => (a.p.width * a.p.height) - (b.p.width * b.p.height));

for (const { id, p } of puzzles) {
  const cells = p.width * p.height;
  // Work budget by size: small puzzles need almost nothing; medium ones
  // need the probe+DFS budget; the largest get a small exact budget and
  // rely on the local-search phase (below) if it is enabled.
  let budget;
  if (cells <= 900) budget = 20000;
  else if (cells <= 2600) budget = 300000;
  else budget = 30000;
  const r = solvePuzzle(p, budget);
  mkdirSync(join(O, id), { recursive: true });
  writeFileSync(join(O, id, 'solution.txt'), gridText(p, r.grid));
}
