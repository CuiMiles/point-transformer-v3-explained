// node tests/groups.mjs: the groups the page builds must be the groups the released model attended in
import { readFileSync } from 'node:fs';
import { grid, serialize, CURVES } from '../site/js/curves.js';
import { cells } from '../site/js/scene.js';
const D = new URL('../site/data/', import.meta.url), C = Object.keys(CURVES); let bad = 0;
for (const name of ['living', 'bedroom', 'kitchen', 'dining', 'street']) {
  const m = JSON.parse(readFileSync(new URL(name + '.json', D))), ab = f => { const b = readFileSync(new URL(`${name}.${f}`, D)); return b.buffer.slice(b.byteOffset, b.byteOffset + b.length); };
  const s = { ...m, pos: new Uint16Array(ab('bin'), 0, m.n * 3) }, st = ab('st'), at = ab('att'), ranks = {}; s.grid = grid(s);
  let full = 0, same = 0, unique = true;
  for (const a of s.attention) {
    const t = s.stages[a.stage], pos = t.own ? new Uint16Array(st.slice(t.at, t.at + t.n * 6)) : s.pos, b = s.attention.filter(x => x.stage === a.stage && x.query === a.query).indexOf(a);
    const g = cells(s, pos, a.stage), k = `${a.stage}/${b % 4}`;
    if (!ranks[k]) { ranks[k] = serialize(g, s.grid.bits - a.stage, C[b % 4]).rank; const u = new Set(); for (let i = 0; i < t.n; i++) u.add(g[i * 3] * 2 ** 20 + g[i * 3 + 1] * 2 ** 10 + g[i * 3 + 2]); unique &&= u.size === t.n; }
    const r = ranks[k], G = Math.floor(r[s.queries[a.query].at[a.stage]] / 1024), ids = new Uint32Array(at, a.at, a.n), whole = (G + 1) * 1024 <= t.n;
    if (!whole) continue;   // the model fills an incomplete last group with points of the group before
    full++; same += ids.every(i => Math.floor(r[i] / 1024) === G);
  }
  console.log(name, `${same}/${full} full groups identical`, unique ? 'one point per cell' : 'CELLS SHARED'); bad += same !== full || !unique;
}
process.exit(bad ? 1 : 0);
