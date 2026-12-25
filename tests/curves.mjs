// node tests/curves.mjs <keys.f8 from the authors' encoder> <scene>
import { readFileSync } from 'node:fs';
import { grid, key, serialize, CURVES } from '../site/js/curves.js';
const [ref, name] = process.argv.slice(2), at = f => new URL(`../site/data/${name}.${f}`, import.meta.url);
const d = JSON.parse(readFileSync(at('json'))), b = readFileSync(at('bin')), r = readFileSync(ref);
const s = { ...d, pos: new Uint16Array(b.buffer.slice(b.byteOffset, b.byteOffset + d.n * 6)) }, K = new Float64Array(r.buffer.slice(r.byteOffset, r.byteOffset + r.length));
const { g, bits } = grid(s);
let bad = 0;
Object.keys(CURVES).forEach((c, j) => {
  let ok = 0;
  for (let i = 0; i < d.n; i++) ok += key(c, g[i * 3], g[i * 3 + 1], g[i * 3 + 2], bits) === K[j * d.n + i];
  const t = performance.now(); serialize(g, bits, c);
  console.log(name, c, `${ok}/${d.n} keys equal`, `sorted in ${(performance.now() - t).toFixed(0)} ms`); bad += ok !== d.n;
});
process.exit(bad ? 1 : 0);
