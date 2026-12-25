// Attention weights the released model really used for a few chosen points, stage by stage.
import { Cloud } from './cloud.js';
import { load, stages, attention, nice, normals } from './scene.js';
const heat = t => { const k = [[214, 224, 242], [140, 176, 255], [31, 94, 255], [8, 28, 120]], x = Math.min(2.999, t * 3), i = Math.floor(x), f = x - i; return [0, 1, 2].map(j => k[i][j] + (k[i + 1][j] - k[i][j]) * f); };
const ORDER = ['Z-order', 'Trans Z-order', 'Hilbert', 'Trans Hilbert'];

export async function attend(root, key = 'living') {
  const $ = q => root.querySelector(q), s = await load(key), [st, at] = await Promise.all([stages(key), attention(key)]);
  const cl = new Cloud($('canvas')); cl.cam.aim(s, [.84, .8]); cl.shade = 1.6;
  const nor = [];
  let stage = 2, q = 0, block = 0;
  $('.queries').innerHTML = s.queries.map((v, i) => `<button type="button" data-q="${i}"><i style="background:${s.hex[v.cls]}"></i>${nice(s.classes[v.cls])}</button>`).join('');
  function update() {
    const t = st[stage], rows = at.filter(a => a.stage === stage && a.query === q); block = Math.min(block, rows.length - 1);
    const a = rows[block], n = t.n, col = new Uint8Array(n * 4), me = s.queries[q].at[stage], r = s.voxel * 2 ** stage;
    cl.points('scene', t.pos, nor[stage] ??= stage ? normals(s, t.pos, stage) : s.nor, r * (stage ? .66 : 1), s.ctr);
    for (let i = 0; i < n; i++) col.set([232, 235, 240, 65], i * 4);
    let sum = 0, run = 0; const w = [...a.w].sort((x, y) => y - x); w.forEach(v => sum += v); let half = 0; while (run < sum / 2) run += w[half++];
    for (let i = 0; i < a.n; i++) { const v = a.w[i] / 255; col.set([...heat(v ** .8), 65], a.ids[i] * 4); }
    cl.paint('scene', col); cl.marker(t.pos.slice(me * 3, me * 3 + 3), Math.max(s.voxel * 2.2, r * .5), s.ctr);
    $('.blocks').innerHTML = rows.map((_, i) => `<button type="button" data-b="${i}" aria-pressed="${i === block}">${i + 1}<span>${ORDER[i % 4]}</span></button>`).join('');
    $('.say').innerHTML = `The marked point (${nice(s.classes[s.queries[q].cls])}) can see <b>${a.n.toLocaleString('en')}</b> of ${n.toLocaleString('en')} points here. Half of its attention goes to <b>${half.toLocaleString('en')}</b> of them.`;
    root.querySelectorAll('[data-q]').forEach(b => b.setAttribute('aria-pressed', +b.dataset.q === q)); root.querySelectorAll('[data-st]').forEach(b => b.setAttribute('aria-pressed', +b.dataset.st === stage));
  }
  root.addEventListener('click', e => { const b = e.target.closest('button'); if (!b) return; if (b.dataset.q) q = +b.dataset.q; else if (b.dataset.st) { stage = +b.dataset.st; block = 0; } else if (b.dataset.b) block = +b.dataset.b; else return; update(); });
  update();
  return { cl, set: (a, b, c = 0) => { stage = a; q = b; block = c; update(); } };
}
