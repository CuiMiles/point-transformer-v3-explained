// Pick a point: which points share its attention group, and how many of its true neighbours are among them?
import { Cloud } from './cloud.js';
import { load } from './scene.js';
import { grid, serialize, CURVES } from './curves.js';
import { still } from './gl.js';
import { lines } from './charts.js';
const SIZES = [16, 32, 64, 128, 256, 512, 1024, 2048, 4096], num = v => v.toLocaleString('en');
const TILE = [[126, 166, 224], [240, 178, 122], [143, 200, 170], [214, 150, 190], [178, 164, 226], [228, 206, 120], [130, 200, 214], [226, 146, 138]];

export async function explorer(root, key = 'living') {
  const $ = q => root.querySelector(q), s = await load(key), { g, bits } = grid(s), n = s.n;
  const cl = new Cloud($('canvas'), { spin: 0 }); cl.cam.aim(s, [.9, .84]);
  cl.points('scene', s.pos, s.nor, s.voxel, s.ctr);
  const ranks = {}, rank = c => ranks[c] ??= serialize(g, bits, c).rank;
  const soft = new Uint8Array(n * 3);
  for (let i = 0; i < n; i++) { const y = .3 * s.rgb[i * 3] + .59 * s.rgb[i * 3 + 1] + .11 * s.rgb[i * 3 + 2]; for (let j = 0; j < 3; j++) soft[i * 3 + j] = 150 + .36 * (y * .8 + s.rgb[i * 3 + j] * .2); }
  // a point on the table that the Hilbert curve separates from half of its neighbours
  let q = key === 'living' ? 46079 : s.queries.find(v => s.classes[v.cls] === 'sofa')?.at[0] ?? 0, curve = 'hilbert', si = 6, all = true, near = false, fly = null;
  const col = new Uint8Array(n * 4);

  function neighbours(q, k = 16) {
    const best = []; let far = 1e18;
    for (let i = 0; i < n; i++) {
      if (i === q) continue;
      const x = s.pos[i * 3] - s.pos[q * 3], y = s.pos[i * 3 + 1] - s.pos[q * 3 + 1], z = s.pos[i * 3 + 2] - s.pos[q * 3 + 2], d = x * x + y * y + z * z;
      if (d < far) { best.push([d, i]); if (best.length > k) { best.sort((a, b) => a[0] - b[0]); best.length = k; far = best[k - 1][0]; } }
    }
    return best.sort((a, b) => a[0] - b[0]).map(v => v[1]);
  }
  function update() {
    const P = SIZES[si], use = curve === 'all' ? Object.keys(CURVES) : [curve], R = use.map(rank), nn = neighbours(q), own = R.map(r => Math.floor(r[q] / P)), base = R[0];
    let size = 0; const dist = [];
    for (let i = 0; i < n; i++) {
      const inn = R.some((r, j) => Math.floor(r[i] / P) === own[j]);
      if (inn) { size++; dist.push(Math.hypot(s.pos[i * 3] - s.pos[q * 3], s.pos[i * 3 + 1] - s.pos[q * 3 + 1], s.pos[i * 3 + 2] - s.pos[q * 3 + 2])); }
      const c = inn ? [31, 94, 255] : all && curve !== 'all' ? TILE[Math.floor(base[i] / P) * 5 % 8] : null;
      for (let j = 0; j < 3; j++) col[i * 4 + j] = c ? inn ? c[j] : c[j] * .55 + soft[i * 3 + j] * .45 : soft[i * 3 + j];
      col[i * 4 + 3] = inn ? 72 : 65;
    }
    const kept = nn.filter(i => R.some((r, j) => Math.floor(r[i] / P) === own[j]));
    nn.forEach(i => col.set(kept.includes(i) ? [255, 196, 40, near ? 72 : 95] : [230, 36, 60, near ? 80 : 110], i * 4));
    col.set([20, 23, 31, near ? 105 : 160], q * 4);
    cl.paint('scene', col);
    dist.sort((a, b) => a - b);
    $('.kept').innerHTML = `<b>${kept.length}</b> of 16`; $('.dots').innerHTML = nn.map(i => `<i class="${kept.includes(i) ? 'y' : 'n'}"></i>`).join('');
    $('.seen').textContent = num(size); $('.reach').textContent = `${(dist[Math.floor(dist.length * .95)] / 65535 * s.ext).toFixed(2)} m`;
    $('output').textContent = num(P); $('input[type=range]').value = si; $('input[type=range]').setAttribute('aria-valuetext', `${P} points`);
    root.querySelectorAll('[data-c]').forEach(b => b.setAttribute('aria-pressed', b.dataset.c === curve));
    $('.every').setAttribute('aria-pressed', all); $('.every').disabled = curve === 'all'; $('.close').setAttribute('aria-pressed', near); chart?.mark(P);
  }
  function focus() {
    const to = near ? [0, 1, 2].map(j => s.pos[q * 3 + j] / 65535) : s.ctr, z = near ? 4.2 : 1;
    const a = [...cl.sets.scene.ctr], za = cl.cam.zoom, t0 = performance.now(), run = fly = {};
    const step = () => { const t = still ? 1 : Math.min(1, (performance.now() - t0) / 900), e = t * t * (3 - 2 * t); if (fly !== run) return; for (const o of Object.values(cl.sets)) o.ctr = cl.ctr = a.map((v, j) => v + (to[j] - v) * e); cl.cam.zoom = za * (z / za) ** e; cl.dirty = true; if (t < 1) requestAnimationFrame(step); };
    step();
  }
  let chart = null;
  const nb = await fetch('data/neighbours.json').then(r => r.json());
  chart = lines($('.nb'), { w: 350, h: 230, right: 98, x: SIZES, log: true, xlab: 'Points in a group', ylab: 'True neighbours kept', fmt: v => `${Math.round(v * 100)}%`, y: [.4, 1], ticks: [.4, .6, .8, 1],
    series: [{ name: 'All four curves', col: '#1f5eff', v: nb.rooms.map(r => r[4]) }, { name: 'Hilbert only', col: '#c2410c', v: nb.rooms.map(r => r[2]) }, { name: 'Z-order only', col: '#5b6270', dash: true, v: nb.rooms.map(r => r[0]) }] });
  cl.onpick = i => { if (i >= 0) { q = i; update(); if (near) focus(); } };
  root.querySelectorAll('[data-c]').forEach(b => b.onclick = () => { curve = b.dataset.c; update(); });
  $('input[type=range]').oninput = e => { si = +e.target.value; update(); };
  $('.every').onclick = () => { all = !all; update(); };
  $('.close').onclick = () => { near = !near; update(); focus(); };
  update();
  return { cl, set: o => { if (o.curve) curve = o.curve; if (o.si != null) si = o.si; if (o.near != null) near = o.near; if (o.q != null) q = o.q; update(); focus(); } };
}
