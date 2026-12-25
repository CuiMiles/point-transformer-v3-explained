// Charts and tables filled from data/results.json, which experiments/collect.py writes from the raw outputs.
import { lines, bars, dots } from './charts.js';
import { still, onScreen } from './gl.js';
const $ = s => document.querySelector(s), pc = v => (v * 100).toFixed(1), num = v => v.toLocaleString('en');
const BLUE = '#1f5eff', RUST = '#c2410c', ms = v => v >= 1000 ? `${(v / 1000).toFixed(1)} s` : v >= 100 ? `${v.toFixed(0)} ms` : `${v.toFixed(1)} ms`;

// Reported in the paper, not measured here: ScanNet validation mIoU (Table 5, trained from scratch), inference time and memory (Table 11).
export const MODELS = [['PTv3', 61, 77.5, 5.2], ['PTv2', 191, 75.4, 18.2], ['OctFormer', 86, 75.7, 12.5], ['Swin3D', 456, 76.4, 8.8], ['MinkUNet', 90, 72.2, 4.7]];

export async function results() {
  dots($('#c-models'), { x: [0, 560], y: [71, 78.4], yticks: [72, 74, 76, 78], xticks: [0, 100, 200, 300, 400, 500], ylab: 'mIoU, more is better', xlab: 'Time for one scan in ms, less is better', rows: MODELS.map(([n, x, y], i) => [n, x, y, `${y}, ${x} ms`, !i, n === 'OctFormer' ? 21 : 0]) });
  const d = await fetch('data/results.json').then(r => r.json()), S = d.s3dis, N = d.nuscenes;
  document.querySelectorAll('[data-r]').forEach(e => { const v = e.dataset.r.split('.').reduce((o, k) => o?.[k], d); if (v != null) e.textContent = e.dataset.f === 'ms' ? ms(v) : pc(v); });
  const two = (box, key, xs, o) => box && lines(box, { ylab: 'mIoU', y: [0, .8], ticks: [0, .2, .4, .6, .8], fmt: v => `${Math.round(v * 100)}%`, tipfmt: v => `${pc(v)}%`, right: 74, h: 250, x: xs, ...o,
    series: [{ name: 'Rooms', col: BLUE, v: xs.map(x => S[key(x)]?.miou ?? null) }, { name: 'Streets', col: RUST, v: xs.map(x => N[key(x)]?.miou_present ?? null) }] });
  two($('#c-keep'), x => x === 100 ? 'order_shuffle' : 'keep_' + String(x / 100).replace(/^0/, ''), [2, 5, 10, 25, 50, 100], { log: true, xlab: 'Points kept', xfmt: v => v + '%' });
  two($('#c-tilt'), x => x ? 'tilt_' + x : 'order_shuffle', [0, 5, 10, 20, 45, 90], { xlab: 'Scene tipped over by', xfmt: v => v + '°' });
  two($('#c-rotz'), x => x ? 'rotz_' + x : 'order_shuffle', [0, 15, 30, 45, 90], { xlab: 'Scene turned on the floor by', xfmt: v => v + '°' });
  two($('#c-patch'), x => 'patch_' + x, [16, 32, 64, 128, 256, 1024, 4096], { log: true, xlab: 'Points in a group', y: [.4, .8], ticks: [.4, .5, .6, .7, .8] });
  const row = (box, list) => box && list.every(r => r[1] != null) && bars(box, { rows: list.map(([n, v], i) => [n, v, null, !i]), max: 1, fmt: v => pc(v) });
  row($('#c-rooms'), [['Unchanged', S.order_shuffle?.miou], ['Z-order curve only', S.order_z?.miou], ['Hilbert curve only', S.order_hilbert?.miou], ['All points painted grey', S.grey?.miou], ['Corrected model code', S.fixed?.miou]]);
  row($('#c-streets'), [['Unchanged', N.order_shuffle?.miou_present], ['Z-order curve only', N.order_z?.miou_present], ['Hilbert curve only', N.order_hilbert?.miou_present], ['Corrected model code', N.fixed?.miou_present]]);
  const L = d.latency; if (!L) return;
  // race: both bars run at the measured speed, slowed down by the same factor
  const K = L.knn, R = $('#race'), A = R.querySelector('.a'), B = R.querySelector('.b'), inp = R.querySelector('input');
  let i = K.findIndex(k => k.n >= 1e5), t = 0; inp.max = K.length - 1; inp.value = i;
  const put = (e, t, T, slow) => { e.querySelector('i').style.width = Math.min(100, t / slow * 100 / T) + '%'; e.querySelector('b').textContent = ms(Math.min(t / slow, e.ms)); };
  const paint = () => { const k = K[i], T = Math.max(k.knn, k.four), slow = 3600 / T; for (const [e, v] of [[A, k.knn], [B, k.four]]) { e.ms = v; put(e, Math.min(t, v * slow), T, slow); e.classList.toggle('done', t >= v * slow); } const q = k.knn / k.four; R.querySelector('.ratio').textContent = q < 1 ? 'For a scan this small, searching is still faster' : `Sorting is ${q.toFixed(q < 10 ? 1 : 0)} times faster`; R.querySelector('.ratio').style.opacity = t >= 3600 ? 1 : 0; };
  const go = () => { t = still ? 1e6 : 0; R.querySelector('output').textContent = num(K[i].n); inp.setAttribute('aria-valuetext', `${num(K[i].n)} points`); paint(); };
  inp.oninput = () => { i = +inp.value; go(); }; R.querySelector('button').onclick = go;
  onScreen(R, dt => { if (t < 3700) { t += dt * 1000; paint(); } }, go);
  const P = L.parts.scannet, tot = Object.values(P.ms).reduce((a, b) => a + b), parts = Object.entries(P.ms).sort((a, b) => b[1] - a[1]);
  bars($('#parts'), { rows: parts.map(([k, v]) => [k, v / tot, null, k === 'Sorting along curves']), fmt: v => `${(v * 100).toFixed(0)}%` });
}
