// One LiDAR sweep: prediction, human labels, and where the two differ.
import { Cloud } from './cloud.js';
import { load, nice } from './scene.js';
export async function street(root) {
  const $ = q => root.querySelector(q), s = await load('street'), cl = new Cloud($('canvas')), n = s.n, col = new Uint8Array(n * 4);
  cl.cam.aim(s, [.98, .95]); cl.shade = 1; cl.points('scene', s.pos, null, s.voxel * 4.5, s.ctr);
  let view = 'pred', bad = 0, known = 0;
  for (let i = 0; i < n; i++) if (s.gt[i] < 16) { known++; bad += s.gt[i] !== s.cls[i]; }
  const show = v => {
    view = v;
    for (let i = 0; i < n; i++) {
      const c = v === 'truth' ? s.gt[i] : s.cls[i], wrong = s.gt[i] < 16 && s.gt[i] !== s.cls[i], thing = c < 10;
      col.set(v === 'error' ? wrong ? [225, 36, 60, 120] : [206, 213, 224, 60] : c < 16 ? [...s.pal[c], thing ? 100 : 65] : [225, 228, 234, 50], i * 4);
    }
    $('.legend').innerHTML = (v === 'error' ? mark : key).map(([c, n]) => `<li><b style="background:${c}"></b>${n}</li>`).join('');
    cl.paint('scene', col); root.querySelectorAll('[data-v]').forEach(b => b.setAttribute('aria-pressed', b.dataset.v === v));
  };
  const cnt = s.counts.map((c, i) => [c, i]).filter(a => a[0] > 20).sort((a, b) => b[0] - a[0]);
const key = cnt.map(([, i]) => [s.hex[i], nice(s.classes[i])]), mark = [['#e1243c', 'differs from the human label'], ['#ced5e0', 'same as the human label, or not labelled']];
  $('.say').innerHTML = `${n.toLocaleString('en')} points. The model agrees with the human labels on <b>${(100 - bad / known * 100).toFixed(1)}%</b> of them.`;
  root.addEventListener('click', e => { const b = e.target.closest('[data-v]'); if (b) show(b.dataset.v); });
  show('pred');
  return { cl, show };
}
