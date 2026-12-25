// node tests/numbers.mjs [text of the paper, from pdftotext or similar]
// Every number in the page's text is compared with data/results.json, data/neighbours.json or the paper.
import { readFileSync } from 'node:fs';
const at = f => new URL(`../site/${f}`, import.meta.url), html = readFileSync(at('index.html'), 'utf8').replace(/&nbsp;/g, ' '), js = readFileSync(at('js/results.js'), 'utf8');
const { s3dis: S, nuscenes: N, latency: L } = JSON.parse(readFileSync(at('data/results.json'))), r = k => S[k].miou * 100, n = k => N[k].miou_present * 100, base = [r('order_shuffle'), n('order_shuffle')];
const paper = process.argv[2] && readFileSync(process.argv[2], 'utf8').replace(/\s+/g, ' ');
let bad = 0, count = 0;
const say = (ok, what, more = '') => { count++; if (!ok) bad++; console.log(ok ? 'ok  ' : 'BAD ', what, more); };
// text on the page, and what the data says it must be
const text = (re, ...want) => { const m = html.match(re); say(m && want.every((w, i) => m[i + 1] === String(w)), re.source, m ? `page ${m.slice(1)} data ${want}` : 'not found on the page'); };
const p100 = L.forward.find(f => f.n === 100000) ?? L.forward.find(f => f.n >= 9e4), p200 = L.forward.find(f => f.n >= 1.9e5);
text(/A whole pass takes (\d+) ms, or (\d+) ms for 200,000/, Math.round(p100.ms), Math.round(p200.ms));
text(/At 10° rooms lose (\d+) points and streets (\d+)/, Math.round(base[0] - r('tilt_10')), Math.round(base[1] - n('tilt_10')));
text(/Cut to 16 points, the size used in PTv2, rooms lose (\d+) points and streets (\d+)/, Math.round(base[0] - r('patch_16')), Math.round(base[1] - n('patch_16')));
say([r('tilt_20') / base[0], n('tilt_20') / base[1]].every(v => v > .4 && v < .6), 'At 20° about half of the score is gone', [r('tilt_20') / base[0], n('tilt_20') / base[1]].map(v => v.toFixed(2)));
say(['15', '30', '45', '90'].every(a => Math.abs(r('rotz_' + a) - base[0]) < 2 && Math.abs(n('rotz_' + a) - base[1]) < 2), 'turning moves the score by less than two points');
say(Math.abs(base[0] - r('keep_.5') - .5) < .15, 'rooms lose half a point with half of the points', (base[0] - r('keep_.5')).toFixed(2));
say(base[0] - r('order_z') < 1.3 && base[0] - r('order_hilbert') < 1.3, 'a single curve costs only about one point', [base[0] - r('order_z'), base[0] - r('order_hilbert')].map(v => v.toFixed(2)));
say(S.full.items === 68 && N.full.items === 81, '68 rooms and 81 sweeps');
if (paper) {
  const has = (what, s) => say(paper.includes(s), what, `"${s}"`);
  has('54% (Figure 2)', 'occupy a total of 54% of forward time'); has('44 ms, 1.2 GB (Table 1)', 'PTv3 / 1024 (ours) 46.2M 119ms 3.3G 44ms 1.2G'); has('146 ms, 12.3 GB (Table 1)', 'PTv2 / 16 [90] 12.8M 213ms 10.3G 146ms 12.3G');
  const M = [...js.matchAll(/\['(\w+)', (\d+), ([\d.]+), ([\d.]+)\]/g)].slice(0, 5); say(M.length === 5, 'five models in the chart');
  for (const [, name, ms, miou, gb] of M) { const e = paper.slice(paper.indexOf('Indoor Efficiency'), paper.indexOf('Table 11.')), t = paper.slice(paper.indexOf('Indoor Sem. Seg.'), paper.indexOf('Table 5. Indoor')); say(new RegExp(`${name}[^M]*?[\\d.]+M \\d+ms [\\d.]+G ${ms}ms ${gb}G`).test(e) && new RegExp(`◦ ?${name} (\\[\\d+\\]|\\(Ours\\)) ${miou} `).test(t), `${name}: ${ms} ms, ${gb} GB, ${miou} mIoU (Tables 5 and 11)`); }
  has('78.6 with joint training', '• PTv3 (Ours) 78.6'); has('80.4 on nuScenes', '80.4');
}
console.log(count - bad, 'of', count, 'agree'); process.exit(bad ? 1 : 0);
