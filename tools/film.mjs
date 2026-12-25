// Records the walkthrough film from the real page, frame by frame on a virtual clock.
// node tools/film.mjs <segment|all> <out dir> [base url]     then tools/film.sh joins the parts
import { chromium } from 'playwright';
import { spawn } from 'node:child_process';
import { mkdirSync } from 'node:fs';
const FPS = 30, [want = 'all', out = 'film', base = 'http://127.0.0.1:8766/'] = process.argv.slice(2);
// name: [seconds, section, [[time, code], ...], per-frame code]
const SEG = {
  a_open: [21, 'hero', [], 'page.hero.at(Math.min(21.2, T * 1.02), T < 17.5 ? .5 : .5 - .3 * Math.sin((T - 17.5) * 1.6))'],
  a_why: [8.5, 'idea', []],
  b1_in: [5.9, 'network', [[0, "page.network.pace(1.6);page.network.from('input','show',0)"]]],
  b2_block: [23.2, 'network', [[0, "page.network.pace(1.355);page.network.from('enc2','cpe',5.9)"]]],
  b3_out: [11.6, 'network', [[0, "page.network.pace(1.6);page.network.from('enc2','merge',29.1)"]]],
  c_near: [13, 'neighbours', [[2.6, 'page.neighbours.set({si:4})'], [4.2, 'page.neighbours.set({si:2})'], [5.6, 'page.neighbours.set({near:true})'], [8, "page.neighbours.set({curve:'z'})"], [9.6, "page.neighbours.set({curve:'hilbert'})"], [11, "page.neighbours.set({curve:'all'})"]]],
  d_race: [9, 'speed', [[4.6, "const i = document.querySelector('#npts'); i.value = 5; i.dispatchEvent(new Event('input', { bubbles: true })); i.dispatchEvent(new Event('change', { bubbles: true }))"]]],
  e_look: [11.5, 'attention', [[0, 'page.attention.set(0,0,0)'], [2, 'page.attention.set(1,0,0)'], [4, 'page.attention.set(2,0,1)'], [6, 'page.attention.set(3,0,3)'], [8.5, 'page.attention.set(4,0,1)']]],
  f_street: [9, 'street', [[3.4, "page.street.show('truth')"], [6, "page.street.show('error')"]]],
  g_limits: [6.5, 'limits', []],
  h_end: [4, 'end', []],
};
const CSS = `html{scroll-padding:0!important;scroll-behavior:auto!important}.bar,.skip-link,footer,.block,#scenes,#count{display:none!important}main>section{display:none}main>section.show{display:block}
section.s.show{padding-top:2.6rem!important;height:810px;overflow:hidden}#hero{height:810px;min-height:0}.lead{max-width:60rem!important;margin-top:.7rem!important}.net,.ex,.two,.four{margin-top:1.4rem!important}.stage3d{height:590px!important}
#network .lead,.net+.note,.pause{display:none!important}#network.show{padding-top:1.7rem!important}.net{margin-top:1.1rem!important;grid-template-rows:repeat(5,6.75rem) 6.75rem!important;row-gap:.4rem!important}#idea.show{zoom:1.18;height:686px}#speed.show{zoom:1.12;height:723px}#attention .panel{zoom:.9}#limits.show{zoom:1.22;height:664px}#limits .lead{display:none}.four figure:nth-child(n+5){display:none}.four{gap:1rem 4rem!important}.four figcaption{display:none}.four .chart{max-width:470px}.four figure h3{margin-bottom:.2rem}
#end.show{display:grid!important;place-content:center;text-align:center;height:810px;padding:0!important;gap:1rem}#end h2{font-size:4rem}#end p{font-size:1.3rem;color:#565d6b}`;
const b = await chromium.launch({ args: ['--use-angle=swiftshader', '--enable-unsafe-swiftshader', '--ignore-gpu-blocklist'] });
mkdirSync(out, { recursive: true });
for (const [name, [sec, id, cues, each]] of Object.entries(SEG)) {
  if (want !== 'all' && !want.split(',').includes(name)) continue;
  const p = await b.newPage({ viewport: { width: 1440, height: 810 }, deviceScaleFactor: 4 / 3 });
  p.on('pageerror', e => console.log(name, 'ERR', e.message));
  await p.addInitScript(() => { let now = 0, q = []; performance.now = () => now; window.requestAnimationFrame = f => q.push(f); window.tick = ms => { now += ms; const r = q; q = []; r.forEach(f => f(now)); }; });
  await p.goto(base); await p.addStyleTag({ content: CSS });
  await p.evaluate(id => {
    if (id === 'end') document.querySelector('main').insertAdjacentHTML('beforeend', '<section class="s" id="end"><h2>Point Transformer V3</h2><p>Every scan, feature and attention map in this film comes from the released model.</p><p>Paper: arxiv.org/abs/2312.10035</p></section>');
    document.getElementById(id).classList.add('show'); scrollTo(0, 0);
  }, id);
  const step = ms => p.evaluate(ms => tick(ms), ms);
  if (['network', 'neighbours', 'attention', 'street'].includes(id)) await p.waitForFunction(i => { tick(0); return !!page[i]; }, id, { timeout: 25000, polling: 100 });
  else if (id === 'hero') await p.waitForFunction(() => { tick(0); return document.querySelector('#hero').dataset.ready; }, null, { timeout: 25000, polling: 100 });
  await p.waitForTimeout(500);
  const ff = spawn('ffmpeg', ['-v', 'error', '-y', '-f', 'image2pipe', '-c:v', 'mjpeg', '-r', FPS, '-i', '-', '-c:v', 'libx264', '-crf', '17', '-preset', 'medium', '-pix_fmt', 'yuv420p', '-r', FPS, `${out}/${name}.mp4`], { stdio: ['pipe', 'inherit', 'inherit'] });
  const n = Math.round(sec * FPS * +(process.env.PART || 1)), todo = [...cues], t0 = Date.now();
  for (let i = 0; i < n; i++) {
    const T = i / FPS;
    while (todo.length && todo[0][0] <= T) await p.evaluate(todo.shift()[1]);
    if (each) await p.evaluate(`{const T=${T};${each}}`);
    await step(1000 / FPS);
    const im = await p.screenshot({ type: 'jpeg', quality: 95 });
    if (!ff.stdin.write(im)) await new Promise(r => ff.stdin.once('drain', r));
  }
  ff.stdin.end(); await new Promise(r => ff.on('close', r));
  console.log(name, n, 'frames', ((Date.now() - t0) / n).toFixed(0), 'ms each'); await p.close();
}
await b.close();
