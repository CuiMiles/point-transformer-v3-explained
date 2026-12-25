import { hero } from './hero.js';
import { arch } from './arch.js';
import { explorer } from './explorer.js';
import { attend } from './attention.js';
import { street } from './street.js';
import { results } from './results.js';
const $ = s => document.querySelector(s), page = window.page = {};
const fail = (box, e) => { console.error(e); box.classList.add('failed'); };
const qs = new URLSearchParams(location.search);
try { const h = page.hero = hero(); h.show(qs.get('scene') ?? 'living').catch(e => fail($('#hero'), e)); if (qs.has('t')) h.at(+qs.get('t'), qs.get('s')); } catch (e) { fail($('#hero'), e); }
// the heavier exhibits load when the reader comes near them
const near = new IntersectionObserver(es => es.forEach(e => { if (!e.isIntersecting) return; near.unobserve(e.target); const k = e.target.id; ({ network: arch, neighbours: explorer, attention: attend, street })[k](e.target).then(v => { page[k] = v; e.target.classList.add('ready'); }).catch(x => fail(e.target, x)); }), { rootMargin: '700px' });
['network', 'neighbours', 'attention', 'street'].forEach(i => near.observe(document.getElementById(i)));
results().catch(e => console.error(e));
const v = $('video'); if (v) v.addEventListener('play', () => v.classList.add('played'), { once: true });
$('#copy').onclick = async e => { const b = e.currentTarget; try { await navigator.clipboard.writeText($('#bib').textContent); b.textContent = 'Copied'; } catch { getSelection().selectAllChildren($('#bib')); b.textContent = 'Selected: press Ctrl+C'; } setTimeout(() => { b.textContent = 'Copy BibTeX'; }, 2200); };
