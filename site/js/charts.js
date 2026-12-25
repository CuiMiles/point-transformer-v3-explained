// Small SVG charts: lines with a shared hover readout, and labelled bars.
const NS = 'http://www.w3.org/2000/svg', esc = s => String(s).replace(/&/g, '&amp;').replace(/</g, '&lt;');
export function lines(box, o) {
  o = { ...o, series: o.series.filter(s => s.v.some(v => v != null)) };
  if (!o.series.length) return { mark() {} };
  const W = o.w ?? 460, H = o.h ?? 270, L = 46, R = o.right ?? 112, T = 14, B = 42, X = o.x, lx = v => o.log ? Math.log2(v) : v, x0 = lx(X[0]), x1 = lx(X[X.length - 1]);
  const px = v => L + (lx(v) - x0) / (x1 - x0) * (W - L - R), py = v => T + (o.y[1] - v) / (o.y[1] - o.y[0]) * (H - T - B), fmt = o.fmt ?? (v => v), xf = o.xfmt ?? (v => v.toLocaleString('en'));
  // name labels at line ends, pushed apart when they would touch
  const ends = o.series.map((s, i) => { const k = s.v.findLastIndex(v => v != null); return { i, y: py(s.v[k]), x: px(X[k]) }; }).sort((a, b) => a.y - b.y);
  for (let i = 1; i < ends.length; i++) if (ends[i].x === ends[i - 1].x) ends[i].y = Math.max(ends[i].y, ends[i - 1].y + 16);
  ends.forEach(e => { if (e.x < W - R - 1) { e.y -= 15; e.x -= 26; } });
  const over = ends.length ? Math.max(0, ends[ends.length - 1].y - (H - B)) : 0; ends.forEach(e => e.y -= over);
  box.innerHTML = `<div class="chart"><svg viewBox="0 0 ${W} ${H}" role="img" aria-label="${esc(o.label ?? `${o.ylab} against ${o.xlab}`)}">
  ${o.ticks.map(t => `<line class="g" x1="${L}" x2="${W - R}" y1="${py(t)}" y2="${py(t)}"/><text x="${L - 8}" y="${py(t) + 4}" text-anchor="end">${fmt(t)}</text>`).join('')}
  ${(o.xticks ?? X.filter((_, i) => X.length < 7 || i % 2 === 0)).map(t => `<text x="${px(t)}" y="${H - B + 18}" text-anchor="middle">${xf(t)}</text>`).join('')}
  <text class="ax" x="${(L + W - R) / 2}" y="${H - 5}" text-anchor="middle">${esc(o.xlab)}</text>
  <line class="now" y1="${T}" y2="${H - B}" x1="-9" x2="-9"/><line class="cross" y1="${T}" y2="${H - B}" x1="-9" x2="-9"/>
  ${o.series.map(s => { const p = s.v.map((v, i) => v == null ? null : [px(X[i]), py(v)]).filter(Boolean); return `<path d="M${p.map(a => a.map(v => v.toFixed(1)).join(' ')).join('L')}" fill="none" stroke="${s.col}" stroke-width="2.2" stroke-linejoin="round"${s.dash ? ' stroke-dasharray="5 4"' : ''}/>${s.dots === false ? '' : p.map(a => `<circle cx="${a[0]}" cy="${a[1]}" r="3.4" fill="${s.col}" stroke="#fff" stroke-width="1.4"/>`).join('')}`; }).join('')}
  ${ends.map(e => `<text class="n" x="${e.x + 9}" y="${e.y + 4}">${esc(o.series[e.i].name)}</text>`).join('')}
  </svg><div class="tip" hidden></div></div>`;
  const svg = box.querySelector('svg'), tip = box.querySelector('.tip'), cross = box.querySelector('.cross'), now = box.querySelector('.now');
  const hide = () => { tip.hidden = true; cross.setAttribute('x1', -9); cross.setAttribute('x2', -9); };
  svg.onpointermove = e => {
    const r = svg.getBoundingClientRect(), x = (e.clientX - r.left) / r.width * W; let k = 0; X.forEach((v, i) => { if (Math.abs(px(v) - x) < Math.abs(px(X[k]) - x)) k = i; });
    cross.setAttribute('x1', px(X[k])); cross.setAttribute('x2', px(X[k])); tip.hidden = false;
    tip.innerHTML = `<b>${esc(o.xname ?? o.xlab)}: ${xf(X[k])}</b>` + o.series.map(s => s.v[k] == null ? '' : `<span><i style="background:${s.col}"></i>${esc(s.name)}<em>${(o.tipfmt ?? fmt)(s.v[k])}</em></span>`).join('');
    const left = px(X[k]) / W * r.width; tip.style.left = Math.min(Math.max(0, left + 12 + tip.offsetWidth > r.width ? left - tip.offsetWidth - 12 : left + 12), r.width - tip.offsetWidth) + 'px';
  };
  svg.onpointerleave = hide;
  return { mark: v => { now.setAttribute('x1', px(v)); now.setAttribute('x2', px(v)); } };
}
// one named dot per model: rows are [name, x, y, note, strong?, lift?]; lift moves a label up, away from the next dot
export function dots(box, o) {
  const draw = () => {
    const W = Math.min(520, Math.max(320, box.clientWidth || 520)), H = 330, L = 34, R = 10, T = 30, B = 44, px = v => L + (v - o.x[0]) / (o.x[1] - o.x[0]) * (W - L - R), py = v => T + (o.y[1] - v) / (o.y[1] - o.y[0]) * (H - T - B);
    box.innerHTML = `<div class="chart"><svg viewBox="0 0 ${W} ${H}" style="max-width:${W * 1.25}px" role="img" aria-label="${esc(o.rows.map(r => `${r[0]}: ${r[2]} mIoU, ${r[1]} ms`).join('; '))}">
    <text x="0" y="12">${esc(o.ylab)}</text>
    ${o.yticks.map(t => `<line class="g" x1="${L}" x2="${W - R}" y1="${py(t)}" y2="${py(t)}"/><text x="${L - 8}" y="${py(t) + 4}" text-anchor="end">${t}</text>`).join('')}
    ${o.xticks.map(t => `<text x="${px(t)}" y="${H - B + 19}" text-anchor="middle">${t}</text>`).join('')}
    <text class="ax" x="${(L + W - R) / 2}" y="${H - 5}" text-anchor="middle">${esc(o.xlab)}</text>
    ${o.rows.map(([n, x, y, note, on, lift = 0]) => { const end = px(x) > W * .7, tx = px(x) + (end ? -13 : lift ? 9 : 14), ty = py(y) - lift, at = `x="${tx}"${end ? ' text-anchor="end"' : ''}`; return `<circle cx="${px(x)}" cy="${py(y)}" r="${on ? 9 : 6.5}" fill="${on ? '#1f5eff' : '#8a94a6'}" stroke="#fff" stroke-width="2"/><text class="n${on ? ' big' : ''}" ${at} y="${ty}">${esc(n)}</text><text ${at} y="${ty + 15}">${esc(note)}</text>`; }).join('')}
    </svg></div>`;
  };
  draw(); let w = box.clientWidth; new ResizeObserver(() => { if (Math.abs(box.clientWidth - w) > 8) { w = box.clientWidth; draw(); } }).observe(box);
}
// rows: [label, value, note?, strong?]
export function bars(box, o) {
  const max = o.max ?? Math.max(...o.rows.map(r => r[1]));
  box.innerHTML = `<div class="bars">${o.rows.map(([n, v, note, on]) => `<div class="row${on ? ' on' : ''}"><span>${n}</span><div class="track"><i style="width:${(v / max * 100).toFixed(2)}%"></i></div><b>${(o.fmt ?? (x => x))(v)}</b>${note ? `<small>${note}</small>` : ''}</div>`).join('')}</div>`;
}
