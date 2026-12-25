// The network as a U around one large view. The view plays what happens inside a stage, on the scan itself:
// every cell, order, group and attention weight is the released model's own (tests/groups.mjs checks the groups).
import { program, Orbit, Target, onScreen, still, clamp, S } from './gl.js';
import { load, stages, attention, normals, cells, cellKey } from './scene.js';
import { serialize, CURVES } from './curves.js';
const SMALL = `layout(location=0)in vec3 a;layout(location=1)in vec3 c;layout(location=2)in vec3 nor;
uniform mat4 V,P;uniform vec3 ctr;uniform float px,r;out vec3 k;out float z;flat out float s;
void main(){vec4 e=V*vec4(a-ctr,1.);vec3 n=mat3(V)*nor;gl_Position=P*e;if(dot(n,-e.xyz)<-.001)gl_Position=vec4(2.,2.,2.,1.);z=-e.z;s=max(1.3,px*r/z);gl_PointSize=s;
k=c*(length(nor)>.2?.86+.18*max(dot(normalize(n),normalize(vec3(.3,.5,.8))),0.):1.);}`;
// a = here, b = the merged point it belongs to, off = where its group goes when the groups are pulled apart, t = place in line
const BIG = `layout(location=0)in vec3 a;layout(location=1)in vec3 b;layout(location=2)in vec3 nor;layout(location=3)in vec3 c0;layout(location=4)in vec3 c1;layout(location=5)in vec3 off;layout(location=6)in float t;
uniform mat4 V,P;uniform vec3 ctr,box;uniform float px,r0,r1,m,ex,sweep,wide,half_,dim;out vec3 k;out float z;flat out float s;
void main(){float q=clamp(m*1.35-.35*t,0.,1.);q=q*q*(3.-2.*q);vec4 e=V*vec4(mix(a,b,q)+off*ex-ctr,1.);vec3 n=mat3(V)*nor;gl_Position=P*e;if(dot(n,-e.xyz)<-.001)gl_Position=vec4(2.,2.,2.,1.);
z=-e.z;s=max(1.5,px*mix(r0,r1,q*q)/z);gl_PointSize=s;
float g=clamp((sweep*(1.+wide)-t)/wide,0.,1.);vec3 c=mix(mix(c0,vec3(.86,.88,.915),dim),c1,g);if(wide<.1)c=mix(c,vec3(.05,.07,.12),.8*exp(-abs(t-sweep)*90.)*step(.001,sweep)*step(sweep,.999));
if(half_>0.){vec3 d=abs(a-box);float w=max(d.x,max(d.y,d.z));c=w<half_/3.?vec3(1.,.42,.1):w<half_?vec3(.12,.37,1.):mix(c,vec3(.88,.9,.93),.72);}
k=c*(length(nor)>.2?.86+.18*max(dot(normalize(n),normalize(vec3(.3,.5,.8))),0.):1.);}`;
const DOT = `in vec3 k;in float z;flat in float s;layout(location=0)out vec4 o;layout(location=1)out float d;
void main(){vec2 q=gl_PointCoord-.5;if(s>2.5&&dot(q,q)>.25)discard;o=vec4(k,1.);d=z;}`;
const LINE = `layout(location=0)in vec3 a;layout(location=1)in vec3 b;layout(location=2)in vec2 t;uniform mat4 V,P;uniform vec3 ctr;uniform vec2 R;uniform float w;out vec2 f;
void main(){vec4 A=P*V*vec4(a-ctr,1.),B=P*V*vec4(b-ctr,1.);vec2 d=normalize((B.xy/B.w-A.xy/A.w)*R+1e-6),n=vec2(-d.y,d.x);int i=gl_VertexID;vec4 p=i<2?A:B;p.xy+=(n*((i&1)==0?-1.:1.)+d*(i<2?-.4:.4))*w*(.45+.55*t.y)/R*p.w;gl_Position=p;f=t;}`;
const INK = 'in vec2 f;uniform float grow,al;uniform vec3 ink;out vec4 o;void main(){if(f.x>grow)discard;float a=al*f.y;o=vec4(ink*a,a);}';

const HEADS = { enc0: 2, enc1: 4, enc2: 8, enc3: 16, enc4: 32, dec3: 16, dec2: 8, dec1: 4, dec0: 4 }, BLOCKS = { enc3: 6 };
const FLOW = ['input', 'enc0', 'enc1', 'enc2', 'enc3', 'enc4', 'dec3', 'dec2', 'dec1', 'dec0', 'output'];
const TILE = [[92, 142, 232], [244, 162, 89], [88, 184, 142], [219, 112, 170], [150, 126, 226], [235, 200, 82], [84, 188, 212], [232, 116, 104]];
const RAMP = [[31, 94, 255], [33, 178, 199], [250, 191, 56], [237, 74, 92]], PALE = [224, 228, 235], names = Object.values(CURVES);
const num = v => v.toLocaleString('en'), mix = (a, b, t) => a + (b - a) * t;
const along = (K, t) => { const x = clamp(t, 0, .9999) * (K.length - 1), i = Math.floor(x); return K[i].map((v, j) => mix(v, K[i + 1][j], x - i)); };
const HEAT = [[205, 217, 240], [140, 176, 255], [31, 94, 255], [8, 28, 120]];

export async function arch(root, key = 'living') {
  const $ = q => root.querySelector(q), cv = $('canvas'), svg = $('svg.wires'), core = $('.big'), cell = Object.fromEntries([...root.querySelectorAll('[data-s]')].map(e => [e.dataset.s, e]));
  const gl = cv.getContext('webgl2', { antialias: false, alpha: false });
  if (!gl) throw Error('no webgl2');
  const [s, st, at] = await Promise.all([load(key), stages(key), attention(key)]);
  const ps = program(gl, SMALL, DOT), pb = program(gl, BIG, DOT), pl = program(gl, LINE, INK), tg = new Target(gl, cv), cam = new Orbit(cv); cam.aim(s);
  const soft = c => { const o = new Uint8Array(c.length); for (let i = 0; i < c.length; i++) o[i] = 255 * mix(1, (c[i] / 255) ** .72, .78); return o; };
  const label = new Uint8Array(s.n * 3); for (let i = 0; i < s.n; i++) label.set(s.pal[s.cls[i]], i * 3);
  const mem = {}, attr = (i, d, n, ty, norm = true) => { const b = gl.createBuffer(); gl.bindBuffer(gl.ARRAY_BUFFER, b); if (d) gl.bufferData(gl.ARRAY_BUFFER, d, gl.STATIC_DRAW); gl.enableVertexAttribArray(i); gl.vertexAttribPointer(i, n, ty, norm, 0, 0); return b; };
  const thin = (a, k) => { if (k === 1) return a; const n = Math.floor(a.length / 3 / k), o = new a.constructor(n * 3); for (let i = 0; i < n; i++) for (let j = 0; j < 3; j++) o[i * 3 + j] = a[i * k * 3 + j]; return o; };

  // stages of the network; the small views show every fourth point of the two finest ones
  const items = [{ name: 'input', pos: s.pos, col: s.rgb, lv: 0 }, ...st.map(t => ({ ...t, col: soft(t.col), lv: +t.name.slice(-1) })), { name: 'output', pos: s.pos, col: label, lv: 0 }].map(t => {
    const n = t.pos.length / 3, nor = mem[t.lv] ??= t.lv ? normals(s, t.pos, t.lv) : s.nor, k = n > 1e5 ? 4 : n > 4e4 ? 2 : 1, va = gl.createVertexArray();
    gl.bindVertexArray(va); attr(0, thin(t.pos, k), 3, gl.UNSIGNED_SHORT); attr(1, thin(t.col, k), 3, gl.UNSIGNED_BYTE); attr(2, thin(nor, k), 3, gl.BYTE);
    return { ...t, n, nor, va, few: Math.floor(n / k), r: s.voxel * 2 ** t.lv * (t.lv ? 1.12 : 1.5), rs: s.voxel * 2 ** t.lv * (t.lv ? 1.12 : 1.5) * Math.sqrt(k) };
  });
  const by = Object.fromEntries(items.map(t => [t.name, t]));
  for (const t of items) cell[t.name].querySelector('small').innerHTML = t.name === 'input' ? `${num(t.n)} points<br>with colour` : t.name === 'output' ? `${num(t.n)} points<br>20 classes` : `${num(t.n)} points<br>${t.ch} channels<br>${BLOCKS[t.name] ?? 2} blocks`;

  // facts about a stage, computed once and only when needed
  const once = {}, keep = (k, f) => once[k] ??= f(), quart = p => p / 65535, at3 = (p, i) => [quart(p[i * 3]), quart(p[i * 3 + 1]), quart(p[i * 3 + 2])];
  const order = (t, b) => keep(`o${t.lv}/${b}`, () => { const o = serialize(cells(s, t.pos, t.lv), s.grid.bits - t.lv, Object.keys(CURVES)[b % 4]), T = new Float32Array(t.n); for (let i = 0; i < t.n; i++) T[i] = o.rank[i] / t.n; return { ...o, T }; });
  const G = t => Math.ceil(t.n / 1024), group = (t, b, i) => Math.floor(order(t, b).rank[i] / 1024);
  const index = t => keep(`i${t.lv}`, () => { const c = cells(s, t.pos, t.lv), m = new Map(); for (let i = 0; i < t.n; i++) m.set(cellKey(c, i), i); return m; });
  const parents = (t, u) => keep(`p${t.lv}`, () => { const c = cells(s, t.pos, t.lv), m = index(u), o = new Uint32Array(t.n); for (let i = 0; i < t.n; i++) o[i] = m.get(cellKey(c, i, 1)) ?? 0; return o; });
  const pull = (t, b) => keep(`x${t.lv}/${b}`, () => {      // each group moves straight away from the middle of the room
    const k = G(t), sum = new Float64Array(k * 4), o = new Int16Array(t.n * 3), dir = [];
    for (let i = 0; i < t.n; i++) { const g = group(t, b, i) * 4; for (let j = 0; j < 3; j++) sum[g + j] += quart(t.pos[i * 3 + j]); sum[g + 3]++; }
    for (let g = 0; g < k; g++) dir.push(k < 2 ? [0, 0, 0] : [0, 1, 2].map(j => (sum[g * 4 + j] / sum[g * 4 + 3] - s.ctr[j]) * (j === 2 ? .75 : .42)));
    for (let i = 0; i < t.n; i++) { const d = dir[group(t, b, i)]; for (let j = 0; j < 3; j++) o[i * 3 + j] = d[j] * 32767; }
    return { o, dir, mid: dir.map((_, g) => [0, 1, 2].map(j => sum[g * 4 + j] / sum[g * 4 + 3])) };
  });
  const asker = t => t.name.startsWith('enc') ? s.queries[2].at[t.lv] : 0;      // a point on the table
  const row = (t, b) => at.filter(a => a.stage === t.lv && a.query === 2)[b];
  const paint = {
    own: t => t.col,
    line: (t, b) => { const c = new Uint8Array(t.n * 3), T = order(t, b).T; for (let i = 0; i < t.n; i++) c.set(along(RAMP, T[i]), i * 3); return c; },
    groups: (t, b) => { const c = new Uint8Array(t.n * 3); for (let i = 0; i < t.n; i++) c.set(TILE[group(t, b, i) * 5 % 8], i * 3); return c; },
    look: (t, b) => { const c = new Uint8Array(t.n * 3), a = row(t, b); for (let i = 0; i < t.n; i++) c.set(PALE, i * 3); for (let i = 0; i < a.n; i++) c.set(along(HEAT, (a.w[i] / 255) ** .7), a.ids[i] * 3); return c; },
    up: (t, u) => { const c = new Uint8Array(t.n * 3), p = parents(t, u); for (let i = 0; i < t.n; i++) for (let j = 0; j < 3; j++) c[i * 3 + j] = u.col[p[i] * 3 + j]; return c; },
  };

  // buffers of the large view
  const va = gl.createVertexArray(); gl.bindVertexArray(va);
  const B = [attr(0, null, 3, gl.UNSIGNED_SHORT), attr(1, null, 3, gl.UNSIGNED_SHORT), attr(2, null, 3, gl.BYTE), attr(3, null, 3, gl.UNSIGNED_BYTE), attr(4, null, 3, gl.UNSIGNED_BYTE), attr(5, null, 3, gl.SHORT), attr(6, null, 1, gl.FLOAT, false)];
  const put = (i, d) => { gl.bindBuffer(gl.ARRAY_BUFFER, B[i]); gl.bufferData(gl.ARRAY_BUFFER, d, gl.DYNAMIC_DRAW); };
  const strand = () => { const o = { va: gl.createVertexArray(), b: gl.createBuffer(), n: 0 }; gl.bindVertexArray(o.va); gl.bindBuffer(gl.ARRAY_BUFFER, o.b); [[0, 3, 0], [1, 3, 12], [2, 2, 24]].forEach(([i, k, f]) => { gl.enableVertexAttribArray(i); gl.vertexAttribPointer(i, k, gl.FLOAT, false, 32, f); gl.vertexAttribDivisor(i, 1); }); return o; };
  const spot = { va: gl.createVertexArray(), b: gl.createBuffer() }; gl.bindVertexArray(spot.va); gl.bindBuffer(gl.ARRAY_BUFFER, spot.b); gl.enableVertexAttribArray(0); gl.vertexAttribPointer(0, 3, gl.FLOAT, false, 0, 0);
  const path = strand(), rays = strand(), frame = strand();
  const fill = (o, q) => { o.n = q.length / 8; gl.bindBuffer(gl.ARRAY_BUFFER, o.b); gl.bufferData(gl.ARRAY_BUFFER, new Float32Array(q), gl.DYNAMIC_DRAW); };
  function lineOf(t, b) {      // a line you can follow: the mean of every few points in line
    const { order: O } = order(t, b), K = Math.max(1, Math.round(t.n / 2400)), Q = [], q = [];
    for (let i = 0; i + K <= t.n; i += K) { const m = [0, 0, 0]; for (let j = i; j < i + K; j++) for (let d = 0; d < 3; d++) m[d] += quart(t.pos[O[j] * 3 + d]) / K; Q.push([...m, i / t.n]); }
    for (let i = 0; i + 1 < Q.length; i++) q.push(...Q[i].slice(0, 3), ...Q[i + 1].slice(0, 3), Q[i][3], 1);
    fill(path, q);
  }
  function raysOf(t, b) {      // arcs to the points that get the most attention
    const a = row(t, b), me = asker(t), g = pull(t, b).dir[group(t, b, me)], A = at3(t.pos, me).map((v, j) => v + g[j]), q = [];
    const top = [...a.w.keys()].filter(i => a.ids[i] !== me).sort((x, y) => a.w[y] - a.w[x]).slice(0, 150);
    for (const i of top.reverse()) {
      const Z = at3(t.pos, a.ids[i]).map((v, j) => v + g[j]), h = Math.hypot(...Z.map((v, j) => v - A[j])) * .42, w = .16 + .84 * (a.w[i] / 255) ** 1.2, p = u => A.map((v, j) => (1 - u) ** 2 * v + 2 * u * (1 - u) * ((v + Z[j]) / 2 + (j === 2 ? h : 0)) + u * u * Z[j]);
      for (let k = 0; k < 9; k++) q.push(...p(k / 9), ...p((k + 1) / 9), k / 9, w);
    }
    fill(rays, q); return { A, n: top.length };
  }
  // the 3 x 3 x 3 convolution walks over the cells that hold points
  const walk = t => keep(`w${t.lv}`, () => {
    const c = cells(s, t.pos, t.lv), m = index(t), W = [t.name.startsWith('enc') ? asker(t) : by['enc' + t.lv] ? asker(by['enc' + t.lv]) : 0], seen = new Set(W);
    const near = i => { const o = []; for (let x = -1; x < 2; x++) for (let y = -1; y < 2; y++) for (let z = -1; z < 2; z++) { const j = m.get(((c[i * 3] + x) * 1024 + c[i * 3 + 1] + y) * 1024 + c[i * 3 + 2] + z); if (j != null) o.push([j, x, y, z]); } return o; };
    let dir = [1, 0];
    while (W.length < 9) { const n = near(W.at(-1)).filter(v => !seen.has(v[0])).sort((a, b) => (b[1] * dir[0] + b[2] * dir[1] - Math.abs(b[3]) * .4) - (a[1] * dir[0] + a[2] * dir[1] - Math.abs(a[3]) * .4))[0]; if (!n) break; if (W.length === 4) dir = [0, 1]; W.push(n[0]); seen.add(n[0]); }
    const h = s.voxel * 2 ** t.lv, mid = i => [0, 1, 2].map(j => (c[i * 3 + j] + .5 + s.phase[j] / 2 ** t.lv) * h);
    return { h, at: W.map(mid), near: W.map(i => near(i).map(v => v[0])), ids: W };
  });
  function boxOf(M, h) { const q = [], e = [-1.5, -.5, .5, 1.5].map(v => v * h); for (let ax = 0; ax < 3; ax++) for (const u of e) for (const v of e) { const p = d => { const o = [0, 0, 0]; o[ax] = d; o[(ax + 1) % 3] = u; o[(ax + 2) % 3] = v; return o.map((x, j) => x + M[j]); }; q.push(...p(e[0]), ...p(e[3]), 0, Math.abs(u) + Math.abs(v) > 2.9 * h ? 1 : .22); } fill(frame, q); }

  // what the large view plays, in the order of the network
  const enc = n => n.startsWith('enc'), SHOW = [], add = (k, n, sec, o = {}) => SHOW.push({ k, n, sec, b: 0, chip: k, ...o });
  add('show', 'input', 2.4, { tour: 1 });
  FLOW.slice(1, -1).forEach((n, i) => {
    const lv = +n.slice(-1), full = n === 'enc2';
    if (!enc(n)) add('split', n, 2.5, { tour: 1, from: FLOW[i], chip: 'merge' });
    if (n === 'enc0') add('mlp', n, 2, { tour: 2, from: 'input' });
    add('cpe', n, 5.2, { tour: full }); add('line', n, 4, { tour: full }); add('cut', n, 3, { tour: full });
    if (enc(n)) add('attend', n, 5, { tour: full });
    add('mlp', n, 2.4, { tour: full });
    add('line', n, 2.8, { tour: full, b: 1, chip: 'next' }); add('cut', n, 3, { tour: full, b: 1, chip: 'next' });
    if (enc(n)) add('attend', n, 4.4, { tour: full, b: 1, chip: 'next' });
    add('mlp', n, 1.6, { tour: full, b: 1, chip: 'next' });
    if (enc(n) && lv < 4) add('merge', n, 2.5, { tour: 1, to: FLOW[i + 2] });
  });
  add('show', 'output', 3.6, { tour: 1 });

  const cm = t => 2 * 2 ** t.lv, title = n => n === 'input' ? 'Input' : n === 'output' ? 'Output' : `${enc(n) ? 'Encoder' : 'Decoder'} ${+n.slice(-1) + 1}`;
  function words(o) {
    const t = by[o.n], g = G(t), c = names[o.b % 4];
    if (o.k === 'show') return o.n === 'input' ? ['The scan goes in', `${num(t.n)} points, one for each 2 cm cell. Each carries its colour and the direction its surface faces.`] : ['A label for every point comes out', 'One linear layer turns the 64 numbers of each point into scores for 20 classes. The highest score wins.'];
    if (o.k === 'cpe') return ['Look at the touching cells', `A small convolution (xCPE) mixes each point with the cells that touch it. Here <b class="occ">${walk(t).near[0].length}</b> of the 27 cells in the box hold a point, and empty ones cost nothing.`];
    if (o.k === 'line') return o.b ? ['The next block takes another curve', `The same ${num(t.n)} points, now in line along the ${c} curve.`] : ['Put the points in line', `The ${c} curve visits every ${cm(t)} cm cell once, from blue to red. All ${num(t.n)} points are in line, and no neighbour had to be searched.`];
    if (o.k === 'cut') {
      if (g < 2) return ['One group is enough', `Only ${num(t.n)} points are left, so a single group holds the whole room.`];
      if (!o.b) return ['Cut the line into groups', `Every 1,024 points in line are one group. That makes <b>${num(g)} groups</b>, pulled apart here so you can see them.`];
      const me = asker(t), a = order(t, 0).rank, b = order(t, 1).rank, A = Math.floor(a[me] / 1024), Z = Math.floor(b[me] / 1024); let all = 0, fresh = 0;
      for (let i = 0; i < t.n; i++) if (Math.floor(b[i] / 1024) === Z) { all++; fresh += Math.floor(a[i] / 1024) !== A; }
      return ['Same points, new groups', enc(o.n) ? `The orange point keeps ${num(all - fresh)} members of its old group and meets <b>${num(fresh)} new ones</b>. This is how information crosses the borders.` : 'The borders have moved, so points that were separated before can now exchange information.'];
    }
    if (o.k === 'attend') { const a = row(t, o.b); return [o.b ? 'It now sees other points' : 'Attention inside the group', `The orange point weighs all ${num(a.n)} points of its group. The lines go to the 150 with the highest weight, averaged over ${HEADS[o.n]} heads. <b>These are the released model's real weights.</b>`]; }
    if (o.k === 'mlp') return [`What ${title(o.n)} has learned`, o.from ? `Each point now carries ${t.ch} numbers instead of colour and direction. Points with similar colours look similar to the network.` : `An MLP then works on every point alone. The colours show the ${t.ch} features at the end of this stage: points with similar colours look similar to the network.`];
    if (o.k === 'merge') { const u = by[o.to]; return ['Merge', `Points in the same ${cm(u)} cm cell become one: <b>${num(t.n)} to ${num(u.n)}</b>. A group of 1,024 now covers more of the room.`]; }
    const u = by[o.from]; return ['Split and add', `${num(u.n)} points hand their features back to the ${num(t.n)} points they came from. ${title('enc' + t.lv)} adds the fine detail it kept.`];
  }

  const box = e => { const a = e.getBoundingClientRect(), b = cv.getBoundingClientRect(); return { x: a.left - b.left, y: a.top - b.top, w: a.width, h: a.height }; }, eye = n => box(cell[n].querySelector('.view'));
  // state
  let at_ = 0, clock = 0, tour = true, play = !still, now = null, wires = [], lens = '', hop = -1, moved = true;
  const view = { z: 1, c: [...s.ctr], tz: 1, tc: [...s.ctr] };
  const chips = [...root.querySelectorAll('[data-k]')], pause = $('.pause');
  const mark = n => { FLOW.forEach(f => cell[f].setAttribute('aria-pressed', f === n)); wires.forEach(w => w.el.classList.toggle('on', w.to === n)); lensTo(n); };
  function enter(i, user) {
    at_ = i; clock = 0; const o = now = SHOW[i], t = by[o.n], p = o.k === 'merge' ? by[o.to] : o.k === 'split' ? by[o.from] : null; hop = -1;
    if (user) tour = false;
    const heat = b => enc(o.n) ? paint.look(t, b) : paint.groups(t, b);
    const [c0, c1] = { show: () => [o.n === 'output' ? by.dec0.col : t.col, t.col], cpe: () => [t.col, t.col], line: () => [t.col, paint.line(t, o.b)], cut: () => [paint.line(t, o.b), paint.groups(t, o.b)], attend: () => [paint.groups(t, o.b), paint.look(t, o.b)],
      mlp: () => [o.from ? by[o.from].col : heat(o.b), t.col], merge: () => [t.col, paint.up(t, p)], split: () => [t.col, paint.up(t, p)] }[o.k]();
    put(0, t.pos); put(2, t.nor); put(3, c0); put(4, c1); put(5, pull(t, o.b).o); put(6, order(t, o.b).T);
    if (p) { const q = parents(t, p), d = new Uint16Array(t.n * 3); for (let k = 0; k < t.n; k++) for (let j = 0; j < 3; j++) d[k * 3 + j] = p.pos[q[k] * 3 + j]; put(1, d); } else put(1, t.pos);
    if (o.k === 'line' || o.k === 'cut') lineOf(t, o.b);
    if (o.k === 'attend') o.ray = raysOf(t, o.b);
    const [h, x] = words(o); $('.say').innerHTML = `<h3>${h}</h3><p>${x}</p>`; $('.say').setAttribute('aria-live', play ? 'off' : 'polite');
    const inner = o.n !== 'input' && o.n !== 'output';
    chips.forEach(b => { b.setAttribute('aria-pressed', b.dataset.k === o.chip && !o.from || (o.k === 'split' && b.dataset.k === 'merge') || (o.k === 'mlp' && o.from != null && b.dataset.k === 'mlp')); b.disabled = inner && !SHOW.some(v => v.n === o.n && v.chip === b.dataset.k); });
    $('[data-k=merge] b').textContent = inner && !enc(o.n) ? 'Split' : 'Merge'; $('.where').textContent = title(o.n); $('.times').textContent = inner ? `${BLOCKS[o.n] ?? 2} blocks` : '';
    const on = $('.strip [aria-pressed=true]'), strip = $('.strip'); if (on && strip.scrollWidth > strip.clientWidth + 2) strip.scrollBy({ left: box(on).x - box(strip).x - strip.clientWidth / 2 + on.offsetWidth / 2, behavior: still ? 'auto' : 'smooth' });
    mark(o.n);
  }
  const go = (n, k) => { const i = SHOW.findIndex(o => o.n === n && (!k || o.chip === k) && !(k === 'mlp' && o.from)); if (i >= 0) { enter(i, true); if (still) clock = SHOW[i].sec * .8; } };
  FLOW.forEach(n => cell[n].onclick = () => go(n));
  chips.forEach(b => b.onclick = () => go(now.n === 'input' || now.n === 'output' ? 'enc2' : now.n, b.dataset.k));
  const setPlay = v => { play = v; pause.setAttribute('aria-label', v ? 'Pause' : 'Play'); pause.classList.toggle('off', !v); };
  pause.onclick = () => setPlay(!play); setPlay(play);

  const wide = () => cell.input.getBoundingClientRect().top < core.getBoundingClientRect().top + 40;      // the U; on small screens the stages follow below
  function wire() {
    const W = cv.clientWidth, H = cv.clientHeight, R = Object.fromEntries(FLOW.map(n => [n, eye(n)])), out = [], U = wide();
    svg.setAttribute('viewBox', `0 0 ${W} ${H}`);
    const mx = r => r.x + r.w / 2, my = r => r.y + r.h / 2, P = (a, b, d, skip) => out.push(`<path class="${skip ? 'skip' : 'flow'}" data-to="${b}" d="${d}" marker-end="url(#${skip ? 'as' : 'af'})"/>`);
    const full = n => box(cell[n]), E = R.enc4, y5 = my(E);
    for (let i = 0; i < FLOW.length - 1; i++) {      // on small screens the text stands under each view, so arrows start below it
      const [p, n] = [FLOW[i], FLOW[i + 1]], a = R[p], b = R[n], end = U ? null : full(p), stop = U ? null : full(n);
      if (n === 'enc4') P(0, n, `M${mx(a)} ${U ? a.y + a.h - 6 : end.y + end.h + 5}V${y5 - 14}Q${mx(a)} ${y5} ${mx(a) + 14} ${y5}H${b.x - 4}`);
      else if (p === 'enc4') P(0, n, `M${U ? full(p).x + full(p).w : a.x + a.w + 4} ${y5}H${mx(b) - 14}Q${mx(b)} ${y5} ${mx(b)} ${y5 - 14}V${U ? b.y + b.h - 2 : stop.y + stop.h + 5}`);
      else if (i < 4) P(0, n, `M${mx(a)} ${U ? a.y + a.h - 7 : end.y + end.h + 5}V${b.y + (U ? 7 : -3)}`);
      else P(0, n, `M${mx(a)} ${a.y + (U ? 7 : -3)}V${U ? b.y + b.h - 7 : stop.y + stop.h + 5}`);
    }
    const mid = box($('.core'));
    for (let i = 0; i < 4; i++) {
      const a = R['enc' + i], b = R['dec' + i], y = my(a), to = 'dec' + i;
      if (U) out.push(`<path class="skip" data-to="${to}" d="M${a.x + a.w - 2} ${y}H${mid.x - 6}"/>`), P(0, to, `M${mid.x + mid.w + 6} ${y}H${b.x + 2}`, true); else P(0, to, `M${a.x + a.w - 4} ${y}H${b.x + 2}`, true);
    }
    lens = 'M0 0';
    svg.innerHTML = `<defs>${['af', 'as'].map(i => `<marker id="${i}" viewBox="0 0 8 8" refX="6.5" refY="4" markerWidth="9" markerHeight="9" markerUnits="userSpaceOnUse" orient="auto"><path d="M1 1l6 3-6 3z"/></marker>`).join('')}</defs><path class="lens"/>` + out.join('');
    wires = [...svg.querySelectorAll('path[data-to]')].map(el => ({ el, to: el.dataset.to }));
    if (now) mark(now.n);
  }
  function lensTo(n) {
    const p = svg.querySelector('.lens'); if (!p) return; if (!wide()) return p.setAttribute('d', 'M0 0');
    const a = eye(n), b = box(core), y0 = b.y + 14, y1 = b.y + b.h - 14;
    p.setAttribute('d', n === 'enc4' ? `M${a.x + 12} ${a.y + 4}L${b.x + 14} ${b.y + b.h}H${b.x + b.w - 14}L${a.x + a.w - 12} ${a.y + 4}Z` : a.x < b.x ? `M${a.x + a.w - 8} ${a.y + 10}L${b.x} ${y0}V${y1}L${a.x + a.w - 8} ${a.y + a.h - 10}Z` : `M${a.x + 8} ${a.y + 10}L${b.x + b.w} ${y0}V${y1}L${a.x + 8} ${a.y + a.h - 10}Z`);
  }

  // one frame of the large view
  function big(dt) {
    const o = now, t = by[o.n], f = clamp(clock / o.sec, 0, 1), u = pb.u, q = box(core), d = tg.dpr, w = Math.round(q.w * d), h = Math.round(q.h * d), x = Math.round(q.x * d), y = Math.round(tg.h - (q.y + q.h) * d);
    const p = o.k === 'merge' ? by[o.to] : o.k === 'split' ? by[o.from] : null, many = G(t) > 1, me = enc(o.n) ? asker(t) : 0;
    let m = 0, ex = 0, sweep = 1, soft_ = 8, half = 0, C = s.ctr, z = 1, bx = [0, 0, 0];
    if (o.k === 'show') sweep = S(0, .4, f);
    if (o.k === 'mlp') { sweep = S(.05, .6, f); ex = o.from ? 0 : 1 - S(0, .55, f); }
    if (o.k === 'line') { sweep = S(.06, .8, f); soft_ = .015; if (still) sweep = 1; }
    if (o.k === 'cut') { sweep = S(.02, .35, f); ex = S(.2, .75, f); }
    if (o.k === 'attend') { sweep = S(0, .22, f); ex = 1; const g = many ? group(t, o.b, me) : 0, P = pull(t, o.b); if (many) { C = P.mid[g].map((v, j) => mix(s.ctr[j], v + P.dir[g][j], .8)); z = .85 + .24 * Math.log(G(t)); } }
    if (o.k === 'merge') { m = S(.12, .8, f); sweep = S(.1, .75, f); }
    if (o.k === 'split') { m = 1 - S(.12, .85, f); sweep = 1 - S(.2, .9, f); }
    if (o.k === 'cpe') {
      const W = walk(t), v = clamp(f * 1.12 - .06, 0, .9999) * W.at.length, i = Math.floor(v), e = S(.7, 1, v - i), n = Math.min(W.at.length - 1, i + 1);
      bx = W.at[i].map((a, j) => mix(a, W.at[n][j], e)); half = W.h * 1.5; C = W.at[Math.min(4, W.at.length - 1)]; z = Math.min(5.5, .16 / W.h + .9);
      if (o.n === 'enc4') z = 1.4;
      boxOf(bx, W.h); if (hop !== i) { hop = i; const c = $('.say .occ'); if (c) c.textContent = W.near[i].length; const M = at3(t.pos, W.ids[i]), r = []; for (const j of W.near[i]) if (j !== W.ids[i]) r.push(...at3(t.pos, j), ...M, 0, 1); fill(rays, r); }
    }
    if (ex > 0 && o.k !== 'attend') z = mix(1, many ? .8 : 1, ex);
    const k = still || moved ? 1 : 1 - Math.exp(-dt * 3.4); moved = false;
    view.z = mix(view.z, z, k); view.c = view.c.map((v, j) => mix(v, C[j], k));
    cam.frame = [.8, .86]; cam.zoom = view.z; const { V, P } = cam.matrices(w, h, view.c); cam.zoom = 1;
    gl.useProgram(pb.p); gl.viewport(x, y, w, h); gl.scissor(x, y, w, h);
    gl.uniformMatrix4fv(u.V, false, V); gl.uniformMatrix4fv(u.P, false, P); gl.uniform3fv(u.ctr, view.c); gl.uniform3fv(u.box, bx);
    for (const [n, v] of Object.entries({ px: cam.f * h / 2, r0: t.r * (o.k === 'cpe' ? mix(1, .74, S(0, .1, f) * (1 - S(.95, 1, f))) : 1), r1: p ? p.r : t.r, m, ex, sweep, wide: soft_, half_: half, dim: o.k === 'line' ? S(0, .07, f) : 0 })) gl.uniform1f(u[n], v);
    gl.bindVertexArray(va); gl.drawArrays(gl.POINTS, 0, t.n);
    const L = [];      // lines go on top, after the shading
    if (o.k === 'line') L.push([path, 1.25, sweep, .72, [.06, .08, .14]]);
    if (o.k === 'cut') L.push([path, 1.25, 1, .72 * (1 - S(.08, .3, f)), [.06, .08, .14]]);
    if (o.k === 'attend') L.push([rays, 1.7, S(.16, .55, f) * 1.01, .85, [1, .42, .1]]);
    if (o.k === 'cpe') { const v = clamp(f * 1.12 - .06, 0, .9999) * walk(t).at.length % 1; L.push([frame, 1.1, 1, .8, [.12, .37, 1]], [rays, 2.6, 1, (1 - S(.62, .72, v)) * S(0, .14, v), [1, .42, .1]]); }
    if (o.k === 'merge' && f > .6) o.n !== shown && (shown = o.n, mark(o.to)); else if (f < .5) shown = null;
    return () => {
      gl.enable(gl.BLEND); gl.blendFunc(gl.ONE, gl.ONE_MINUS_SRC_ALPHA); gl.enable(gl.SCISSOR_TEST); gl.viewport(x, y, w, h); gl.scissor(x, y, w, h); gl.useProgram(pl.p); const l = pl.u;
      gl.uniformMatrix4fv(l.V, false, V); gl.uniformMatrix4fv(l.P, false, P); gl.uniform3fv(l.ctr, view.c); gl.uniform2f(l.R, w, h);
      for (const [e, wd, grow, al, ink] of L) { if (al < .01 || !e.n) continue; gl.uniform1f(l.w, wd * d); gl.uniform1f(l.grow, grow); gl.uniform1f(l.al, al); gl.uniform3fv(l.ink, ink); gl.bindVertexArray(e.va); gl.drawArraysInstanced(gl.TRIANGLE_STRIP, 0, 4, e.n); }
      if (enc(o.n) && (o.k === 'attend' || (o.k === 'cut' && o.b && many))) {      // the point that asks
        const go_ = pull(t, o.b).dir[group(t, o.b, me)], Q = at3(t.pos, me).map((v, j) => v + go_[j] * ex);
        gl.useProgram(ps.p); gl.uniformMatrix4fv(ps.u.V, false, V); gl.uniformMatrix4fv(ps.u.P, false, P); gl.uniform3fv(ps.u.ctr, view.c); gl.uniform1f(ps.u.px, cam.f * h / 2);
        gl.bindVertexArray(spot.va); gl.bindBuffer(gl.ARRAY_BUFFER, spot.b); gl.bufferData(gl.ARRAY_BUFFER, new Float32Array(Q), gl.DYNAMIC_DRAW); gl.vertexAttrib3f(2, 0, 0, 0);
        for (const [r, c] of [[.034, [1, 1, 1]], [.024, [1, .42, .1]]]) { gl.uniform1f(ps.u.r, r); gl.vertexAttrib3f(1, ...c); gl.drawArrays(gl.POINTS, 0, 1); }
      }
      gl.disable(gl.SCISSOR_TEST); gl.disable(gl.BLEND);
    };
  }
  let shown = null, dirty = true, rate = 1;
  const idle = window.requestIdleCallback ?? (f => setTimeout(f, 60)), warm = SHOW.filter(o => o.tour).flatMap(o => [() => order(by[o.n], o.b), () => pull(by[o.n], o.b), () => o.to && parents(by[o.n], by[o.to]), () => o.k === 'split' && parents(by[o.n], by[o.from])]);
  const next = () => { const f = warm.shift(); if (f) { f(); idle(next); } }; idle(next);
  if (still) { tour = false; enter(SHOW.findIndex(o => o.n === 'enc2' && o.k === 'cut')); clock = 2.6; } else enter(0);
  new ResizeObserver(() => { dirty = true; }).observe(root);
  onScreen(cv, dt => {
    const resized = tg.size();
    if (!tg.w) return;
    if (resized || dirty) { wire(); dirty = false; }
    cam.step(dt); if (play) clock += dt * rate;
    if (clock > now.sec && play) { let i = at_; do i = (i + 1) % SHOW.length; while (tour ? !SHOW[i].tour : SHOW[i].tour === 2); enter(i); }
    tg.begin(); gl.enable(gl.SCISSOR_TEST); gl.useProgram(ps.p); cam.frame = [.9, .92];
    for (const t of items) {
      const q = eye(t.name), d = tg.dpr, w = Math.round(q.w * d), h = Math.round(q.h * d), x = Math.round(q.x * d), y = Math.round(tg.h - (q.y + q.h) * d);
      if (w < 2) continue;
      const { V, P } = cam.matrices(w, h, s.ctr);
      gl.viewport(x, y, w, h); gl.scissor(x, y, w, h);
      gl.uniformMatrix4fv(ps.u.V, false, V); gl.uniformMatrix4fv(ps.u.P, false, P); gl.uniform3fv(ps.u.ctr, s.ctr); gl.uniform1f(ps.u.px, cam.f * h / 2); gl.uniform1f(ps.u.r, t.rs);
      gl.bindVertexArray(t.va); gl.drawArrays(gl.POINTS, 0, t.few);
    }
    const top = big(dt);
    gl.disable(gl.SCISSOR_TEST); gl.viewport(0, 0, tg.w, tg.h); tg.end(1.5); top();
  });
  // for tests and the film: at('enc2', 'attend', .8) shows one moment and stops there
  return { cam, go, play: setPlay, show: (n, k, f = .8, b = 0) => { const i = SHOW.findIndex(o => o.n === n && o.k === k && o.b === b); enter(i, true); clock = SHOW[i].sec * f; moved = true; setPlay(false); }, list: SHOW, pace: v => { rate = v; }, from: (n, k, sec) => { cam.touched = -1e9; for (let i = 0; i < sec * 30; i++) cam.step(1 / 30); tour = true; enter(SHOW.findIndex(o => o.n === n && o.k === k)); } };
}
