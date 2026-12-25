// The opening: one real scan goes through the four ideas of the paper. Every number and order is the model's own.
import { program, Orbit, Target, onScreen, S, clamp, still } from './gl.js';
import { load, SCENES, nice } from './scene.js';
const $ = s => document.querySelector(s);
const VS = `layout(location=0)in vec3 a;layout(location=1)in vec3 col;layout(location=2)in vec3 nor;layout(location=3)in uint cls;
uniform mat4 V,PR;uniform vec3 ctr;uniform float N,M,sweep,ord,lab,px,cols,tile,vox,D;uniform vec2 shc;uniform vec3 pal[20];
out vec3 c,vPal;out float z,lb;flat out float ps;
vec3 ramp(float t){vec3 a0=vec3(.12,.37,1.),a1=vec3(.13,.70,.78),a2=vec3(.98,.75,.22),a3=vec3(.93,.29,.36);return t<.33?mix(a0,a1,t/.33):t<.66?mix(a1,a2,(t-.33)/.33):mix(a2,a3,(t-.66)/.34);}
float h(float n){return fract(sin(n*12.9898)*43758.5453);}
void main(){
 float id=float(gl_VertexID),r=id/N,m=clamp(M*1.45-.45*r,0.,1.);m=m*m*(3.-2.*m);
 vec4 e=V*vec4(a-ctr,1.);vec3 n=mat3(V)*nor;
 float g=floor(id/1024.),k=id-g*1024.,row=floor(k/32.),cl=k-row*32.;if(mod(row,2.)>.5)cl=31.-cl;
 float gc=mod(g,cols),gr=floor(g/cols),rows=ceil(N/1024./cols);
 vec2 q=vec2((gc+.5-cols*.5)+((cl+.5)/32.-.5)*.86,-(gr+.5-rows*.5)-((row+.5)/32.-.5)*.86)*tile;
 vec3 p=mix(e.xyz,vec3(q+shc,-D),m);p+=sin(m*3.14159)*vec3(h(id)-.5,h(id+7.)-.5,h(id+3.)*.9)*.22;
 gl_Position=PR*vec4(p,1.);
 ps=max(1.5,mix(px*vox*1.55/-p.z,px*tile*.86/32.*1.25/D,m));gl_PointSize=ps;
 if(dot(n,-e.xyz)<0.&&m<.02)gl_Position=vec4(2.,2.,2.,1.);
 float on=smoothstep(sweep+.004,sweep-.004,r),hot=exp(-abs(r-sweep)*N/900.)*step(.001,sweep)*step(sweep,.999);
 float L=length(nor)>.1?.80+.24*max(dot(normalize(n),normalize(vec3(.3,.5,.8))),0.):1.;
 c=mix(pow(col,vec3(.82))*1.06,mix(mix(vec3(.80,.83,.87),ramp(r),on),vec3(.05,.07,.12),hot*.8),ord);
 lb=smoothstep(0.,1.,clamp(lab*1.4-.4*r,0.,1.));vPal=pal[cls]*mix(L,1.,m);z=-p.z;
}`;
const FS = `in vec3 c,vPal;in float z,lb;flat in float ps;uniform float split,W;layout(location=0)out vec4 o;layout(location=1)out float d;
void main(){vec2 q=gl_PointCoord-.5;if(ps>2.5&&dot(q,q)>.25)discard;float l=lb*step(split,gl_FragCoord.x/W);o=vec4(mix(c,vPal,l),1.);d=z;}`;
const LV = `layout(location=0)in vec3 a;layout(location=1)in vec3 b;layout(location=2)in float t;uniform mat4 V,PR;uniform vec3 ctr;uniform vec2 R;uniform float w;out float f;
void main(){vec4 A=PR*V*vec4(a-ctr,1.),B=PR*V*vec4(b-ctr,1.);vec2 d=normalize((B.xy/B.w-A.xy/A.w)*R+1e-6),n=vec2(-d.y,d.x);int i=gl_VertexID;vec4 p=i<2?A:B;float s=(i&1)==0?-1.:1.;p.xy+=(n*s+d*(i<2?-.5:.5))*w/R*p.w;gl_Position=p;f=t;}`;
const LF = 'in float f;uniform float sweep,al;out vec4 o;void main(){if(f>sweep)discard;o=vec4(vec3(.06,.08,.14)*al,al);}';

export const START = [0, 3.2, 8.6, 12.6], END = 22;
export function hero({ canvas = $('#gl'), film = false } = {}) {
  const box = $('#hero'), gl = canvas.getContext('webgl2', { antialias: false, alpha: false });
  if (!gl) throw Error('no webgl2');
  const cam = new Orbit(canvas, { shift: -.034 }), tg = new Target(gl, canvas), pp = program(gl, VS, FS), lp = program(gl, LV, LF);
  const va = gl.createVertexArray(), vb = gl.createBuffer(), la = gl.createVertexArray(), lb = gl.createBuffer();
  let s = null, segs = 0, t = still ? 19 : 0, hold = still, split = .5, dragging = false;
  const pal = new Float32Array(60);
  async function show(key, at) {
    const n = await load(key);
    s = n; t = at ?? t; pal.fill(.6); pal.set(s.pal.flat().map(v => v / 255));
    cam.aim(s);
    gl.bindVertexArray(va); gl.bindBuffer(gl.ARRAY_BUFFER, vb); gl.bufferData(gl.ARRAY_BUFFER, s.buf, gl.STATIC_DRAW);
    [[0, gl.UNSIGNED_SHORT, 0, 6], [1, gl.UNSIGNED_BYTE, 6, 3], [2, gl.BYTE, 9, 3]].forEach(([i, ty, o, st]) => { gl.enableVertexAttribArray(i); gl.vertexAttribPointer(i, 3, ty, true, st, o * s.n); });
    gl.enableVertexAttribArray(3); gl.vertexAttribIPointer(3, 1, gl.UNSIGNED_BYTE, 1, s.n * 12);
    // a curve you can follow by eye: the mean of every run of K points in the model's own order
    const K = Math.max(24, Math.round(s.n / 2600)), Q = [];
    for (let i = 0; i + K <= s.n; i += K) { let x = 0, y = 0, z = 0; for (let j = i; j < i + K; j++) { x += s.pos[j * 3]; y += s.pos[j * 3 + 1]; z += s.pos[j * 3 + 2]; } Q.push([x / K / 65535, y / K / 65535, z / K / 65535, i / s.n]); }
    segs = Q.length - 1; const d = new Float32Array(segs * 7);
    for (let i = 0; i < segs; i++) d.set([...Q[i].slice(0, 3), ...Q[i + 1]], i * 7);
    gl.bindVertexArray(la); gl.bindBuffer(gl.ARRAY_BUFFER, lb); gl.bufferData(gl.ARRAY_BUFFER, d, gl.STATIC_DRAW);
    [[0, 3, 0], [1, 3, 12], [2, 1, 24]].forEach(([i, k, o]) => { gl.enableVertexAttribArray(i); gl.vertexAttribPointer(i, k, gl.FLOAT, false, 28, o); gl.vertexAttribDivisor(i, 1); });
    const top = s.counts.map((c, i) => [c, i]).filter(a => a[0] > s.n * .004).sort((a, b) => b[0] - a[0]).slice(0, 9);
    $('#key').innerHTML = top.map(([, i]) => `<li><b style="background:${s.hex[i]}"></b>${nice(s.classes[i])}</li>`).join('');
    $('#count').textContent = `${s.n.toLocaleString('en')} points\n${Math.ceil(s.n / 1024)} groups\nfrom ${s.kind === 'nuscenes' ? 'nuScenes' : 'ARKitScenes'}`;
    document.querySelectorAll('#scenes button').forEach(b => b.setAttribute('aria-pressed', b.dataset.k === key));
    box.dataset.ready = key;
  }
  const btn = [...document.querySelectorAll('#pipe button')], bars = btn.map(b => b.querySelector('i'));
  btn.forEach((b, i) => b.onclick = () => { t = START[i] + (i === 3 ? 4 : 0); hold = still; });
  $('#scenes').innerHTML = Object.entries(SCENES).map(([k, v]) => `<button type="button" data-k="${k}" aria-pressed="false">${v.label}</button>`).join('');
  $('#scenes').onclick = e => { const b = e.target.closest('button'); if (b) { b.classList.add('wait'); show(b.dataset.k, 16.8).catch(() => { $('#count').textContent = 'This scan did not load. Try again.'; }).finally(() => b.classList.remove('wait')); } };
  const hb = $('#split button'), move = x => { split = clamp(x, .08, .92); };
  hb.onpointerdown = e => { hb.setPointerCapture(e.pointerId); dragging = true; };
  hb.onpointermove = e => { if (dragging) { const r = canvas.getBoundingClientRect(); move((e.clientX - r.left) / r.width); } };
  hb.onpointerup = hb.onpointercancel = () => { dragging = false; t = Math.min(t, 17.2); };
  hb.onkeydown = e => { const d = { ArrowLeft: -.03, ArrowRight: .03 }[e.key]; if (d) { e.preventDefault(); move(split + d); t = 17.2; } };
  function draw(dt) {
    if (!s) return;
    if (!hold && !dragging) t = (t + dt) % END;
    cam.step(dt); tg.size();
    if (!tg.w) return;
    const step = START.findLastIndex(x => t >= x), M = S(8.6, 10.8, t) * (1 - S(14.6, 16.8, t)), sweep = clamp((t - 3.4) / 4.6, 0, 1), ord = S(3.2, 3.8, t) * (1 - S(8.6, 9.6, t)), lab = S(12.6, 14.4, t) * (1 - S(21.4, 22, t)), fin = S(16.4, 17.1, t) * (1 - S(21.3, 21.8, t));
    box.classList.toggle('s4', fin > .5);
    btn.forEach((b, i) => { b.setAttribute('aria-pressed', i === step); bars[i].style.transform = `scaleX(${i === step ? Math.min(1, (t - START[i]) / ((START[i + 1] ?? END) - START[i])) : 0})`; });
    cam.frame = (tg.w < tg.h ? [.88, .42] : [.62, .56]).map(v => v * (s.view.fill ?? 1));
    const { V, P, D, asp } = cam.matrices(tg.w, tg.h, s.ctr), vh = 2 * D / cam.f, small = asp < 1, avail = small ? .40 : .44;
    let cols = 4, tile = 0;     // the largest tiles that fit
    for (let c = 4; c <= 40; c++) { const v = Math.min(vh * asp * (small ? .9 : .76) / c, vh * avail / Math.ceil(s.n / 1024 / c)); if (v > tile) { tile = v; cols = c; } }
    tile = Math.min(tile, vh * .085);
    tg.begin(); gl.useProgram(pp.p); const u = pp.u;
    gl.uniformMatrix4fv(u.V, false, V); gl.uniformMatrix4fv(u.PR, false, P); gl.uniform3fv(u.ctr, s.ctr); gl.uniform3fv(u.pal, pal); gl.uniform2f(u.shc, 0, -vh * .035);
    for (const [k, v] of Object.entries({ N: s.n, M, sweep, ord, lab, px: cam.f * tg.h / 2, cols, tile, vox: s.voxel * (s.kind === 'nuscenes' ? 5 : 1), D, split: fin * split, W: tg.w })) gl.uniform1f(u[k], v);
    gl.bindVertexArray(va); gl.drawArrays(gl.POINTS, 0, s.n); tg.end(2.4 * (1 - M));
    const al = ord * (1 - S(8.2, 8.7, t)) * .8;
    if (al > .01) {
      gl.enable(gl.BLEND); gl.blendFunc(gl.ONE, gl.ONE_MINUS_SRC_ALPHA); gl.useProgram(lp.p); const l = lp.u;
      gl.uniformMatrix4fv(l.V, false, V); gl.uniformMatrix4fv(l.PR, false, P); gl.uniform3fv(l.ctr, s.ctr); gl.uniform2f(l.R, tg.w, tg.h); gl.uniform1f(l.w, 1.4 * tg.dpr); gl.uniform1f(l.sweep, sweep); gl.uniform1f(l.al, al);
      gl.bindVertexArray(la); gl.drawArraysInstanced(gl.TRIANGLE_STRIP, 0, 4, segs);
    }
    const X = split * canvas.clientWidth; $('#split').style.left = X - 1 + 'px'; $('#ta').style.right = canvas.clientWidth - X + 32 + 'px'; $('#tb').style.left = X + 32 + 'px';
  }
  if (!film) onScreen(canvas, draw);
  return { show, draw, cam, at: (x, sp) => { t = x; hold = true; if (sp != null) split = sp; } };
}
