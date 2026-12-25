// Small WebGL2 toolkit: programs, orbit camera, and a depth-shaded target for point clouds.
export const S = (a, b, x) => { x = Math.min(1, Math.max(0, (x - a) / (b - a))); return x * x * (3 - 2 * x); };
export const clamp = (x, a, b) => Math.min(b, Math.max(a, x));
export const still = matchMedia('(prefers-reduced-motion: reduce)').matches;

export function program(gl, vs, fs) {
  const p = gl.createProgram();
  for (const [t, s] of [[gl.VERTEX_SHADER, vs], [gl.FRAGMENT_SHADER, fs]]) {
    const o = gl.createShader(t);
    gl.shaderSource(o, '#version 300 es\nprecision highp float;precision highp int;' + s);
    gl.compileShader(o);
    if (!gl.getShaderParameter(o, gl.COMPILE_STATUS)) throw Error(gl.getShaderInfoLog(o));
    gl.attachShader(p, o);
  }
  gl.linkProgram(p);
  if (!gl.getProgramParameter(p, gl.LINK_STATUS)) throw Error(gl.getProgramInfoLog(p));
  const u = {};
  for (let i = 0, n = gl.getProgramParameter(p, gl.ACTIVE_UNIFORMS); i < n; i++) {
    const a = gl.getActiveUniform(p, i);
    u[a.name.replace('[0]', '')] = gl.getUniformLocation(p, a.name);
  }
  return { p, u };
}

export class Orbit {
  constructor(el, o = {}) {
    Object.assign(this, { az: -.9, el: .86, dist: 2.9, shift: 0, zoom: 1, spin: .06, f: 1 / Math.tan(.24), touched: 0 }, o);
    let d = null;
    el.addEventListener('pointerdown', e => { d = [e.clientX, e.clientY, this.az, this.el, 0]; el.setPointerCapture(e.pointerId); });
    el.addEventListener('pointermove', e => {
      if (!d) return;
      const x = e.clientX - d[0], y = e.clientY - d[1];
      d[4] = Math.max(d[4], Math.hypot(x, y));
      this.az = d[2] - x * .006; this.el = clamp(d[3] + y * .005, .08, 1.5);
      this.touched = performance.now(); this.dirty = true;
    });
    const up = e => { if (d && d[4] < 5 && e.type === 'pointerup') this.onclick?.(e); d = null; };
    el.addEventListener('pointerup', up); el.addEventListener('pointercancel', up);
    el.tabIndex = 0;
    el.addEventListener('keydown', e => {
      const k = { ArrowLeft: [-.12, 0], ArrowRight: [.12, 0], ArrowUp: [0, .08], ArrowDown: [0, -.08] }[e.key];
      if (!k) return;
      e.preventDefault(); this.az += k[0]; this.el = clamp(this.el + k[1], .08, 1.5); this.touched = performance.now(); this.dirty = true;
    });
    this.held = () => !!d;
  }
  // look at a scene from its best side; the distance follows from its size and the free part of the canvas
  aim(s, frame = [.92, .9]) { Object.assign(this, { az: s.view.az, base: s.view.az, el: s.view.el, s, frame, ph: 0, dirty: true }); }
  // sway a little around the chosen view until the visitor takes over
  step(dt) { if (this.spin && !still && !this.held() && performance.now() - this.touched > 2500) { this.ph = (this.ph ?? 0) + dt * .3; this.az += dt * this.spin * Math.cos(this.ph); return true; } const r = this.dirty; this.dirty = false; return r; }
  // distance and offset that keep the visible points inside the frame during the whole sway (its reach is spin / .3)
  fit(asp) {
    const { f, s, el, base, frame: [fw, fh] } = this, k = [asp, base, el, fw, fh].map(v => v.toFixed(3)).join();
    const old = (this.fits ??= new Map()).get(s.key + k);
    if (old) { [this.fd, this.lx, this.ly] = old; return this.fd; }
    const ce = Math.cos(el), se = Math.sin(el), st = Math.max(1, Math.floor(s.n / 4000)), reach = still ? 0 : this.spin / .3;
    const views = (reach ? [base - reach, base, base + reach] : [base]).map(az => {
      const ca = Math.cos(az), sa = Math.sin(az), Q = [];
      for (let i = 0; i < s.n; i += st) {
        const x = s.pos[i * 3] / 65535 - s.ctr[0], y = s.pos[i * 3 + 1] / 65535 - s.ctr[1], z = s.pos[i * 3 + 2] / 65535 - s.ctr[2];
        if (s.kind !== 'nuscenes' && ce * ca * s.nor[i * 3] + ce * sa * s.nor[i * 3 + 1] + se * s.nor[i * 3 + 2] < 0) continue;
        Q.push([-sa * x + ca * y, -se * ca * x - se * sa * y + ce * z, ce * ca * x + ce * sa * y + se * z]);
      }
      return Q;
    });
    const cut = g => { const e = views.map(Q => { const v = Q.map(g).sort((a, b) => a - b); return [v[Math.floor(v.length * .004)], v[Math.floor(v.length * .996)]]; }); return [Math.min(...e.map(v => v[0])), Math.max(...e.map(v => v[1]))]; };
    let D = 3, lx = 0, ly = 0;
    for (let r = 0; r < 7; r++) {
      const [x0, x1] = cut(q => f / asp * (q[0] + lx) / (D - q[2])), [y0, y1] = cut(q => f * (q[1] + ly) / (D - q[2]));
      lx -= (x0 + x1) / 2 * D * asp / f; ly -= (y0 + y1) / 2 * D / f; D *= Math.max((x1 - x0) / 2 / fw, (y1 - y0) / 2 / fh);
    }
    if (this.fits.size > 60) this.fits.clear();
    this.fits.set(s.key + k, [D, lx, ly]); this.lx = lx; this.ly = ly; return this.fd = D;
  }
  matrices(w, h, ctr) {
    const asp = w / h, D = (this.s ? this.fit(asp) : this.dist * Math.max(1, 1.45 / asp)) / this.zoom, n = .03, F = 14, { f, az, el } = this;
    const ce = Math.cos(el), se = Math.sin(el), ca = Math.cos(az), sa = Math.sin(az), fw = [ce * ca, ce * sa, se], rt = [-sa, ca, 0], up = [-se * ca, -se * sa, ce];
    const V = new Float32Array([rt[0], up[0], fw[0], 0, rt[1], up[1], fw[1], 0, rt[2], up[2], fw[2], 0, (this.lx ?? 0) / this.zoom ** 2, this.shift * D + (this.ly ?? 0) / this.zoom ** 2, -D, 1]);
    const P = new Float32Array([f / asp, 0, 0, 0, 0, f, 0, 0, 0, 0, (F + n) / (n - F), -1, 0, 0, 2 * F * n / (n - F), 0]);
    return { V, P, D, asp, ctr };
  }
}

// Eye-dome lighting: darken a pixel when its neighbours are closer. Turns loose dots into readable surfaces.
const FULL = 'out vec2 u;void main(){u=vec2((gl_VertexID<<1)&2,gl_VertexID&2);gl_Position=vec4(u*2.-1.,0.,1.);}';
const EDL = `in vec2 u;uniform sampler2D C,D;uniform vec2 R;uniform float k,w;uniform vec3 bg;out vec4 o;
void main(){vec4 c=texture(C,u);float d=texture(D,u).r;if(d<=0.){o=vec4(bg,1.);return;}
float s=0.,l=log2(d);for(int i=0;i<8;i++){float a=float(i)*.7854;for(int j=1;j<3;j++){float n=texture(D,u+vec2(cos(a),sin(a))*float(j)*w/R).r;if(n>0.)s+=max(0.,l-log2(n));}}
o=vec4(c.rgb*exp(-min(s*k,1.)),1.);}`;

export class Target {
  constructor(gl, cv) {
    if (!gl.getExtension('EXT_color_buffer_float')) throw Error('no float targets');
    Object.assign(this, { gl, cv, w: 0, h: 0, t: [], q: program(gl, FULL, EDL), fb: gl.createFramebuffer(), rb: gl.createRenderbuffer(), va: gl.createVertexArray(), bg: [1, 1, 1] });
  }
  size() {
    const { gl, cv } = this, d = Math.min(devicePixelRatio || 1, 2), w = Math.round(cv.clientWidth * d), h = Math.round(cv.clientHeight * d);
    if (!w || !h || (w === this.w && h === this.h)) return false;
    this.w = cv.width = w; this.h = cv.height = h; this.dpr = d;
    this.t.forEach(t => gl.deleteTexture(t));
    this.t = [[gl.RGBA8, gl.RGBA, gl.UNSIGNED_BYTE], [gl.R32F, gl.RED, gl.FLOAT]].map(([i, f, t]) => {
      const x = gl.createTexture(); gl.bindTexture(gl.TEXTURE_2D, x); gl.texImage2D(gl.TEXTURE_2D, 0, i, w, h, 0, f, t, null);
      for (const k of [gl.TEXTURE_MIN_FILTER, gl.TEXTURE_MAG_FILTER]) gl.texParameteri(gl.TEXTURE_2D, k, gl.NEAREST);
      for (const k of [gl.TEXTURE_WRAP_S, gl.TEXTURE_WRAP_T]) gl.texParameteri(gl.TEXTURE_2D, k, gl.CLAMP_TO_EDGE);
      return x;
    });
    gl.bindFramebuffer(gl.FRAMEBUFFER, this.fb);
    this.t.forEach((t, i) => gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0 + i, gl.TEXTURE_2D, t, 0));
    gl.bindRenderbuffer(gl.RENDERBUFFER, this.rb); gl.renderbufferStorage(gl.RENDERBUFFER, gl.DEPTH_COMPONENT24, w, h);
    gl.framebufferRenderbuffer(gl.FRAMEBUFFER, gl.DEPTH_ATTACHMENT, gl.RENDERBUFFER, this.rb);
    gl.drawBuffers([gl.COLOR_ATTACHMENT0, gl.COLOR_ATTACHMENT1]);
    return true;
  }
  begin() {
    const { gl } = this;
    gl.bindFramebuffer(gl.FRAMEBUFFER, this.fb); gl.viewport(0, 0, this.w, this.h);
    gl.clearBufferfv(gl.COLOR, 0, [1, 1, 1, 0]); gl.clearBufferfv(gl.COLOR, 1, [0, 0, 0, 0]); gl.clearBufferfv(gl.DEPTH, 0, [1]);
    gl.enable(gl.DEPTH_TEST); gl.disable(gl.BLEND);
  }
  end(k = 2.4) {
    const { gl, q } = this;
    gl.bindFramebuffer(gl.FRAMEBUFFER, null); gl.disable(gl.DEPTH_TEST); gl.useProgram(q.p); gl.bindVertexArray(this.va);
    this.t.forEach((t, i) => { gl.activeTexture(gl.TEXTURE0 + i); gl.bindTexture(gl.TEXTURE_2D, t); });
    gl.uniform1i(q.u.C, 0); gl.uniform1i(q.u.D, 1); gl.uniform2f(q.u.R, this.w, this.h); gl.uniform1f(q.u.k, k); gl.uniform1f(q.u.w, 1.2 * Math.max(1, this.dpr * .8)); gl.uniform3fv(q.u.bg, this.bg);
    gl.drawArrays(gl.TRIANGLES, 0, 3);
  }
}

// one loop for the whole page; a canvas is only drawn while it is on screen
const live = new Map();
const seen = new IntersectionObserver(es => es.forEach(e => { const o = live.get(e.target); if (o) { o.on = e.isIntersecting; if (o.on) { o.first?.(); o.first = null; } } }), { rootMargin: '120px' });
let last = 0;
const loop = now => { const dt = Math.min(.05, (now - last) / 1e3); last = now; for (const o of live.values()) if (o.on) o.draw(dt, now); requestAnimationFrame(loop); };
export function onScreen(el, draw, first) { live.set(el, { draw, first, on: false }); seen.observe(el); if (live.size === 1) requestAnimationFrame(loop); }
