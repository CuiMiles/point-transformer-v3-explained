// A point cloud the visitor can turn. Colours are plain arrays, so an exhibit only decides who gets which colour.
import { program, Orbit, Target, onScreen } from './gl.js';
const VS = `layout(location=0)in vec3 a;layout(location=1)in vec4 c;layout(location=2)in vec3 nor;
uniform mat4 V,P;uniform vec3 ctr;uniform float px,r,cull,lit;out vec3 k;out float z;flat out float s;
void main(){vec4 e=V*vec4(a-ctr,1.);vec3 n=mat3(V)*nor;gl_Position=P*e;if((cull>.5&&dot(n,-e.xyz)<0.)||c.a==0.)gl_Position=vec4(2.,2.,2.,1.);
z=-e.z;s=max(1.5,px*r*(.6+c.a*4.4)/z);gl_PointSize=s;float L=length(nor)>.1?.82+.22*max(dot(normalize(n),normalize(vec3(.3,.5,.8))),0.):1.;k=c.rgb*mix(1.,L,lit);}`;
const FS = `in vec3 k;in float z;flat in float s;layout(location=0)out vec4 o;layout(location=1)out float d;
void main(){vec2 q=gl_PointCoord-.5;if(s>2.5&&dot(q,q)>.25)discard;o=vec4(k,1.);d=z;}`;

export class Cloud {
  constructor(cv, { first, tick, ...cam } = {}) {
    const gl = this.gl = cv.getContext('webgl2', { antialias: false, alpha: false });
    if (!gl) throw Error('no webgl2');
    this.cv = cv; this.cam = new Orbit(cv, cam); this.tg = new Target(gl, cv); this.pg = program(gl, VS, FS); this.sets = {}; this.dirty = true;
    this.cam.onclick = e => this.onpick && this.onpick(this.pick(e));
    onScreen(cv, (dt, now) => { tick?.(dt, now); const s = this.tg.size(), m = this.cam.step(dt); if (s || m || this.dirty) this.draw(); }, first);
  }
  // name, positions u16x3, normals i8x3 or null, radius in units of the scene's largest side
  points(name, pos, nor, r, ctr) {
    const { gl } = this, o = this.sets[name] ??= { va: gl.createVertexArray(), b: [0, 1, 2].map(() => gl.createBuffer()) };
    Object.assign(o, { n: pos.length / 3, r, pos, nor, ctr }); this.ctr = ctr;
    gl.bindVertexArray(o.va);
    gl.bindBuffer(gl.ARRAY_BUFFER, o.b[0]); gl.bufferData(gl.ARRAY_BUFFER, pos, gl.STATIC_DRAW); gl.enableVertexAttribArray(0); gl.vertexAttribPointer(0, 3, gl.UNSIGNED_SHORT, true, 0, 0);
    gl.bindBuffer(gl.ARRAY_BUFFER, o.b[1]); gl.enableVertexAttribArray(1); gl.vertexAttribPointer(1, 4, gl.UNSIGNED_BYTE, true, 0, 0);
    if (nor) { gl.bindBuffer(gl.ARRAY_BUFFER, o.b[2]); gl.bufferData(gl.ARRAY_BUFFER, nor, gl.STATIC_DRAW); gl.enableVertexAttribArray(2); gl.vertexAttribPointer(2, 3, gl.BYTE, true, 0, 0); } else { gl.disableVertexAttribArray(2); gl.vertexAttrib3f(2, 0, 0, 0); }
    o.col = null;
  }
  // rgba u8 per point; alpha 0 hides a point, 65 is its natural size, more makes it larger
  paint(name, col) { const { gl } = this, o = this.sets[name]; gl.bindBuffer(gl.ARRAY_BUFFER, o.b[1]); gl.bufferData(gl.ARRAY_BUFFER, col, gl.DYNAMIC_DRAW); o.col = col; this.dirty = true; }
  // a dot that is never hidden behind other points
  marker(at, r, ctr, rgb = [255, 106, 26]) { for (const [k, q, c] of [['ring', 1.55, [255, 255, 255]], ['dot', 1, rgb]]) { this.points(k, new Uint16Array(at), null, r * q, ctr); Object.assign(this.sets[k], { top: true, flat: true }); this.paint(k, new Uint8Array([...c, 65])); } }
  clear(name) { delete this.sets[name]; this.dirty = true; }
  draw() {
    const { gl, tg, pg } = this;
    if (!tg.w) return;
    this.dirty = false;
    const m = this.m = this.cam.matrices(tg.w, tg.h, this.ctr);
    tg.begin(); gl.useProgram(pg.p); gl.uniformMatrix4fv(pg.u.V, false, m.V); gl.uniformMatrix4fv(pg.u.P, false, m.P); gl.uniform1f(pg.u.px, this.cam.f * tg.h / 2);
    for (const o of Object.values(this.sets)) {
      if (!o.col) continue;
      gl.uniform3fv(pg.u.ctr, o.ctr); gl.uniform1f(pg.u.r, o.r); gl.uniform1f(pg.u.cull, o.nor ? 1 : 0); gl.uniform1f(pg.u.lit, o.flat ? 0 : 1);
      gl.bindVertexArray(o.va); gl[o.top ? 'disable' : 'enable'](gl.DEPTH_TEST); gl.drawArrays(gl.POINTS, 0, o.n);
    }
    tg.end(this.shade ?? 2.2);
  }
  pick(e) {
    const o = this.sets.scene, { V, P } = this.m, b = this.cv.getBoundingClientRect(), X = (e.clientX - b.left) / b.width * 2 - 1, Y = 1 - (e.clientY - b.top) / b.height * 2, asp = b.width / b.height;
    let best = -1, bd = 1e9;
    for (let i = 0; i < o.n; i++) {
      const x = o.pos[i * 3] / 65535 - o.ctr[0], y = o.pos[i * 3 + 1] / 65535 - o.ctr[1], z = o.pos[i * 3 + 2] / 65535 - o.ctr[2];
      const ex = V[0] * x + V[4] * y + V[8] * z, ey = V[1] * x + V[5] * y + V[9] * z + V[13], ez = V[2] * x + V[6] * y + V[10] * z + V[14];
      if (o.nor) { const a = o.nor[i * 3], c = o.nor[i * 3 + 1], d = o.nor[i * 3 + 2]; if ((V[0] * a + V[4] * c + V[8] * d) * -ex + (V[1] * a + V[5] * c + V[9] * d) * -ey + (V[2] * a + V[6] * c + V[10] * d) * -ez < 0) continue; }
      const dx = (P[0] * ex / -ez - X) * asp, dy = P[5] * ey / -ez - Y, q = dx * dx + dy * dy;
      if (q < .0012) { const s = -ez + q * 60; if (s < bd) { bd = s; best = i; } }
    }
    return best;
  }
}
