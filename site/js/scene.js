// One scanned scene, as exported from a real forward pass by experiments/export_scene.py
import { grid } from './curves.js';
const get = async u => { const r = await fetch(u); if (!r.ok) throw Error(`${u}: ${r.status}`); return r; };
const once = f => { const m = new Map(); return k => { if (!m.has(k)) m.set(k, f(k).catch(e => { m.delete(k); throw e; })); return m.get(k); }; };

export const SCENES = {
  living: { label: 'Living room', az: 2.72, el: .8 },
  bedroom: { label: 'Bedroom', az: .12, el: .82 },
  kitchen: { label: 'Kitchen', az: 4.5, el: .95 },
  dining: { label: 'Dining room', az: 5.35, el: .8 },
  street: { label: 'Street, LiDAR', az: -2.4, el: .62, fill: .93 },
};
const INDOOR = { wall: '#c3cede', floor: '#e6dccb', cabinet: '#b98a5a', bed: '#d9608a', chair: '#ef7d3b', sofa: '#7a63d6', table: '#2f9e79', door: '#a8563c', window: '#4aa3df', bookshelf: '#8d6e4f', picture: '#e0b030', counter: '#5fb0a5', desk: '#3f7f5f', curtain: '#c98bd0', refridgerator: '#5c6b86', shower: '#79c2d8', toilet: '#5a9fd4', sink: '#3b82b8', bathtub: '#8fb7d9', otherfurniture: '#8f97a6' };
const OUTDOOR = { barrier: '#a8563c', bicycle: '#e0b030', bus: '#d9608a', car: '#1f5eff', construction_vehicle: '#8d6e4f', motorcycle: '#c98bd0', pedestrian: '#ef5a2f', traffic_cone: '#f0a13a', trailer: '#5c6b86', truck: '#7a63d6', driveable_surface: '#c3cede', other_flat: '#d7d2c4', sidewalk: '#e3cfa8', terrain: '#b7cf9a', manmade: '#9aa6b8', vegetation: '#5fa86a' };
const NAMES = { refridgerator: 'fridge', otherfurniture: 'other', driveable_surface: 'road', construction_vehicle: 'construction vehicle', traffic_cone: 'traffic cone', other_flat: 'other flat', manmade: 'building', vegetation: 'plants' };
export const nice = n => NAMES[n] ?? n;
const rgb = h => [1, 3, 5].map(i => parseInt(h.slice(i, i + 2), 16));

export const load = once(async k => {
  const [m, b] = await Promise.all([get(`data/${k}.json`).then(r => r.json()), get(`data/${k}.bin`).then(r => r.arrayBuffer())]);
  const n = m.n, hex = m.classes.map(c => (m.kind === 'nuscenes' ? OUTDOOR : INDOOR)[c]);
  const s = { ...m, key: k, buf: b, pos: new Uint16Array(b, 0, n * 3), rgb: new Uint8Array(b, n * 6, n * 3), nor: new Int8Array(b, n * 9, n * 3), cls: new Uint8Array(b, n * 12, n), gt: new Uint8Array(b, n * 13, n), hex, pal: hex.map(rgb), view: SCENES[k] };
  s.ctr = m.size.map(v => v / m.ext / 2);
  s.voxel = (m.kind === 'nuscenes' ? .05 : .02) / m.ext;
  return s;
});
export const stages = once(async k => {
  const s = await load(k), b = await get(`data/${k}.st`).then(r => r.arrayBuffer());
  return s.stages.map(t => ({ ...t, pos: t.own ? new Uint16Array(b.slice(t.at, t.at + t.n * 6)) : s.pos, col: new Uint8Array(b, t.at + (t.own ? t.n * 6 : 0), t.n * 3) }));
});
export const attention = once(async k => {
  const s = await load(k), b = await get(`data/${k}.att`).then(r => r.arrayBuffer());
  return s.attention.map(a => ({ ...a, ids: new Uint32Array(b, a.at, a.n), w: new Uint8Array(b, a.at + a.n * 4, a.n) }));
});
// the cell of every point at one level of the network: cells are twice as wide at each level
export function cells(s, pos, lv) {
  s.grid ??= grid(s);
  if (!lv) return s.grid.g;
  const f = s.ext / 65535 / s.vox / 2 ** lv, out = new Uint16Array(pos.length);
  for (let i = 0; i < pos.length; i++) out[i] = Math.max(0, Math.floor(pos[i] * f - s.phase[i % 3] / 2 ** lv));
  return out;
}
export const cellKey = (g, i, sh = 0) => ((g[i * 3] >> sh) * 1024 + (g[i * 3 + 1] >> sh)) * 1024 + (g[i * 3 + 2] >> sh);
// normals of pooled points: the mean over the points they stand for
export function normals(s, pos, lv) {
  const c = cells(s, pos, lv), { g } = s.grid, m = new Map(), out = new Int8Array(pos.length);
  for (let i = 0; i < s.n; i++) { const q = cellKey(g, i, lv); let v = m.get(q); if (!v) m.set(q, v = [0, 0, 0]); for (let j = 0; j < 3; j++) v[j] += s.nor[i * 3 + j]; }
  for (let i = 0; i < pos.length / 3; i++) { const v = m.get(cellKey(c, i)); if (!v) continue; const l = Math.hypot(...v) || 1; for (let j = 0; j < 3; j++) out[i * 3 + j] = v[j] / l * 127; }
  return out;
}
