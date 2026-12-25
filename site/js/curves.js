// The four curves of PTv3 in plain JavaScript. Same bit order and axis swaps as the authors' code
// (serialization/default.py, z_order.py, hilbert.py); tests/curves.mjs checks the keys against theirs.
export const CURVES = { z: 'Z-order', 'z-trans': 'Trans Z-order', hilbert: 'Hilbert', 'hilbert-trans': 'Trans Hilbert' };

export function zkey(x, y, z, b) {
  let k = 0;
  for (let i = b - 1; i >= 0; i--) k = k * 8 + ((x >> i & 1) << 2 | (y >> i & 1) << 1 | (z >> i & 1));
  return k;
}
// John Skilling's transform (2004): coordinates to the "transpose" of the Hilbert index
export function hkey(a, b, c, bits) {
  let x = a, y = b, z = c, t;
  for (let q = 1 << (bits - 1); q > 1; q >>= 1) {
    const p = q - 1;
    if (x & q) x ^= p;
    if (y & q) x ^= p; else { t = (x ^ y) & p; x ^= t; y ^= t; }
    if (z & q) x ^= p; else { t = (x ^ z) & p; x ^= t; z ^= t; }
  }
  y ^= x; z ^= y; t = 0;
  for (let q = 1 << (bits - 1); q > 1; q >>= 1) if (z & q) t ^= q - 1;
  return zkey(x ^ t, y ^ t, z ^ t, bits);
}
export const key = (curve, x, y, z, bits) => curve === 'z' ? zkey(x, y, z, bits) : curve === 'z-trans' ? zkey(y, x, z, bits) : curve === 'hilbert' ? hkey(x, y, z, bits) : hkey(y, x, z, bits);

// voxel of every point, rebuilt from the file's 16-bit positions
export function grid(s) {
  const n = s.n, g = new Uint16Array(n * 3), f = s.ext / 65535 / s.vox;
  let m = 0;
  for (let i = 0; i < n * 3; i++) { const v = Math.max(0, Math.floor(s.pos[i] * f - s.phase[i % 3])); g[i] = v; if (v > m) m = v; }
  return { g, bits: 32 - Math.clz32(m) };
}
// order[k] = which point is k-th in line; rank[i] = where point i stands
export function serialize(g, bits, curve) {
  const n = g.length / 3, k = new Float64Array(n), big = 2 ** Math.ceil(Math.log2(n)), order = new Uint32Array(n), rank = new Uint32Array(n);
  for (let i = 0; i < n; i++) k[i] = key(curve, g[i * 3], g[i * 3 + 1], g[i * 3 + 2], bits) * big + i;
  k.sort();
  for (let j = 0; j < n; j++) { const i = k[j] % big; order[j] = i; rank[i] = j; }
  return { order, rank };
}
