"""The four rooms shown on the page: scan id, and the box (in wall-aligned metres) that keeps the main room."""
import numpy as np

ROOMS = {
    'living': ('42445966', [(.55, -1.55), (3.35, -1.55), (5.2, 4.45), (.95, 4.3)]),
    'bedroom': ('42446093', [(.42, -1.1), (3.95, -1.1), (3.6, 3.05), (.42, 3.05)]),
    'kitchen': ('42898519', [(-3.8, 1.9), (-.5, 1.9), (-.5, .8), (1, .8), (1, 4.75), (-3.8, 4.75)]),
    'dining': ('42444946', [(-1, -2.35), (3.75, -2.35), (3.75, 1.62), (-1, 1.62)]),
}


def wall_angle(n):
    """direction of the walls, from the horizontal normals, modulo 90 degrees"""
    h = n[np.abs(n[:, 2]) < .2]
    a = np.degrees(np.arctan2(h[:, 1], h[:, 0])) % 90
    c = np.bincount((a * 2).astype(int) % 180, minlength=180).astype(float)
    c = np.convolve(np.concatenate([c[-3:], c, c[:3]]), np.ones(7), 'valid')
    return c.argmax() / 2


def align(xyz, n):
    t = np.radians(-wall_angle(n))
    R = np.array([[np.cos(t), -np.sin(t), 0], [np.sin(t), np.cos(t), 0], [0, 0, 1]], np.float32)
    p = xyz @ R.T
    p[:, 2] -= np.percentile(p[:, 2], .5)
    return p, n @ R.T


def inside(p, poly):
    x, y = p[:, 0], p[:, 1]
    r = np.zeros(len(p), bool)
    for (x0, y0), (x1, y1) in zip(poly, poly[1:] + poly[:1]):
        if y0 != y1:
            r ^= ((y0 > y) != (y1 > y)) & (x < (x1 - x0) * (y - y0) / (y1 - y0) + x0)
    return r


def room(folder, name):
    from rooms import dense, mesh
    sid, poly = ROOMS[name]
    x, c, n, f = mesh(f'{folder}/{sid}.ply')
    x, n = align(x, n)
    x, c, n = dense(x, c, n, f)
    k = inside(x, poly)
    # keep the floor up to 2.1 m: without the ceiling the room can be seen from above
    z = x[k & (n[:, 2] > .8), 2]
    h, e = np.histogram(z[z < np.percentile(z, 60)], 200)
    floor = e[h.argmax()]
    k &= (x[:, 2] > floor - .1) & (x[:, 2] < floor + 2.1)
    return x[k].astype(np.float32), c[k], n[k]
