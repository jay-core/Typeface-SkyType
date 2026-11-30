"""Geometry helpers for TrueType quadratic contours (shared by analyser and fixer)."""
import numpy as np

def split_contours(d, key):
    """Return list of (pts[N,2], on[N], global_index[N]) for master `key`."""
    pts = d[key]; out = []; s = 0
    for e in d['ends']:
        idx = np.arange(s, e + 1)
        out.append((pts[s:e + 1], np.array(d['flags'][s:e + 1], bool), idx))
        s = e + 1
    return out

def segments(pts, on):
    """Expand a quadratic contour into segments.
    Each seg: ('L', P0, P1, meta) or ('Q', P0, C, P1, meta); meta holds point indices
    (local); implied on-curve endpoints are recorded as ('imp', i_off_a, i_off_b)."""
    n = len(pts)
    if on.any():
        start = int(np.argmax(on))
    else:
        start = None
    segs = []
    if start is None:  # all off-curve: every on-curve implied
        for i in range(n):
            a, b, c = (i - 1) % n, i, (i + 1) % n
            P0 = (pts[a] + pts[b]) / 2; P1 = (pts[b] + pts[c]) / 2
            segs.append(('Q', P0, pts[b], P1, dict(p0=('imp', a, b), c=b, p1=('imp', b, c))))
        return segs
    order = [(start + k) % n for k in range(n)] + [start]
    cur = order[0]; cur_pt = pts[cur]; cur_ref = ('on', cur)
    offs = []
    for j in order[1:]:
        if on[j]:
            if not offs:
                segs.append(('L', cur_pt, pts[j], dict(p0=cur_ref, p1=('on', j))))
            else:
                for k, o in enumerate(offs):
                    if k == len(offs) - 1:
                        P1 = pts[j]; r1 = ('on', j)
                    else:
                        P1 = (pts[o] + pts[offs[k + 1]]) / 2; r1 = ('imp', o, offs[k + 1])
                    segs.append(('Q', cur_pt, pts[o], P1, dict(p0=cur_ref, c=o, p1=r1)))
                    cur_pt, cur_ref = P1, r1
            cur_pt = pts[j]; cur_ref = ('on', j); offs = []
        else:
            offs.append(j)
    return segs

def seg_eval(s, t):
    t = np.asarray(t, float)[:, None]
    if s[0] == 'L':
        P0, P1 = s[1], s[2]
        return P0 * (1 - t) + P1 * t, np.repeat((P1 - P0)[None], len(t), 0)
    P0, C, P1 = s[1], s[2], s[3]
    pos = (1 - t) ** 2 * P0 + 2 * t * (1 - t) * C + t ** 2 * P1
    der = 2 * ((1 - t) * (C - P0) + t * (P1 - C))
    return pos, der

def seg_curv(s, t):
    if s[0] == 'L':
        return np.zeros(len(np.atleast_1d(t)))
    P0, C, P1 = s[1], s[2], s[3]
    _, d1 = seg_eval(s, np.atleast_1d(t))
    d2 = 2 * (P1 - 2 * C + P0)
    cr = d1[:, 0] * d2[1] - d1[:, 1] * d2[0]
    nn = np.linalg.norm(d1, axis=1)
    with np.errstate(divide='ignore', invalid='ignore'):
        return np.where(nn > 1e-9, cr / nn ** 3, 0.0)

def flatten(contours_segs, steps=24):
    """Return list of polylines (one per contour) and a big array of edges [M,4]."""
    polys = []
    for segs in contours_segs:
        pl = []
        for s in segs:
            if s[0] == 'L':
                pl.append(s[1])
            else:
                p, _ = seg_eval(s, np.linspace(0, 1, steps, endpoint=False))
                pl.extend(p)
        polys.append(np.array(pl))
    edges = np.concatenate([np.hstack([p, np.roll(p, -1, 0)]) for p in polys]) if polys else np.zeros((0, 4))
    return polys, edges

def winding(edges, pt):
    x0, y0, x1, y1 = edges.T
    px, py = pt
    up = (y0 <= py) & (y1 > py); dn = (y0 > py) & (y1 <= py)
    cr = (x1 - x0) * (py - y0) - (px - x0) * (y1 - y0)
    return int(np.sum(up & (cr > 0)) - np.sum(dn & (cr < 0)))

def ray_hit(edges, S, N, skip=1.0):
    """First intersection distance of ray S + u*N with edges (u>skip); returns (u, edge_dir) or (None,None)."""
    x0, y0, x1, y1 = edges.T
    ex, ey = x1 - x0, y1 - y0
    den = N[0] * ey - N[1] * ex
    ok = np.abs(den) > 1e-12
    wx, wy = x0 - S[0], y0 - S[1]
    with np.errstate(divide='ignore', invalid='ignore'):
        u = (wx * ey - wy * ex) / den
        v = (wx * N[1] - wy * N[0]) / den
    m = ok & (u > skip) & (v >= 0) & (v <= 1)
    if not m.any():
        return None, None
    i = np.argmin(np.where(m, u, np.inf))
    d = np.array([ex[i], ey[i]]); d /= (np.linalg.norm(d) + 1e-12)
    return u[i], d

def angle_between(a, b):
    na, nb = np.linalg.norm(a), np.linalg.norm(b)
    if na < 1e-9 or nb < 1e-9:
        return 0.0
    c = np.clip(np.dot(a, b) / (na * nb), -1, 1)
    return float(np.degrees(np.arccos(c)))
