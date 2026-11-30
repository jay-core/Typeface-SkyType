"""Per-sample stroke-thickness map for every glyph and master.

For each sample on each contour (same parameter in every master) we record:
  glyph, contour, seg, t, seg kind (L/Q), tangent angle (deg, 0=horizontal stroke edge),
  position, inward normal, thickness per master, hit (contour,seg) per master.
"""
import sys, pickle, numpy as np
from multiprocessing import Pool
sys.path.insert(0, __file__.rsplit('/', 1)[0])
from geom import split_contours, segments, seg_eval, flatten, winding, ray_hit

MASTERS = ['thin', 'reg', 'bold']
STEPS = 24


def glyph_map(args):
    gn, d = args
    if d is None:
        return gn, []
    SEG = {m: [segments(p, o) for (p, o, _) in split_contours(d, m)] for m in MASTERS}
    per = {}
    for m in MASTERS:
        polys, edges = flatten(SEG[m], STEPS)
        eid = []
        for ci, segs in enumerate(SEG[m]):
            for k, s in enumerate(segs):
                eid += [(ci, k)] * (1 if s[0] == 'L' else STEPS)
        x0, y0, x1, y1 = edges.T
        L = np.hypot(x1 - x0, y1 - y0) + 1e-9
        rows = []
        for ci, segs in enumerate(SEG[m]):
            for k, s in enumerate(segs):
                ts = np.array([.2, .5, .8]) if s[0] == 'L' else np.linspace(.05, .95, 7)
                pos, der = seg_eval(s, ts)
                for t, P, D in zip(ts, pos, der):
                    nd = np.linalg.norm(D)
                    if nd < 1e-6:
                        rows.append(None); continue
                    N = np.array([D[1], -D[0]]) / nd
                    if winding(edges, P + 1.5 * N) == 0:
                        N = -N
                    u, hd = ray_hit(edges, P, N, 0.5)
                    if u is None or abs(np.dot(N, hd)) > 0.5:
                        rows.append(None); continue
                    H = P + u * N
                    de = np.abs((x1 - x0) * (H[1] - y0) - (y1 - y0) * (H[0] - x0)) / L
                    ang = np.degrees(np.arctan2(D[1], D[0])) % 180
                    rows.append(dict(c=ci, k=k, t=float(t), kind=s[0], ang=float(ang), P=P, N=N, T=float(u), hit=eid[int(np.argmin(de))]))
        per[m] = rows
    out = []
    for j, r in enumerate(per['reg']):
        a, b = per['thin'][j], per['bold'][j]
        if r is None or a is None or b is None:
            continue
        if not (r['hit'] == a['hit'] == b['hit']):
            continue
        out.append(dict(g=gn, c=r['c'], k=r['k'], t=r['t'], kind=r['kind'], ang=r['ang'], P=r['P'], hit=r['hit'],
                        Pm={'thin': a['P'], 'bold': b['P']}, Nm={'thin': a['N'], 'reg': r['N'], 'bold': b['N']},
                        T={'thin': a['T'], 'reg': r['T'], 'bold': b['T']}))
    return gn, out


def build(masters_pkl, out_pkl, only=None):
    m = pickle.load(open(masters_pkl, 'rb'))
    items = [(g, d) for g, d in m.items() if only is None or g in only]
    with Pool() as pool:
        res = dict(pool.map(glyph_map, items, chunksize=4))
    pickle.dump(res, open(out_pkl, 'wb'))
    return res


if __name__ == '__main__':
    build(sys.argv[1], sys.argv[2])
