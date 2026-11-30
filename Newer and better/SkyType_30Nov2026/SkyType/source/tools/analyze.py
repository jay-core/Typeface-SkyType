"""Contour quality analyser for a 3-master (thin / reg / bold) quadratic font.

Checks, per glyph and master (Regular = reference, read-only):
  g1      tangent kinks at nodes that are smooth in Regular
  g1inst  kinks that only appear in interpolated instances (handle-ratio mismatch)
  g2      curvature-continuity jumps at smooth / implied nodes, relative to Regular
  weight  stroke-thickness profile wobble along each contour (local dips/bulges)
  mono    thickness not monotonic Thin <= Regular <= Bold
  extr    curve bulges past its on-curve ends (missing extreme) not present in Regular
  zone    vertical alignment drift vs Regular zones
  flip    handle direction reversed vs Regular (interpolation loop risk)
  xsect   self/contour intersections in masters or instances
"""
import sys, json, pickle, numpy as np
from multiprocessing import Pool
sys.path.insert(0, __file__.rsplit('/', 1)[0])
from geom import split_contours, segments, seg_eval, seg_curv, flatten, winding, ray_hit, angle_between

MASTERS = ['thin', 'reg', 'bold']
INST = {150: ('thin', 'reg', 1/6), 200: ('thin', 'reg', 1/3), 250: ('thin', 'reg', .5), 300: ('thin', 'reg', 2/3),
        350: ('thin', 'reg', 5/6), 450: ('reg', 'bold', 1/6), 500: ('reg', 'bold', 1/3), 550: ('reg', 'bold', .5),
        600: ('reg', 'bold', 2/3), 650: ('reg', 'bold', 5/6)}
ZONES = None


def node_angles(pts, on):
    """For each explicit on-curve node: (i, prev, next, angle, minlen, kind)."""
    n = len(pts); res = []
    for i in range(n):
        if not on[i]:
            continue
        a, b = (i - 1) % n, (i + 1) % n
        vin, vout = pts[i] - pts[a], pts[b] - pts[i]
        li, lo = np.linalg.norm(vin), np.linalg.norm(vout)
        kind = ('c' if not on[a] else 'l') + ('c' if not on[b] else 'l')
        res.append((i, a, b, angle_between(vin, vout), min(li, lo), kind))
    return res


def rounding_tol(minlen):
    return max(1.0, np.degrees(np.arctan2(0.75, max(minlen, 1e-6))))


def analyse_glyph(args):
    gn, d = args
    if d is None:
        return gn, {}
    F = {k: [] for k in ['g1', 'g1inst', 'g2', 'weight', 'mono', 'extr', 'zone', 'flip', 'xsect', 'regnote']}
    C = {m: split_contours(d, m) for m in MASTERS}
    SEG = {m: [segments(p, o) for (p, o, _) in C[m]] for m in MASTERS}
    # ---- G1 at masters + flips
    for ci in range(len(C['reg'])):
        pr, on, gidx = C['reg'][ci]
        nr = node_angles(pr, on)
        for (i, a, b, ang_r, ml_r, kind) in nr:
            smooth_r = ang_r <= rounding_tol(ml_r) + 0.5 and kind != 'll'
            near = (not smooth_r) and ang_r < 10 and kind != 'll'
            if near and ml_r > 30:
                F['regnote'].append(dict(pt=int(gidx[i]), angle=round(ang_r, 2), note='Regular itself not tangent-continuous (read-only)'))
            for m in ['thin', 'bold']:
                pm = C[m][ci][0]
                vin, vout = pm[i] - pm[a], pm[b] - pm[i]
                ang_m = angle_between(vin, vout); ml_m = min(np.linalg.norm(vin), np.linalg.norm(vout))
                if smooth_r:
                    tol = rounding_tol(ml_m)
                    if ang_m > tol + 0.5 and ml_m * np.sin(np.radians(ang_m)) > 1.0:
                        F['g1'].append(dict(m=m, pt=int(gidx[i]), angle=round(ang_m, 2), reg=round(ang_r, 2),
                                            offset=round(float(ml_m * np.sin(np.radians(ang_m))), 2), kind=kind))
        # flips: off-curve handle direction reversed vs regular
        n = len(pr)
        for i in range(n):
            j = (i + 1) % n
            vr = pr[j] - pr[i]
            for m in ['thin', 'bold']:
                pm = C[m][ci][0]; vm = pm[j] - pm[i]
                if np.linalg.norm(vr) > 4 and np.linalg.norm(vm) > 4 and np.dot(vr, vm) < 0:
                    F['flip'].append(dict(m=m, pts=[int(gidx[i]), int(gidx[j])]))
    # ---- G1 in instances
    for w, (ma, mb, t) in INST.items():
        for ci in range(len(C['reg'])):
            pa, on, gidx = C[ma][ci]; pb = C[mb][ci][0]
            pi = pa * (1 - t) + pb * t
            ea = {x[0]: x[3] for x in node_angles(pa, on)}; eb = {x[0]: x[3] for x in node_angles(pb, on)}
            er = {x[0]: x for x in node_angles(C['reg'][ci][0], on)}
            for (i, a, b, ang, ml, kind) in node_angles(pi, on):
                rr = er[i]
                if kind == 'll' or rr[3] > rounding_tol(rr[4]) + 0.5:
                    continue
                excess = ang - max(ea[i], eb[i])
                if excess > 1.0 and ml * np.sin(np.radians(ang)) > 1.0:
                    F['g1inst'].append(dict(w=w, pt=int(gidx[i]), angle=round(ang, 2), masters=[round(ea[i], 2), round(eb[i], 2)]))
    # ---- G2 at smooth nodes / implied nodes
    def g2_list(segs):
        out = []
        for k in range(len(segs)):
            s0, s1 = segs[k], segs[(k + 1) % len(segs)]
            if s0[0] == 'Q' and s1[0] == 'Q':
                ki = float(seg_curv(s0, [1.0])[0]); ko = float(seg_curv(s1, [0.0])[0])
                out.append((k, ki, ko))
        return out
    for ci in range(len(C['reg'])):
        gr = g2_list(SEG['reg'][ci]); gidx = C['reg'][ci][2]
        for m in ['thin', 'bold']:
            gm = g2_list(SEG[m][ci])
            for (k, ki_r, ko_r), (_, ki_m, ko_m) in zip(gr, gm):
                ref = SEG['reg'][ci][k][4]['p1']
                # only nodes smooth in Regular (implied always smooth)
                if ref[0] == 'on':
                    pr, on, _ = C['reg'][ci]; i = ref[1]; nn = len(pr)
                    if angle_between(pr[i] - pr[(i - 1) % nn], pr[(i + 1) % nn] - pr[i]) > 3:
                        continue
                big = lambda a, b: max(abs(a), abs(b)) > 1 / 4000
                if not (big(ki_r, ko_r) and big(ki_m, ko_m)):
                    continue
                if np.sign(ki_r) != np.sign(ko_r) or np.sign(ki_m) != np.sign(ko_m):
                    if np.sign(ki_r) * np.sign(ko_r) != np.sign(ki_m) * np.sign(ko_m) and min(abs(ki_m), abs(ko_m)) > 1 / 3000:
                        F['g2'].append(dict(m=m, node=str(ref), pt=int(gidx[ref[1]]), why='inflection appears/disappears', reg=[ki_r, ko_r], mst=[ki_m, ko_m]))
                    continue
                jr = abs(np.log(abs(ki_r) / abs(ko_r))); jm = abs(np.log(abs(ki_m) / abs(ko_m)))
                if jm - jr > np.log(1.8) and jm > np.log(2.2):
                    F['g2'].append(dict(m=m, node=str(ref), pt=int(gidx[ref[1]]), ratio=round(float(np.exp(jm)), 2), reg_ratio=round(float(np.exp(jr)), 2)))
    # ---- stroke thickness profiles
    prof = {}
    for m in MASTERS:
        polys, edges = flatten(SEG[m], 24)
        # edge -> (contour, segment) id
        eid = []
        for ci, segs in enumerate(SEG[m]):
            for k, s in enumerate(segs):
                eid += [(ci, k)] * (1 if s[0] == 'L' else 24)
        rows = []
        for ci, segs in enumerate(SEG[m]):
            for k, s in enumerate(segs):
                ts = np.array([.25, .5, .75]) if s[0] == 'L' else np.linspace(.1, .9, 5)
                pos, der = seg_eval(s, ts)
                for t, P, D in zip(ts, pos, der):
                    nd = np.linalg.norm(D)
                    if nd < 1e-6:
                        rows.append((ci, k, t, np.nan, None, s[0])); continue
                    N = np.array([D[1], -D[0]]) / nd
                    if winding(edges, P + 1.5 * N) == 0:
                        N = -N
                    u, hd = ray_hit(edges, P, N, 0.5)
                    if u is None or abs(np.dot(N, hd)) > 0.45:
                        rows.append((ci, k, t, np.nan, None, s[0])); continue
                    # identify hit edge id
                    x0, y0, x1, y1 = edges.T
                    H = P + u * N
                    de = np.abs((x1 - x0) * (H[1] - y0) - (y1 - y0) * (H[0] - x0)) / (np.hypot(x1 - x0, y1 - y0) + 1e-9)
                    rows.append((ci, k, t, u, eid[int(np.argmin(de))], s[0]))
        prof[m] = rows
    R = prof['reg']
    for m in ['thin', 'bold']:
        M = prof[m]
        # per contour sequence
        for ci in range(len(SEG['reg'])):
            idx = [j for j, r in enumerate(R) if r[0] == ci]
            D = []; ok = []
            for j in idx:
                r, q = R[j], M[j]
                valid = not np.isnan(r[3]) and not np.isnan(q[3]) and r[4] == q[4] and r[5] == 'Q'
                ok.append(valid); D.append(q[3] - r[3] if valid else np.nan)
            D = np.array(D); n = len(D)
            for jj in range(n):
                if not ok[jj]:
                    continue
                nb = [D[(jj + o) % n] for o in (-2, -1, 1, 2) if ok[(jj + o) % n] and R[idx[(jj + o) % n]][1] in
                      (R[idx[jj]][1] - 1, R[idx[jj]][1], R[idx[jj]][1] + 1) or False]
                nb = [x for x in nb if not np.isnan(x)]
                if len(nb) < 3:
                    continue
                res = D[jj] - np.median(nb)
                thr = max(4.0, 0.12 * abs(np.median(nb)))
                if abs(res) > thr:
                    r = R[idx[jj]]
                    F['weight'].append(dict(m=m, contour=ci, seg=int(r[1]), t=round(float(r[2]), 2), dev=round(float(res), 1),
                                            delta=round(float(D[jj]), 1), local=round(float(np.median(nb)), 1),
                                            reg_th=round(float(r[3]), 1)))
    for j, r in enumerate(R):
        a, b = prof['thin'][j], prof['bold'][j]
        if any(np.isnan(x[3]) for x in (r, a, b)) or not (r[4] == a[4] == b[4]):
            continue
        if a[3] > r[3] + 1.5 or b[3] < r[3] - 1.5:
            F['mono'].append(dict(contour=r[0], seg=int(r[1]), t=round(float(r[2]), 2), th=[round(float(a[3]), 1), round(float(r[3]), 1), round(float(b[3]), 1)]))
    # ---- extremes
    def bulges(segs):
        out = []
        for s in segs:
            if s[0] != 'Q':
                out.append((0, 0)); continue
            P0, Cc, P1 = s[1], s[2], s[3]; bx = by = 0.0
            for ax in (0, 1):
                den = P0[ax] - 2 * Cc[ax] + P1[ax]
                if abs(den) > 1e-9:
                    t = (P0[ax] - Cc[ax]) / den
                    if 0.02 < t < 0.98:
                        v = (1 - t) ** 2 * P0[ax] + 2 * t * (1 - t) * Cc[ax] + t * t * P1[ax]
                        b = max(v - max(P0[ax], P1[ax]), min(P0[ax], P1[ax]) - v, 0)
                        if ax == 0: bx = b
                        else: by = b
            out.append((bx, by))
        return out
    for ci in range(len(SEG['reg'])):
        br = bulges(SEG['reg'][ci])
        for m in ['thin', 'bold']:
            bm = bulges(SEG[m][ci])
            for k, (r, q) in enumerate(zip(br, bm)):
                for ax in (0, 1):
                    if q[ax] > 0.5 and q[ax] > r[ax] + 0.4:
                        F['extr'].append(dict(m=m, contour=ci, seg=k, axis='xy'[ax], bulge=round(float(q[ax]), 2), reg=round(float(r[ax]), 2)))
    # ---- zones: on-curve points lying on a Regular zone must stay on it if they did not move far
    if ZONES:
        pr = d['reg']
        for i, onf in enumerate(d['flags']):
            if not onf:
                continue
            y = pr[i, 1]
            if y in ZONES:
                for m in ['thin', 'bold']:
                    ym = d[m][i, 1]
                    if 0 < abs(ym - y) <= 6:
                        F['zone'].append(dict(m=m, pt=i, reg_y=float(y), y=float(ym)))
    # ---- intersections (masters + mid instances)
    locs = {m: [p for (p, o, g) in C[m]] for m in MASTERS}
    for w in (250, 550):
        ma, mb, t = INST[w]
        locs[w] = [a[0] * (1 - t) + b[0] * t for a, b in zip(C[ma], C[mb])]
    for key, pl in locs.items():
        segs_all = [segments(p, C['reg'][ci][1]) for ci, p in enumerate(pl)]
        polys, _ = flatten(segs_all, 8)
        cnt = 0
        E = [np.hstack([p, np.roll(p, -1, 0)]) for p in polys]
        for a in range(len(E)):
            for b in range(a, len(E)):
                A, B = E[a], E[b]
                p, r = A[:, None, :2], A[:, None, 2:] - A[:, None, :2]
                q, s = B[None, :, :2], B[None, :, 2:] - B[None, :, :2]
                rxs = r[..., 0] * s[..., 1] - r[..., 1] * s[..., 0]
                qp = q - p
                with np.errstate(divide='ignore', invalid='ignore'):
                    tt = (qp[..., 0] * s[..., 1] - qp[..., 1] * s[..., 0]) / rxs
                    uu = (qp[..., 0] * r[..., 1] - qp[..., 1] * r[..., 0]) / rxs
                hit = (np.abs(rxs) > 1e-9) & (tt > 1e-6) & (tt < 1 - 1e-6) & (uu > 1e-6) & (uu < 1 - 1e-6)
                if a == b:
                    na = len(A); ii, jj = np.nonzero(hit)
                    hit_n = np.sum((np.abs(ii - jj) > 1) & (np.abs(ii - jj) < na - 1))
                else:
                    hit_n = int(hit.sum())
                cnt += int(hit_n)
        if cnt:
            F['xsect'].append(dict(where=str(key), crossings=cnt))
    return gn, {k: v for k, v in F.items() if v}


def run(masters_pkl, out_json, zones=None):
    global ZONES
    ZONES = set(zones or [])
    m = pickle.load(open(masters_pkl, 'rb'))
    with Pool() as pool:
        res = dict(pool.map(analyse_glyph, list(m.items()), chunksize=4))
    json.dump(res, open(out_json, 'w'), indent=1, default=float)
    return res


def summary(res, label=''):
    keys = ['g1', 'g1inst', 'g2', 'weight', 'mono', 'extr', 'zone', 'flip', 'xsect', 'regnote']
    print(f'== {label}  glyphs with any issue: {sum(1 for v in res.values() if any(k in v for k in keys[:-1]))}')
    for k in keys:
        gl = [g for g, v in res.items() if k in v]
        n = sum(len(v[k]) for v in res.values() if k in v)
        print(f'  {k:7s} findings={n:5d} glyphs={len(gl):4d}  e.g. {gl[:12]}')


if __name__ == '__main__':
    zones = [float(z) for z in sys.argv[3].split(',')] if len(sys.argv) > 3 else None
    summary(run(sys.argv[1], sys.argv[2], zones), sys.argv[2])
