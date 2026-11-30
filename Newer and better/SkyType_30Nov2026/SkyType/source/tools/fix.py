"""Correct Thin / Bold masters against the read-only Regular.

Stages
  1 clone sync   contours identical (up to translation) in Regular between a glyph and its NFD
                 base letter / spacing accent, or whole homoglyphs, are made identical in every
                 master (base wins for bodies; majority shape wins for marks, own position kept).
  2 weight norm  per glyph and stroke class (curve/straight x H/D/V) the master/Regular thickness
                 ratio is compared with the consensus band of its case group.  Glyph classes
                 inside the band are untouched (designed variation); outliers are scaled toward
                 the consensus, preserving their own modulation along the stroke.  The change is
                 applied as a smooth control-polygon (Tiller-Hanson) offset on the side of the
                 stroke that carries the weight change.
  3 G1 / ratio   nodes smooth in Regular are made tangent-continuous in the master with the
                 Regular handle ratio, so every instance between masters stays smooth.
  4 zones        on-curve points sitting on a Regular alignment zone are snapped back to it.
Regular coordinates are never written (asserted).
"""
import sys, os, pickle, json, tempfile, unicodedata, numpy as np
from collections import defaultdict, Counter
from multiprocessing import Pool
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from geom import split_contours, segments, seg_eval, flatten, winding, angle_between
import weightmap

MARKS = {0x300: 0x60, 0x301: 0xB4, 0x302: 0x2C6, 0x303: 0x2DC, 0x304: 0xAF, 0x306: 0x2D8, 0x307: 0x2D9,
         0x308: 0xA8, 0x30A: 0x2DA, 0x30B: 0x2DD, 0x30C: 0x2C7, 0x327: 0xB8, 0x328: 0x2DB, 0x326: 0xB8}
EDITABLE = ['thin', 'bold']
PARAMS = dict(blob=1.7, corner=0.55, min_samples=4, tol_min=0.02, sigma=55.0, kappa=0.6)


def glyph_group(u):
    if u is None:
        return 'other'
    c = unicodedata.category(chr(u)); n = unicodedata.name(chr(u), '')
    if 'SUPERSCRIPT' in n or 'SUBSCRIPT' in n or 'VULGAR' in n or u in (0xAA, 0xBA):
        return 'small'
    if c == 'Ll': return 'lc'
    if c in ('Lu', 'Lt'): return 'uc'
    if c == 'Nd': return 'fig'
    return 'other'


# ---------------------------------------------------------------- stage 1: clone sync
class Clones:
    def __init__(self, M, cmap):
        self.M = M
        rev = {}
        for u, g in cmap.items():
            rev.setdefault(g, u)
        uni2g = dict(cmap)
        self.homo = []            # (src, dst)
        self.body = []            # (src, src_idx, dst, dst_idx, offset)
        self.mark = defaultdict(list)   # key -> [(glyph, idx, reg_offset_from_first)]
        self.targets = defaultdict(set) # glyph -> contour indices owned by a clone relation
        sig = defaultdict(list)
        for g, d in M.items():
            if d is not None:
                sig[(tuple(d['ends']), tuple(d['flags']), d['reg'].tobytes())].append(g)
        for grp in sig.values():
            if len(grp) > 1:
                grp.sort(key=lambda g: rev.get(g, 1 << 30))
                for g in grp[1:]:
                    self.homo.append((grp[0], g))
                    self.targets[g] |= set(range(len(M[g]['ends'])))
        homo_dst = {g for _, g in self.homo}
        for g, d in M.items():
            if d is None or g in homo_dst or rev.get(g) is None:
                continue
            dec = unicodedata.normalize('NFD', chr(rev[g]))
            if len(dec) < 2:
                continue
            base = uni2g.get(ord(dec[0]))
            marks = [uni2g.get(MARKS.get(ord(ch), -1)) for ch in dec[1:]]
            cg = split_contours(d, 'reg')
            used = set()
            if base and M.get(base):
                for si, (ps, os_, gs) in enumerate(split_contours(M[base], 'reg')):
                    for ci, (p, o, gi) in enumerate(cg):
                        if ci in used or len(p) != len(ps) or not np.array_equal(o, os_):
                            continue
                        off = p[0] - ps[0]
                        if np.array_equal(p, ps + off):
                            self.body.append((base, gs, g, gi, off)); used.add(ci); break
            for mk in marks:
                if not mk or not M.get(mk):
                    continue
                for (ps, os_, gs) in split_contours(M[mk], 'reg'):
                    for ci, (p, o, gi) in enumerate(cg):
                        if ci in used or len(p) != len(ps) or not np.array_equal(o, os_):
                            continue
                        off = p[0] - ps[0]
                        if np.array_equal(p, ps + off):
                            key = (mk, gs[0])
                            if not self.mark[key]:
                                self.mark[key].append((mk, gs))
                            self.mark[key].append((g, gi)); used.add(ci); break
        for key in self.mark:
            self.mark[key].sort(key=lambda t: rev.get(t[0], 1 << 30))
            self.targets[g] |= used
        # exact-equal contours shared by unrelated glyphs (e.g. o / Greek omicron outer)
        self.shared = []
        key = defaultdict(list)
        for g, d in M.items():
            if d is None or g in homo_dst:
                continue
            for ci, (p, o, gi) in enumerate(split_contours(d, 'reg')):
                if ci not in self.targets.get(g, ()):
                    key[(o.tobytes(), p.tobytes())].append((g, ci, gi))
        for mem in key.values():
            if len({m[0] for m in mem}) < 2:
                continue
            mem.sort(key=lambda m: rev.get(m[0], 1 << 30))
            latin = [m for m in mem if rev.get(m[0], 1 << 30) < 0x250]
            src = latin[0] if latin else mem[0]
            for g, ci, gi in mem:
                if (g, ci) == src[:2]:
                    continue
                small = all(np.abs(M[g][m][gi] - M[src[0]][m][src[2]]).max() <= 3 for m in EDITABLE)
                if latin or small:
                    self.shared.append((src[0], src[2], g, gi))
                    self.targets[g].add(ci)
        self.base = {}
        for g in M:
            u = rev.get(g)
            if u is not None and M[g] is not None:
                dec = unicodedata.normalize('NFD', chr(u))
                if len(dec) > 1 and uni2g.get(ord(dec[0])) in M:
                    self.base[g] = uni2g[ord(dec[0])]

    def sync(self, log, tag):
        M = self.M; n = 0
        for m in EDITABLE:
            for src, g in self.homo:
                if not np.array_equal(M[g][m], M[src][m]):
                    log.append(dict(stage='clone', kind='homoglyph', when=tag, glyph=g, src=src, master=m,
                                    maxdiff=float(np.abs(M[g][m] - M[src][m]).max())))
                    M[g][m] = M[src][m].copy(); n += 1
            for src, gs, g, gi, off in self.body:
                want = M[src][m][gs] + off
                if not np.array_equal(M[g][m][gi], want):
                    log.append(dict(stage='clone', kind='body', when=tag, glyph=g, src=src, master=m,
                                    maxdiff=float(np.abs(M[g][m][gi] - want).max())))
                    M[g][m][gi] = want; n += 1
            for src, gs, g, gi in self.shared:
                want = M[src][m][gs]
                if not np.array_equal(M[g][m][gi], want):
                    log.append(dict(stage='clone', kind='shared', when=tag, glyph=g, src=src, master=m,
                                    maxdiff=float(np.abs(M[g][m][gi] - want).max())))
                    M[g][m][gi] = want.copy(); n += 1
            for key, members in self.mark.items():
                # accents: same Regular height -> identical master delta (shape + movement);
                # majority delta wins, Latin glyph preferred on ties
                byy = defaultdict(list)
                for g, gi in members:
                    byy[float(M[g]['reg'][gi][0, 1])].append((g, gi))
                for ymem in byy.values():
                    if len(ymem) < 2:
                        continue
                    deltas = [np.round(M[g][m][gi] - M[g]['reg'][gi]) for g, gi in ymem]
                    cnt = Counter(dl.tobytes() for dl in deltas)
                    order = {dl.tobytes(): i for i, dl in reversed(list(enumerate(deltas)))}
                    best = max(cnt, key=lambda k: (cnt[k], -order[k]))
                    ref = deltas[order[best]]
                    for (g, gi), dl in zip(ymem, deltas):
                        if dl.tobytes() != best:
                            want = M[g]['reg'][gi] + ref
                            log.append(dict(stage='clone', kind='mark', when=tag, glyph=g, src=key[0], master=m,
                                            maxdiff=float(np.abs(M[g][m][gi] - want).max())))
                            M[g][m][gi] = want; n += 1
        return n


# ---------------------------------------------------------------- stage 2: weight normalisation
def orient(ang):
    phi = min(ang, 180 - ang)            # 0 = horizontal stroke edge, 90 = vertical
    return 'H' if phi < 15 else ('V' if phi > 75 else ('D' if 30 < phi < 60 else None)), phi


def contour_meta(d):
    C = split_contours(d, 'reg')
    segs = [segments(p, o) for (p, o, _) in C]
    polys, _ = flatten(segs, 8)
    depth = []
    for i, p in enumerate(polys):
        dd = 0
        for j, q in enumerate(polys):
            if i != j and winding(np.hstack([q, np.roll(q, -1, 0)]), p[0]) != 0:
                dd += 1
        depth.append(dd)
    sgn = []
    for ci, (pr, on, gidx) in enumerate(C):
        x, y = pr[:, 0], pr[:, 1]
        area = 0.5 * np.sum(x * np.roll(y, -1) - np.roll(x, -1) * y)
        sgn.append(-1.0 if (area > 0) == (depth[ci] % 2 == 0) else 1.0)
    corners = []
    for (p, o, _) in C:
        n = len(p)
        for i in range(n):
            if o[i] and angle_between(p[i] - p[(i - 1) % n], p[(i + 1) % n] - p[i]) > 25:
                corners.append(p[i])
    return C, segs, depth, sgn, (np.array(corners) if corners else np.zeros((0, 2)))


def valid_samples(d, rows, stem, skip_contours, mark_cs=(), body_group='lc'):
    C, segs, depth, sgn, corners = contour_meta(d)
    out = []
    for s in rows:
        if s['c'] in skip_contours:
            continue
        s = dict(s, hit_synced=s['hit'][0] in skip_contours)
        Tr = s['T']['reg']
        if Tr > PARAMS['blob'] * stem or Tr < 0.25 * stem:
            continue
        P = s['P']; H = P + Tr * s['Nm']['reg']
        if len(corners):
            dc = min(np.min(np.hypot(*(corners - P).T)), np.min(np.hypot(*(corners - H).T)))
            if dc < PARAMS['corner'] * Tr:
                continue
        o, phi = orient(s['ang'])
        out.append((s, o, phi, 'mark' if s['c'] in mark_cs else body_group))
    return out


def glyph_ratios(samples):
    acc = defaultdict(lambda: defaultdict(list))
    for s, o, phi, grp in samples:
        if o is None:
            continue
        for m in EDITABLE:
            acc[(grp, s['kind'], o)][m].append(s['T'][m] / s['T']['reg'])
    return {k: {m: (float(np.median(v)), len(v)) for m, v in mm.items()} for k, mm in acc.items()}


TOL = {'lc': {'V': 0.045, 'H': 0.10, 'D': 0.12}}
TOL['uc'] = TOL['fig'] = TOL['lc']
TOL['small'] = TOL['other'] = TOL['mark'] = {'V': 0.12, 'H': 0.15, 'D': 0.15}


def anchors(stats, groups, stat_glyphs):
    """Per (group, kind, orient, master): ('anchor', ratio, tol) or ('band', lo, hi).
    V rounds follow the group's straight stems (Regular keeps them proportional); lc / small
    horizontal curves follow horizontal bars; uc curved H/D in Bold is a designed bimodal family
    (O/U/Q/S vs B/D/P), so only a P10-P90 band is enforced there; figures use their own stems for
    V and the O reference for curved H; 'other' uses lc anchors with a wide tolerance."""
    raw = defaultdict(list)
    for g in stat_glyphs:
        for (grp, kind, o), mm in stats.get(g, {}).items():
            for m, (r, n) in mm.items():
                if n >= PARAMS['min_samples']:
                    raw[(grp, kind, o, m)].append(r)
    med = lambda k: float(np.median(raw[k])) if len(raw[k]) >= (2 if k[0] == 'fig' else 3) else None
    A = {}
    for gr in ['lc', 'uc', 'fig', 'small']:
        for m in EDITABLE:
            fb = 'uc' if gr == 'fig' else 'lc'
            LV = med((gr, 'L', 'V', m)) or med((fb, 'L', 'V', m))
            LH = med((gr, 'L', 'H', m)) or med((fb, 'L', 'H', m))
            LD = med((gr, 'L', 'D', m)) if len(raw[(gr, 'L', 'D', m)]) >= 5 else (LV + LH) / 2
            QV = LV
            if gr in ('uc', 'fig'):
                QH = stats['O'][('uc', 'Q', 'H')][m][0]
            else:
                QH = LH
            QD = (QH + QV) / 2
            for kind, o, a in [('L', 'V', LV), ('L', 'H', LH), ('L', 'D', LD), ('Q', 'V', QV), ('Q', 'H', QH), ('Q', 'D', QD)]:
                A[(gr, kind, o, m)] = ('anchor', a, TOL[gr][o])
            if gr == 'uc':
                for o in ('H', 'D'):
                    v = raw[(gr, 'Q', o, m)]
                    A[(gr, 'Q', o, m)] = ('band', float(np.percentile(v, 10)), float(np.percentile(v, 90)))
    for k in list(A):
        if k[0] == 'lc':
            A[('other',) + k[1:]] = ('anchor', A[k][1], TOL['other'][k[2]])
    for kind in 'LQ':
        for o in 'HVD':
            for m in EDITABLE:
                a = med(('mark', kind, o, m))
                if a:
                    A[('mark', kind, o, m)] = ('anchor', a, TOL['mark'][o])
    return A


def class_factors(gstats, gr, A):
    """{(grp, kind, o, m): (c, ratio, target)} scale factors for outlying classes of this glyph."""
    out = {}
    for (gr, kind, o), mm in gstats.items():
        for m, (r, n) in mm.items():
            if n < PARAMS['min_samples']:
                continue
            spec = A.get((gr, kind, o, m))
            if spec is None:
                continue
            if spec[0] == 'anchor':
                a, tol = spec[1], spec[2]
                dev = r / a - 1
                if abs(dev) <= tol:
                    continue
                target = a * (1 + np.sign(dev) * tol / 2)
            else:
                lo, hi = spec[1], spec[2]
                if lo <= r <= hi:
                    continue
                target = lo if r < lo else hi
            out[(gr, kind, o, m)] = (target / r, r, target)
    return out


def c_of(cf, grp, kind, phi, m):
    def get(o):
        v = cf.get((grp, kind, o, m))
        return v[0] if v else 1.0
    if phi <= 45:
        w = phi / 45.0
        return (1 - w) * get('H') + w * get('D')
    w = (phi - 45) / 45.0
    return (1 - w) * get('D') + w * get('V')


def arc_lengths(segs):
    L = []
    for s in segs:
        p, _ = seg_eval(s, np.linspace(0, 1, 17))
        L.append(float(np.sum(np.hypot(*np.diff(p, axis=0).T))))
    return np.array(L), np.concatenate([[0], np.cumsum(L)])


def offset_contour(pts, on, segs_reg, reqs, smooth_nodes, ink_sign):
    """Tiller-Hanson control-polygon offset; reqs = [(seg_k, t, request)] on this contour."""
    n = len(pts)
    L, cum = arc_lengths(segs_reg)
    total = cum[-1]
    upt = np.full(n, np.nan)
    for k, s in enumerate(segs_reg):
        meta = s[-1]
        if meta['p0'][0] == 'on':
            upt[meta['p0'][1]] = k
        if s[0] == 'Q':
            upt[meta['c']] = k + 0.5
    if np.isnan(upt).any() or not reqs:
        return pts
    s_of = lambda u: cum[int(np.floor(u)) % len(L)] + (u - np.floor(u)) * L[int(np.floor(u)) % len(L)]
    S = np.array([s_of(k + t) for k, t, r in reqs]); R = np.array([r for k, t, r in reqs])
    Kseg = np.array([k for k, t, r in reqs])
    e = np.roll(pts, -1, 0) - pts
    Le = np.hypot(e[:, 0], e[:, 1]); ok = Le > 1e-6
    nrm = np.zeros_like(e)
    nrm[ok] = ink_sign * np.stack([e[ok, 1], -e[ok, 0]], 1) / Le[ok, None]
    dE = np.zeros(n)
    for i in range(n):
        j = (i + 1) % n
        if on[i] and on[j]:                       # straight segment: only its own samples
            k = int(upt[i]) % len(L)
            own = R[Kseg == k]
            dE[i] = float(np.mean(own)) if len(own) else 0.0
        else:
            ui, uj = upt[i], upt[j]
            if uj < ui:
                uj += len(L)
            sm = s_of((ui + uj) / 2 % len(L))
            dist = np.abs(S - sm); dist = np.minimum(dist, total - dist)
            w = np.exp(-0.5 * (dist / PARAMS['sigma']) ** 2)
            dE[i] = float(np.sum(w * R) / (np.sum(w) + PARAMS['kappa']))
    for j in smooth_nodes:
        a = (j - 1) % n
        mval = 0.5 * (dE[a] + dE[j]); dE[a] = dE[j] = mval
    new = pts.copy()
    for i in range(n):
        a = (i - 1) % n
        if abs(dE[a]) < 1e-9 and abs(dE[i]) < 1e-9:
            continue
        if not ok[a] or not ok[i]:
            new[i] = pts[i] + (dE[i] * nrm[i] if ok[i] else dE[a] * nrm[a]); continue
        corner = on[i] and angle_between(e[a], e[i]) > 25
        if not corner:
            # point inside a curve: miter-bisector displacement with the mean offset keeps
            # handle lengths/directions (no sliding along control edges when offsets vary)
            bis = nrm[a] + nrm[i]
            nb = np.hypot(*bis)
            if nb > 1e-6:
                bis = bis / nb
                cosh = max(float(np.dot(bis, nrm[a])), 0.5)
                new[i] = pts[i] + bis * (0.5 * (dE[a] + dE[i])) / cosh
                continue
        p1 = pts[a] + dE[a] * nrm[a]; v1 = e[a]
        p2 = pts[i] + dE[i] * nrm[i]; v2 = e[i]
        cr = v1[0] * v2[1] - v1[1] * v2[0]
        if abs(cr) / (Le[a] * Le[i]) < np.sin(np.radians(8)):
            new[i] = pts[i] + 0.5 * (dE[a] * nrm[a] + dE[i] * nrm[i])
        else:
            w = p2 - p1
            t = (w[0] * v2[1] - w[1] * v2[0]) / cr
            new[i] = p1 + t * v1
            if np.hypot(*(new[i] - pts[i])) > 3 * max(abs(dE[a]), abs(dE[i])) + 1:
                new[i] = pts[i] + 0.5 * (dE[a] * nrm[a] + dE[i] * nrm[i])
    return new


def smooth_nodes_of(pr, on):
    n = len(pr); out = []
    for i in range(n):
        if on[i] and (not on[(i - 1) % n] or not on[(i + 1) % n]):
            a = angle_between(pr[i] - pr[(i - 1) % n], pr[(i + 1) % n] - pr[i])
            ml = min(np.hypot(*(pr[i] - pr[(i - 1) % n])), np.hypot(*(pr[i] - pr[(i + 1) % n])))
            if a <= max(1.0, np.degrees(np.arctan2(0.75, max(ml, 1e-6)))) + 0.5:
                out.append(i)
    return out


def apply_weight(args):
    gn, d, samples, cf = args
    if not cf:
        return gn, None, []
    C, segs, depth, sgn, _ = contour_meta(d)
    out = {}; log = []
    for m in EDITABLE:
        if not any(k[3] == m for k in cf):
            continue
        req = defaultdict(list)
        for s, o, phi, grp in samples:
            c = c_of(cf, grp, s['kind'], phi, m)
            Tm = s['T'][m]
            r = Tm * (1 - c)                       # >0: too thick -> move into the ink
            P = s['P']; Pm = s['Pm'][m]
            mv = float(np.dot(Pm - P, s['Nm']['reg']))
            dT = Tm - s['T']['reg']
            if s.get('hit_synced'):
                alpha = 1.0
            elif abs(dT) > 3:
                alpha = float(np.clip(-mv / dT, 0, 1))
            else:
                da, db = depth[s['c']], depth[s['hit'][0]]
                alpha = 0.5 if da == db else (1.0 if da > db else 0.0)
            req[s['c']].append((s['k'], s['t'], alpha * r))
        newm = d[m].copy()
        for ci, (pr, on, gidx) in enumerate(C):
            rr = req.get(ci, [])
            if not rr or max(abs(x[2]) for x in rr) < 0.5:
                continue
            pm = d[m][gidx]
            newp = offset_contour(pm, on, segs[ci], rr, smooth_nodes_of(pr, on), sgn[ci])
            newm[gidx] = newp
            log.append(dict(stage='weight', glyph=gn, master=m, contour=ci,
                            max_req=round(max(abs(x[2]) for x in rr), 1), max_move=round(float(np.abs(newp - pm).max()), 1)))
        out[m] = newm
    return gn, out, log


# ---------------------------------------------------------------- stage 3: G1 + handle ratio
def harmonise(d, log, gn):
    for m in EDITABLE:
        P = d[m]
        for (pr, on, gidx) in split_contours(d, 'reg'):
            n = len(pr)
            for i in smooth_nodes_of(pr, on):
                a, b = (i - 1) % n, (i + 1) % n
                ia, ii, ib = gidx[a], gidx[i], gidx[b]
                ra, rn, rb = pr[a], pr[i], pr[b]
                before = angle_between(P[ii] - P[ia], P[ib] - P[ii])
                if before < 0.05:
                    continue
                if (ra[1] == rn[1] == rb[1]) or (on[a] and ra[1] == rn[1]) or (on[b] and rb[1] == rn[1]):
                    if not on[a]: P[ia, 1] = P[ii, 1]
                    if not on[b]: P[ib, 1] = P[ii, 1]
                elif (ra[0] == rn[0] == rb[0]) or (on[a] and ra[0] == rn[0]) or (on[b] and rb[0] == rn[0]):
                    if not on[a]: P[ia, 0] = P[ii, 0]
                    if not on[b]: P[ib, 0] = P[ii, 0]
                elif not on[a] and not on[b]:
                    r = np.hypot(*(rn - ra)) / (np.hypot(*(rn - ra)) + np.hypot(*(rb - rn)))
                    newN = P[ia] + (P[ib] - P[ia]) * r
                    if np.hypot(*(newN - P[ii])) > 0.6:
                        P[ii] = newN
                else:
                    if on[a]:
                        dirv = P[ii] - P[ia]; h = ib
                    else:
                        dirv = P[ib] - P[ii]; h = ia
                    Ld = np.hypot(*dirv)
                    if Ld > 1e-6:
                        dirv = dirv / Ld
                        hl = np.hypot(*(P[h] - P[ii]))
                        P[h] = P[ii] + dirv * hl if h == ib else P[ii] - dirv * hl
                after = angle_between(P[ii] - P[ia], P[ib] - P[ii])
                if before - after > 0.5:
                    log.append(dict(stage='g1', glyph=gn, master=m, pt=int(ii), before=round(before, 2), after=round(after, 2)))


# ---------------------------------------------------------------- stage 4: zones
def snap_zones(d, zones, log, gn, rng=6):
    for m in EDITABLE:
        P = d[m]
        for (pr, on, gidx) in split_contours(d, 'reg'):
            n = len(pr)
            for i in range(n):
                if not on[i] or pr[i, 1] not in zones:
                    continue
                gi = gidx[i]; y = pr[i, 1]
                dy = y - P[gi, 1]
                if 0 < abs(dy) <= rng:
                    P[gi, 1] = y
                    for j in ((i - 1) % n, (i + 1) % n):
                        if pr[j, 1] == y and not on[j]:
                            P[gidx[j], 1] = y
                    log.append(dict(stage='zone', glyph=gn, master=m, pt=int(gi), dy=float(dy)))


def round_masters(M):
    for d in M.values():
        if d is not None:
            for m in EDITABLE:
                d[m] = np.round(d[m])


def mark_contours(d, u):
    if u is None:
        return set()
    if unicodedata.category(chr(u)) in ('Sk', 'Lm') and u not in (0x5E, 0x60):
        return set(range(len(d['ends'])))
    if len(unicodedata.normalize('NFD', chr(u))) < 2:
        return set()
    out = set()
    for ci, (p, o, gi) in enumerate(split_contours(d, 'reg')):
        if p[:, 1].min() >= 1100 or p[:, 1].max() <= 30:
            out.add(ci)
    return out


def measure(M, groups, clones, stem_by_group, rev=None):
    tmp = tempfile.mktemp(suffix='.pkl', dir=os.environ.get('SCRATCH', '/tmp'))
    pickle.dump(M, open(tmp, 'wb'))
    W = weightmap.build(tmp, tmp + '.w')
    os.remove(tmp); os.remove(tmp + '.w')
    samples, stats = {}, {}
    for g, rows in W.items():
        if M[g] is None:
            continue
        sv = valid_samples(M[g], rows, stem_by_group[groups[g]], clones.targets.get(g, set()),
                           mark_contours(M[g], (rev or {}).get(g)), groups[g])
        samples[g] = sv
        stats[g] = glyph_ratios(sv)
    return samples, stats


def run(in_pkl, out_pkl, vf_path, zones, log_json, passes=2):
    from fontTools.ttLib import TTFont
    M = pickle.load(open(in_pkl, 'rb'))
    reg0 = {g: (None if d is None else d['reg'].copy()) for g, d in M.items()}
    f = TTFont(vf_path); cmap = f.getBestCmap()
    rev = {}
    for u, g in cmap.items():
        rev.setdefault(g, u)
    groups = {g: glyph_group(rev.get(g)) for g in M}
    stem_by_group = defaultdict(lambda: 180.0, {'lc': 180.0, 'uc': 188.0, 'fig': 188.0, 'small': 143.0, 'other': 180.0})
    log = []
    clones = Clones(M, cmap)
    clones.sync(log, 'pre')
    homo_dst = {g for _, g in clones.homo}
    stat_glyphs = [g for g in M if M[g] is not None and g not in homo_dst and
                   (rev.get(g) is None or len(unicodedata.normalize('NFD', chr(rev[g]))) == 1)]
    report = {}
    for p in range(passes):
        samples, stats = measure(M, groups, clones, stem_by_group, rev)
        A = anchors(stats, groups, stat_glyphs)
        if p == 0:
            log.append(dict(stage='anchors', A={'/'.join(k): v for k, v in A.items()}))
        cfs = {g: class_factors(stats.get(g, {}), groups[g], A) for g in M if M[g] is not None}
        for g, b in clones.base.items():
            if b not in stats or g not in stats:
                continue
            for key, mm in stats[g].items():
                if key[0] != groups[g] or key not in stats[b]:
                    continue
                for m, (r, n) in mm.items():
                    rb, nb = stats[b][key][m]
                    if n < PARAMS['min_samples'] or nb < PARAMS['min_samples']:
                        continue
                    if key + (m,) in cfs[b]:
                        rb = cfs[b][key + (m,)][2]
                    k = key + (m,)
                    if abs(r / rb - 1) > 0.02:
                        cfs[g][k] = (rb / r, r, rb)
                    else:
                        cfs[g].pop(k, None)
        jobs = []
        for g, d in M.items():
            if d is None or g in homo_dst or g == '.notdef':
                continue
            cf = cfs.get(g)
            if cf:
                jobs.append((g, d, samples[g], cf))
                for (grp, kind, o, m), (c, r, tgt) in cf.items():
                    report.setdefault(g, []).append(dict(pass_=p, cls=f'{grp}:{kind}{o}', master=m, ratio=round(r, 3),
                                                         target=round(tgt, 3), scale=round(c, 3)))
        with Pool() as pool:
            res = pool.map(apply_weight, jobs, chunksize=2)
        for g, out, lg in res:
            if out:
                for m, arr in out.items():
                    M[g][m] = arr
            for x in lg:
                x['pass'] = p
            log += lg
        round_masters(M)
        clones.sync(log, f'pass{p}')
    for g, d in M.items():
        if d is not None:
            harmonise(d, log, g)
            snap_zones(d, set(zones), log, g)
    round_masters(M)
    clones.sync(log, 'final')
    for g, d in M.items():
        if d is not None:
            assert np.array_equal(d['reg'], reg0[g]), g
    pickle.dump(M, open(out_pkl, 'wb'))
    json.dump(dict(log=log, classes=report), open(log_json, 'w'), indent=0, default=float)
    return M, log, report


if __name__ == '__main__':
    zones = [float(z) for z in sys.argv[4].split(',')]
    M, log, report = run(sys.argv[1], sys.argv[2], sys.argv[3], zones, sys.argv[5])
    print(Counter(x['stage'] for x in log))
    print('glyphs with weight-class corrections:', len(report))
