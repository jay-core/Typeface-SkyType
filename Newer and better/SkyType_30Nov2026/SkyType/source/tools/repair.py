"""Guarantee the corrections introduce no handle flips or contour crossings.
1) a flipped / collapsed off-curve handle is rebuilt along its Regular direction;
2) if crossings remain, the correction of that glyph/master is scaled back (binary search)
   to the largest fraction that is crossing-free."""
import sys, os, pickle, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from geom import split_contours, segments, flatten
from fix import harmonise

EDIT = ['thin', 'bold']


def crossings(d, key):
    C = split_contours(d, key)
    segs = [segments(p, o) for (p, o, _) in C]
    polys, _ = flatten(segs, 10)
    E = [np.hstack([p, np.roll(p, -1, 0)]) for p in polys]
    cnt = 0
    for a in range(len(E)):
        for b in range(a, len(E)):
            A, B = E[a], E[b]
            p, r = A[:, None, :2], A[:, None, 2:] - A[:, None, :2]
            q, s = B[None, :, :2], B[None, :, 2:] - B[None, :, :2]
            rxs = r[..., 0] * s[..., 1] - r[..., 1] * s[..., 0]
            qp = q - p
            with np.errstate(divide='ignore', invalid='ignore'):
                t = (qp[..., 0] * s[..., 1] - qp[..., 1] * s[..., 0]) / rxs
                u = (qp[..., 0] * r[..., 1] - qp[..., 1] * r[..., 0]) / rxs
            hit = (np.abs(rxs) > 1e-9) & (t > 1e-6) & (t < 1 - 1e-6) & (u > 1e-6) & (u < 1 - 1e-6)
            if a == b:
                n = len(A); ii, jj = np.nonzero(hit)
                cnt += int(np.sum((np.abs(ii - jj) > 1) & (np.abs(ii - jj) < n - 1)))
            else:
                cnt += int(hit.sum())
    return cnt


def flips(d, key):
    out = []
    for (pr, on, gi) in split_contours(d, 'reg'):
        pm = d[key][gi]; n = len(pr)
        for i in range(n):
            j = (i + 1) % n
            vr, vm = pr[j] - pr[i], pm[j] - pm[i]
            lr = np.hypot(*vr)
            if lr > 4 and (on[i] != on[j] or (not on[i] and not on[j])):
                if np.dot(vr, vm) <= 0.15 * lr * lr * 0 + 0 or np.hypot(*vm) < 0.15 * lr:
                    out.append((gi, i, j, on))
    return out


def fix_flips(d, key):
    changed = False
    for (pr, on, gi) in split_contours(d, 'reg'):
        pm = d[key][gi]; n = len(pr)
        for i in range(n):
            j = (i + 1) % n
            vr = pr[j] - pr[i]; lr = np.hypot(*vr)
            vm = pm[j] - pm[i]
            if lr <= 4 or on[i] == on[j]:
                continue
            if np.dot(vr, vm) > 0 and np.hypot(*vm) >= 0.15 * lr:
                continue
            anchor, off = (i, j) if on[i] else (j, i)
            k = (off + (1 if off == j else -1)) % n          # point beyond the off-curve
            sr = np.hypot(*(pr[k] - pr[anchor])); sm = np.hypot(*(pm[k] - pm[anchor]))
            scale = np.clip(sm / sr if sr > 1e-6 else 1, 0.3, 1.5)
            pm[off] = pm[anchor] + (pr[off] - pr[anchor]) * scale
            changed = True
        d[key][gi] = pm
    return changed


def repair(orig_pkl, fixed_pkl, out_pkl):
    Mo = pickle.load(open(orig_pkl, 'rb')); Mf = pickle.load(open(fixed_pkl, 'rb'))
    report = []
    for g, d in Mf.items():
        if d is None:
            continue
        for m in EDIT:
            base_x = crossings(Mo[g], m)
            if crossings(d, m) <= base_x and not flips(d, m):
                continue
            if fix_flips(d, m):
                harmonise(d, [], g)
                d[m] = np.round(d[m])
            cx = crossings(d, m)
            if cx <= base_x and not flips(d, m):
                report.append((g, m, 'handle rebuilt', 1.0)); continue
            full = d[m].copy(); lo, hi = 0.0, 1.0
            for _ in range(8):
                mid = (lo + hi) / 2
                d[m] = np.round(Mo[g][m] + mid * (full - Mo[g][m]))
                if crossings(d, m) <= base_x and not flips(d, m):
                    lo = mid
                else:
                    hi = mid
            d[m] = np.round(Mo[g][m] + lo * (full - Mo[g][m]))
            report.append((g, m, 'scaled back', round(lo, 3)))
    pickle.dump(Mf, open(out_pkl, 'wb'))
    return report


if __name__ == '__main__':
    for r in repair(*sys.argv[1:4]):
        print(*r)
