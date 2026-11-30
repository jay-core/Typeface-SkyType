"""Hinting QA: hinted vs unhinted FreeType renders for every static weight and ppem.
Run once per interpreter (FREETYPE_PROPERTIES=truetype:interpreter-version=35|40).
Flags: zone misalignment (x-height / cap / figure tops, baseline), counters closed by hinting,
asymmetry of symmetric rounds, and large darkness change. Prints JSON lines."""
import sys, json, numpy as np, freetype
from scipy_free_label import count_holes

LC_TOP = list('xouvwznmrsaceg')          # x-height (flat or overshoot) group
LC_BASE = list('xouvwznmrsacebdhkl')
UC_TOP = list('HEFIKLMNTZOQCGSDBPRU')
FIG_TOP = list('0123456789')
COUNTERS = list('aebdgopqABDOPQR0689&@%')
SYM = list('oO0HIxXvVwWAMTUYn8')


def render(face, ch, px, hinted, mono=False):
    face.set_pixel_sizes(0, px)
    flags = freetype.FT_LOAD_RENDER
    if not hinted:
        flags |= freetype.FT_LOAD_NO_HINTING
    elif mono:
        flags |= freetype.FT_LOAD_TARGET_MONO
    face.load_char(ch, flags)
    g = face.glyph; b = g.bitmap
    if b.rows == 0:
        return None, 0, 0
    if mono:
        a = np.unpackbits(np.array(b.buffer, np.uint8).reshape(b.rows, b.pitch), axis=1)[:, :b.width] * 255
    else:
        a = np.array(b.buffer, np.uint8).reshape(b.rows, b.pitch)[:, :b.width]
    return a.astype(float) / 255, g.bitmap_top, g.bitmap_left


def top_row(a, top):
    rows = np.where(a.max(1) >= 0.5)[0]
    return None if not len(rows) else top - rows[0]


def bottom_row(a, top):
    rows = np.where(a.max(1) >= 0.5)[0]
    return None if not len(rows) else top - rows[-1] - 1


def run(paths, ppems, mono):
    out = []
    for path in paths:
        face = freetype.Face(path)
        import os
        if os.environ.get("WGHT"): face.set_var_design_coords((float(os.environ["WGHT"]),))
        for px in ppems:
            R = {}
            for ch in set(LC_TOP + LC_BASE + UC_TOP + FIG_TOP + COUNTERS + SYM):
                R[ch] = (render(face, ch, px, True, mono), render(face, ch, px, False))
            # alignment groups: modal top row; outliers flagged
            for grp, name, fn in ((LC_TOP, 'xheight', top_row), (UC_TOP, 'cap', top_row), (FIG_TOP, 'fig', top_row),
                                  (LC_BASE, 'baseline', bottom_row)):
                vals = {ch: fn(R[ch][0][0], R[ch][0][1]) for ch in grp if R[ch][0][0] is not None}
                ref = {ch: fn(R[ch][1][0], R[ch][1][1]) for ch in grp if R[ch][1][0] is not None}
                mode = max(set(vals.values()), key=list(vals.values()).count)
                rmode = max(set(ref.values()), key=list(ref.values()).count)
                for ch, v in vals.items():
                    # unhinted says this glyph aligns with the group but hinting put it elsewhere
                    if v != mode and ref.get(ch) == rmode:
                        out.append(dict(font=path.rsplit('/', 1)[1], px=px, kind=name, ch=ch, got=int(v), want=int(mode)))
            for ch in COUNTERS:
                (h, ht, hl), (u, ut, ul) = R[ch]
                if h is None:
                    continue
                nh, nu = count_holes(h > 0.5), count_holes(u > 0.5)
                if nh < nu:
                    out.append(dict(font=path.rsplit('/', 1)[1], px=px, kind='counter', ch=ch, got=nh, want=nu))
            for ch in SYM:
                (h, ht, hl), (u, ut, ul) = R[ch]
                if h is None or h.shape[1] < 4:
                    continue
                asym_h = np.abs(h - h[:, ::-1]).sum() / max(h.sum(), 1)
                asym_u = np.abs(u - u[:, ::-1]).sum() / max(u.sum(), 1)
                if asym_h > asym_u + 0.18:
                    out.append(dict(font=path.rsplit('/', 1)[1], px=px, kind='asym', ch=ch, got=round(asym_h, 2), want=round(asym_u, 2)))
            for ch in 'nHoO0s':
                (h, *_), (u, *_) = R[ch]
                if h is not None and u is not None:
                    r = h.sum() / max(u.sum(), 1e-6)
                    if abs(r - 1) > 0.22:
                        out.append(dict(font=path.rsplit('/', 1)[1], px=px, kind='darkness', ch=ch, got=round(r, 2), want=1.0))
    return out


if __name__ == '__main__':
    mono = sys.argv[1] == 'mono'
    paths = sys.argv[2].split(',')
    ppems = list(range(9, 37)) + [40, 44, 48]
    for r in run(paths, ppems, mono):
        print(json.dumps(r))
