"""Variable CFF2 OTF from the corrected masters (quadratic -> exact cubic), PS-hinted with blue zones.
Naming, vertical metrics, STAT and fvar instances are copied from the variable TTF."""
import sys, os, pickle, numpy as np, ufoLib2
from fontTools.ttLib import TTFont
from fontTools.designspaceLib import DesignSpaceDocument
from fontTools.pens.pointPen import SegmentToPointPen
import ufo2ft
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from geom import split_contours

BLUES = [-25, 0, 1051, 1075, 1483, 1508, 1553, 1581]
OTHER = [-467, -467]


def make_ufo(vf, M, key, style):
    ttf = TTFont(vf)
    u = ufoLib2.Font()
    u.info.familyName = 'SkyType'; u.info.styleName = style
    u.info.unitsPerEm = ttf['head'].unitsPerEm
    u.info.ascender = ttf['hhea'].ascent; u.info.descender = ttf['hhea'].descent
    u.info.xHeight = 1051; u.info.capHeight = 1483
    u.info.postscriptBlueValues = BLUES; u.info.postscriptOtherBlues = OTHER
    u.info.openTypeOS2WeightClass = {'thin': 100, 'reg': 400, 'bold': 700}[key]
    cmap = {}
    for uni, g in ttf.getBestCmap().items():
        cmap.setdefault(g, []).append(uni)
    hmtx = ttf['hmtx']
    for gn in ttf.getGlyphOrder():
        g = u.newGlyph(gn)
        g.width = hmtx[gn][0]
        g.unicodes = cmap.get(gn, [])
        d = M.get(gn)
        if d is None:
            continue
        pen = g.getPointPen()
        for (p, on, _) in split_contours(d, key):
            pen.beginPath()
            n = len(p)
            start = int(np.argmax(on)) if on.any() else 0
            for k in range(n):
                i = (start + k) % n
                pen.addPoint((int(round(p[i, 0])), int(round(p[i, 1]))), 'qcurve' if on[i] and not on[(i - 1) % n] else ('line' if on[i] else None))
            pen.endPath()
    u.lib['public.glyphOrder'] = ttf.getGlyphOrder()
    return u


def build(vf, masters_pkl, out):
    M = pickle.load(open(masters_pkl, 'rb'))
    ds = DesignSpaceDocument()
    ds.addAxisDescriptor(name='Weight', tag='wght', minimum=100, default=400, maximum=700)
    for key, style, w in (('thin', 'Thin', 100), ('reg', 'Regular', 400), ('bold', 'Bold', 700)):
        ds.addSourceDescriptor(font=make_ufo(vf, M, key, style), location={'Weight': w}, styleName=style, familyName='SkyType')
    otf = ufo2ft.compileVariableCFF2(ds, optimizeCFF=0)
    src = TTFont(vf)
    for t in ('name', 'STAT', 'fvar', 'OS/2', 'hhea', 'GDEF'):
        if t in src:
            otf[t] = src[t]
    otf['head'].macStyle = src['head'].macStyle
    otf.save(out)


if __name__ == '__main__':
    build(*sys.argv[1:4])
