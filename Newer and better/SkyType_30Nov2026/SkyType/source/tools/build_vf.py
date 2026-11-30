"""Write corrected Thin/Bold masters back into the variable TTF as gvar deltas.
Regular (default glyf outlines), metrics, HVAR and all other tables are kept as they are."""
import sys, pickle, numpy as np
from fontTools.ttLib import TTFont
from fontTools.ttLib.tables.TupleVariation import TupleVariation


def build(vf_in, masters_pkl, vf_out):
    f = TTFont(vf_in)
    M = pickle.load(open(masters_pkl, 'rb'))
    glyf, gvar = f['glyf'], f['gvar']
    for gn, d in M.items():
        if d is None:
            continue
        g = glyf[gn]
        orig = np.array(g.coordinates, float)
        assert np.array_equal(orig, d['reg']), gn          # Regular is read-only
        ends = list(g.endPtsOfContours)
        coords4 = [tuple(c) for c in orig] + [(0, 0)] * 4
        old = {tv.axes['wght'][1]: tv for tv in gvar.variations.get(gn, [])}
        new = []
        for peak, key in ((-1.0, 'thin'), (1.0, 'bold')):
            delta = np.round(d[key] - d['reg']).astype(int)
            phantom = [(0, 0)] * 4
            if peak in old:
                oc = old[peak].coordinates
                phantom = [tuple(int(round(v)) for v in (oc[i] or (0, 0))) for i in range(len(orig), len(orig) + 4)]
            deltas = [tuple(map(int, x)) for x in delta] + phantom
            axes = {'wght': (-1.0, -1.0, 0.0)} if peak < 0 else {'wght': (0.0, 1.0, 1.0)}
            tv = TupleVariation(axes, deltas)
            tv.optimize(coords4, ends, tolerance=0)
            new.append(tv)
        gvar.variations[gn] = new
    f.save(vf_out)


if __name__ == '__main__':
    build(*sys.argv[1:4])
