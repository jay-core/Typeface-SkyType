"""Extract exact master point arrays (Thin, Regular, Bold) from the VF via gvar+IUP."""
import numpy as np, pickle, sys
from fontTools.ttLib import TTFont
from fontTools.varLib.iup import iup_delta
def extract(path):
    f=TTFont(path)
    glyf=f['glyf']; gv=f['gvar'].variations
    out={}
    for gn in f.getGlyphOrder():
        g=glyf[gn]
        if g.numberOfContours<=0:
            out[gn]=None; continue
        coords=np.array(g.coordinates,dtype=float)
        ends=list(g.endPtsOfContours); flags=[fl&1 for fl in g.flags]
        m={'reg':coords.copy(),'thin':coords.copy(),'bold':coords.copy()}
        for tv in gv.get(gn,[]):
            peak=tv.axes['wght'][1]
            d=list(tv.coordinates)
            n=len(coords)
            if any(x is None for x in d):
                full=[tuple(c) for c in coords]+[(0,0)]*4
                d=iup_delta(d, full, list(ends))
            d=np.array(d[:n],dtype=float)
            m['thin' if peak<0 else 'bold']+=d
        out[gn]=dict(ends=ends,flags=flags,**m)
    return out
if __name__=='__main__':
    pickle.dump(extract(sys.argv[1]),open(sys.argv[2],'wb'))
