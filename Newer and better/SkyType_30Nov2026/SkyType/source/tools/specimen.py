"""Render text lines for several fonts/locations into a PNG (unhinted, AA) for visual inspection."""
import sys, freetype, numpy as np
from PIL import Image, ImageDraw
def render_line(path, text, px, wght=None, hint=False, target=None):
    face=freetype.Face(path)
    if wght is not None:
        try: face.set_var_design_coords((wght,))
        except Exception: pass
    face.set_pixel_sizes(0,px)
    flags=freetype.FT_LOAD_RENDER | (0 if hint else freetype.FT_LOAD_NO_HINTING)
    if target is not None: flags|=target
    asc=int(px*1.0); H=int(px*1.45)
    W=int(px*0.8*len(text))+20
    img=np.zeros((H,W),np.uint8); x=5
    for ch in text:
        face.load_char(ch,flags)
        g=face.glyph; b=g.bitmap
        if b.rows and b.width:
            a=np.array(b.buffer,np.uint8).reshape(b.rows,b.pitch)[:, :b.width]
            y0=asc-g.bitmap_top; x0=int(round(x))+g.bitmap_left
            ys=slice(max(0,y0),min(H,y0+b.rows)); xs=slice(max(0,x0),min(W,x0+b.width))
            sub=a[ys.start-y0:ys.stop-y0, xs.start-x0:xs.stop-x0]
            img[ys,xs]=np.maximum(img[ys,xs],sub)
        x+= (g.advance.x+32)>>6 if hint else g.advance.x/64.0
        x=int(round(x)) if hint else x
    return img[:, :int(x)+10]
def stack(rows,pad=4):
    W=max(r.shape[1] for r in rows); H=sum(r.shape[0]+pad for r in rows)
    out=np.zeros((H,W),np.uint8); y=0
    for r in rows: out[y:y+r.shape[0],:r.shape[1]]=r; y+=r.shape[0]+pad
    return Image.fromarray(255-out)
if __name__=='__main__':
    path,out,text,px=sys.argv[1],sys.argv[2],sys.argv[3],int(sys.argv[4])
    ws=[float(w) for w in sys.argv[5].split(',')] if len(sys.argv)>5 else [None]
    stack([render_line(path,text,px,w) for w in ws]).save(out)
