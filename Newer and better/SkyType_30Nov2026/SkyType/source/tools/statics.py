"""Instance the corrected VF into 7 static TTFs and hint them with ttfautohint + a control file."""
import sys, os
from fontTools.ttLib import TTFont
from fontTools.varLib.instancer import instantiateVariableFont
from ttfautohint import ttfautohint

WEIGHTS = [(100, 'Thin'), (200, 'ExtraLight'), (300, 'Light'), (400, 'Regular'), (500, 'Medium'), (600, 'SemiBold'), (700, 'Bold')]
STYLE_NAME = {100: 'Thin', 200: 'Extra Light', 300: 'Light', 400: 'Regular', 500: 'Medium', 600: 'Semi Bold', 700: 'Bold'}
HINT_OPTS = dict(hinting_range_min=8, hinting_range_max=50, hinting_limit=200, increase_x_height=14,
                 gray_stem_width_mode=-1, gdi_cleartype_stem_width_mode=1,
                 dw_cleartype_stem_width_mode=0, windows_compatibility=True,
                 default_script='latn', fallback_script='none', no_info=True)


def set_names(f, w, ps_style):
    fam = 'SkyType'
    style = STYLE_NAME[w]
    name = f['name']
    rib = style in ('Regular', 'Bold')
    name.removeNames(nameID=16); name.removeNames(nameID=17); name.removeNames(nameID=25)
    for nid, val in [(1, fam if rib else f'{fam} {style}'), (2, style if rib else 'Regular'),
                     (4, f'{fam} {style}'), (6, f'{fam}-{ps_style}'),
                     (3, f'1.000;Jfal;{fam}-{ps_style}')]:
        name.setName(val, nid, 3, 1, 0x409)
        if name.getName(nid, 1, 0, 0):
            name.setName(val, nid, 1, 0, 0)
    if not rib:
        name.setName(fam, 16, 3, 1, 0x409); name.setName(style, 17, 3, 1, 0x409)
    os2 = f['OS/2']; os2.usWeightClass = w
    fs = os2.fsSelection & ~(0x01 | 0x20 | 0x40)
    mac = f['head'].macStyle & ~0x03
    if w == 700:
        fs |= 0x20; mac |= 0x01
    elif w == 400:
        fs |= 0x40
    else:
        fs |= 0x40 if not rib else 0
    os2.fsSelection = fs; f['head'].macStyle = mac


def make_statics(vf, outdir, control=None):
    os.makedirs(f'{outdir}/unhinted', exist_ok=True); os.makedirs(f'{outdir}/hinted', exist_ok=True)
    paths = []
    for w, ps in WEIGHTS:
        f = TTFont(vf)
        inst = instantiateVariableFont(f, {'wght': w}, inplace=False, updateFontNames=False)
        for t in ('STAT',):
            if t in inst:
                del inst[t]
        set_names(inst, w, ps)
        up = f'{outdir}/unhinted/SkyType-{ps}.ttf'
        inst.save(up); paths.append((w, ps, up))
    ref = [p for w, ps, p in paths if w == 400][0]
    out = []
    for w, ps, up in paths:
        hp = f'{outdir}/hinted/SkyType-{ps}.ttf'
        kw = dict(HINT_OPTS, reference_file=ref)
        ctl = f'{control}/{ps}.txt' if control else None
        if ctl and os.path.exists(ctl):
            kw['control_file'] = ctl
        ttfautohint(in_file=up, out_file=hp, **kw)
        out.append((w, ps, hp))
    return out


if __name__ == '__main__':
    for r in make_statics(sys.argv[1], sys.argv[2], sys.argv[3] if len(sys.argv) > 3 else None):
        print(*r)
