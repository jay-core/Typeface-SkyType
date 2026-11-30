#!/usr/bin/env bash
# One command: ./build.sh /path/to/SkyType_final-VF-corrected.ttf   (needs: pip install fonttools ttfautohint-py freetype-py ufo2ft ufoLib2 afdko numpy)
set -euo pipefail
VF="$1"; T="$(dirname "$0")/tools"; O="${2:-out}"; mkdir -p "$O"
ZONES=-467,-25,0,1051,1075,1483,1491,1508,1553,1581
python "$T/masters.py" "$VF" "$O/masters.pkl"                                   # exact Thin/Regular/Bold masters
SCRATCH="$O" python "$T/fix.py" "$O/masters.pkl" "$O/masters_fixed.pkl" "$VF" $ZONES "$O/fixlog.json"   # weight/curvature fixes (Regular read-only)
python "$T/repair.py" "$O/masters.pkl" "$O/masters_fixed.pkl" "$O/masters_final.pkl"   # no flips / crossings
python "$T/build_vf.py" "$VF" "$O/masters_final.pkl" "$O/VF.ttf"
python "$T/statics.py" "$O/VF.ttf" "$O/static" "$(dirname "$0")/controls"          # 7 statics + ttfautohint + manual control hints
python -c "from ttfautohint import ttfautohint as t; t(in_file='$O/VF.ttf', out_file='$O/SkyType[wght].ttf', control_file='$(dirname "$0")/controls/Regular.txt', hinting_range_min=8, hinting_range_max=50, hinting_limit=200, increase_x_height=14, gray_stem_width_mode=-1, gdi_cleartype_stem_width_mode=1, dw_cleartype_stem_width_mode=0, windows_compatibility=True, default_script='latn', fallback_script='none', no_info=True)"
python "$T/build_otf.py" "$O/VF.ttf" "$O/masters_final.pkl" "$O/VF.otf"
otfautohint -x uni04AF,arrowdown "$O/VF.otf" -o "$O/SkyType[wght].otf"
