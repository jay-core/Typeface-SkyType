SkyType — quality pass (Regular master untouched; verified point-for-point)

static/    7 hinted TTFs: Thin, ExtraLight, Light, Regular, Medium, SemiBold, Bold
variable/  SkyType[wght].ttf (ttfautohint)  +  SkyType[wght].otf (CFF2, PostScript-hinted)
qa/        before/after renders, stroke-ratio chart, contour reports (JSON)
source/    build.sh rebuilds everything from the original VF in one command

Fixes in Thin/Bold masters
- Stroke weight normalised to Regular's proportions x each master's own stem ratio
  (p q þ o d s u in Thin; all round digits Thin+Bold; Bold 0 had no weight change at all;
   Bold O Q S vs C G B P R; % $ ( ) ! " in Thin; asterisk & $ in Bold; ®©℗™ rings in Thin).
  Designed variation within ±4.5% (vertical) / ±10% (horizontal) / ±12% (diagonal) left alone.
- Accented letters/homoglyphs synced to their base (é-family bars in Bold, Greek ο / Cyrillic е,
  Cyrillic Ќ Ѓ ѓ acutes now match Latin).
- Tangent kinks 46 -> 4, zone drift 26 -> 0, missing extremes 12 -> 3, handle flips 5 -> 1,
  contour crossings 21 -> 11 (remaining are original overlaps in ® œ Θ ‰ etc.).
Hinting: ttfautohint with Regular as reference for all weights (identical zone rounding),
natural (gray) / strong (GDI) / quantized (DirectWrite) stems, Windows-compat zones,
manual control hints (source/controls): Thin K @13ppem lifted to the cap line; Regular % ring
counters opened @13-16ppem (also applied to the variable TTF, whose default is Regular).
Every weight incl. Regular checked pixel-by-pixel hinted vs unhinted. QA: FreeType v35 + v40, 9-48 ppem: x-height, cap,
figure and baseline alignment consistent across all weights.
