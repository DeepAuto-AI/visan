"""The style of the paper's figures.

One sans typeface (Nimbus Sans, the URW Helvetica clone) for every label, Noto Sans Mono for
prompt text, STIX sans for mathematics, and an ink-and-gray palette. Fonts are embedded as
TrueType outlines, never as Type 3. The installed Nimbus Sans has CFF outlines, which matplotlib
would write into the TrueType slot of the PDF, an invalid font program, so apply() registers a
TrueType conversion with the same glyphs, advances, and character map. Without the URW fonts
(fonts-urw-base35 on Debian and Ubuntu), the figures fall back to DejaVu Sans.
"""
from __future__ import annotations

from pathlib import Path

import matplotlib
from matplotlib import font_manager

INK, INK2, GRAY, GRAY_LIGHT = "#0b0b0b", "#52514e", "#8a8984", "#d9d8d3"
MONO = "Noto Sans Mono"
SANS = "Nimbus Sans TT"  # family name of the TrueType conversion
NIMBUS = Path("/usr/share/fonts/opentype/urw-base35")


def _truetype(src: Path, dst: Path) -> None:
    """The otf2ttf recipe of fontTools: cubic CFF outlines become quadratic TrueType outlines
    within one font unit, every other table is kept, and the family is renamed to SANS."""
    from fontTools.pens.cu2quPen import Cu2QuPen
    from fontTools.pens.ttGlyphPen import TTGlyphPen
    from fontTools.ttLib import TTFont, newTable

    font = TTFont(src)
    order, cff = font.getGlyphOrder(), font.getGlyphSet()
    quad = {}
    for name in order:
        pen = TTGlyphPen(cff)
        cff[name].draw(Cu2QuPen(pen, 1.0, reverse_direction=True))
        quad[name] = pen.glyph()
    font["loca"] = newTable("loca")
    font["glyf"] = glyf = newTable("glyf")
    glyf.glyphOrder, glyf.glyphs = order, quad
    del font["CFF "]
    glyf.compile(font)
    for name, glyph in quad.items():
        if hasattr(glyph, "xMin"):
            font["hmtx"][name] = (font["hmtx"][name][0], glyph.xMin)
    font["maxp"] = maxp = newTable("maxp")
    maxp.tableVersion, maxp.maxZones = 0x00010000, 1
    maxp.maxTwilightPoints = maxp.maxStorage = maxp.maxFunctionDefs = 0
    maxp.maxInstructionDefs = maxp.maxStackElements = maxp.maxSizeOfInstructions = 0
    maxp.maxComponentElements = max(len(getattr(g, "components", [])) for g in quad.values())
    maxp.compile(font)
    post = font["post"]
    post.formatType, post.extraNames, post.mapping, post.glyphOrder = 2.0, [], {}, order
    for rec in font["name"].names:
        if rec.nameID in (1, 4, 16):
            rec.string = rec.toUnicode().replace("Nimbus Sans", SANS)
    font.sfntVersion = "\0\1\0\0"
    font.save(dst)


def apply(size: float = 7.0, **overrides) -> None:
    """Set the shared rcParams with base font size `size` (points), then any overrides."""
    cache = Path(matplotlib.get_cachedir()) / "visan_style"
    cache.mkdir(exist_ok=True)
    for style in ("Regular", "Bold", "Italic", "BoldItalic"):
        otf, ttf = NIMBUS / f"NimbusSans-{style}.otf", cache / f"NimbusSansTT-{style}.ttf"
        if otf.exists():  # without the URW fonts, the figures fall back to DejaVu Sans
            _truetype(otf, ttf)
            font_manager.fontManager.addfont(ttf)
    matplotlib.rcParams.update({
        "font.family": "sans-serif", "font.sans-serif": [SANS, "DejaVu Sans"],
        "mathtext.fontset": "stixsans", "pdf.fonttype": 42, "ps.fonttype": 42,
        "font.size": size, "axes.labelsize": size, "axes.titlesize": size + 0.5,
        "xtick.labelsize": size - 0.5, "ytick.labelsize": size - 0.5, "legend.fontsize": size - 0.5,
        "text.color": INK, "axes.labelcolor": INK, "axes.edgecolor": INK2, "axes.linewidth": 0.6,
        "xtick.color": INK2, "ytick.color": INK2, "xtick.labelcolor": INK, "ytick.labelcolor": INK,
        "xtick.major.width": 0.6, "ytick.major.width": 0.6, "xtick.major.size": 2.5,
        "ytick.major.size": 2.5,
    })
    matplotlib.rcParams.update(overrides)
