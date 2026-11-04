from pathlib import Path

from docx import Document
from docx.enum.style import WD_STYLE_TYPE
from docx.shared import Pt, RGBColor, Cm
from docx.oxml import OxmlElement
from docx.oxml.ns import qn


# macOS's installed Songti SC is the Songti (宋体) family and renders in
# LibreOffice; the uninstalled Windows name "宋体" produces blank glyphs here.
FONT = "Songti SC"


def set_rfonts(rpr, name=FONT):
    if rpr is None:
        return
    rfonts = rpr.find(qn("w:rFonts"))
    if rfonts is None:
        rfonts = OxmlElement("w:rFonts")
        rpr.insert(0, rfonts)
    for key in ("ascii", "hAnsi", "eastAsia", "cs"):
        rfonts.set(qn(f"w:{key}"), name)
    for key in ("asciiTheme", "hAnsiTheme", "eastAsiaTheme", "cstheme"):
        rfonts.attrib.pop(qn(f"w:{key}"), None)


def set_style_font(style, size=None, bold=None):
    style.font.name = FONT
    if size is not None:
        style.font.size = Pt(size)
    if bold is not None:
        style.font.bold = bold
    set_rfonts(style._element.get_or_add_rPr())


def main(src: str, dst: str):
    doc = Document(src)

    # A4 geometry suitable for a Chinese academic manuscript.
    for section in doc.sections:
        section.page_width = Cm(21.0)
        section.page_height = Cm(29.7)
        section.top_margin = Cm(2.54)
        section.bottom_margin = Cm(2.54)
        section.left_margin = Cm(2.54)
        section.right_margin = Cm(2.54)

    for style in doc.styles:
        if style.type in (WD_STYLE_TYPE.PARAGRAPH, WD_STYLE_TYPE.CHARACTER):
            set_style_font(style)

    normal = doc.styles["Normal"]
    set_style_font(normal, size=10.5, bold=False)
    normal.paragraph_format.space_before = Pt(0)
    normal.paragraph_format.space_after = Pt(6)
    normal.paragraph_format.line_spacing = 1.5

    for name in ("Body Text", "First Paragraph", "Compact", "Block Text", "Abstract"):
        try:
            style = doc.styles[name]
        except KeyError:
            continue
        set_style_font(style, size=10.5, bold=False)
        style.paragraph_format.space_before = Pt(0)
        style.paragraph_format.space_after = Pt(6)
        style.paragraph_format.line_spacing = 1.5

    for name, size in (("Title", 20), ("Subtitle", 14), ("Heading 1", 16),
                       ("Heading 2", 14), ("Heading 3", 12)):
        try:
            style = doc.styles[name]
        except KeyError:
            continue
        set_style_font(style, size=size, bold=True)
        style.font.color.rgb = RGBColor(0, 0, 0)
        style.paragraph_format.line_spacing = 1.15

    # Ensure the document defaults also carry the Chinese font.
    defaults = doc.styles.element.find(qn("w:docDefaults"))
    if defaults is not None:
        rpr_default = defaults.find(qn("w:rPrDefault"))
        if rpr_default is None:
            rpr_default = OxmlElement("w:rPrDefault")
            defaults.append(rpr_default)
        rpr = rpr_default.find(qn("w:rPr"))
        if rpr is None:
            rpr = OxmlElement("w:rPr")
            rpr_default.append(rpr)
        set_rfonts(rpr)

    doc.save(dst)


if __name__ == "__main__":
    import sys
    main(sys.argv[1], sys.argv[2])
