from __future__ import annotations

import re
from pathlib import Path

from docx import Document
from docx.enum.style import WD_STYLE_TYPE
from docx.enum.table import WD_CELL_VERTICAL_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Inches, Pt, RGBColor


SRC = Path("/Users/sienna/research/三项研究点_第一版稿件.md")
DST = Path("/Users/sienna/research/三项研究点_第一版稿件.docx")

BLUE = "2E74B5"
DARK_BLUE = "1F4D78"
MUTED = "666666"
EAST_ASIA_FONT = "Arial Unicode MS"
LIGHT_FILL = "F4F6F9"


def set_font(run, name="Calibri", size=11, color=None, bold=None, italic=None):
    run.font.name = name
    rpr = run._element.get_or_add_rPr()
    rfonts = rpr.rFonts
    if rfonts is None:
        rfonts = OxmlElement("w:rFonts")
        rpr.insert(0, rfonts)
    rfonts.set(qn("w:ascii"), name)
    rfonts.set(qn("w:hAnsi"), name)
    rfonts.set(qn("w:eastAsia"), EAST_ASIA_FONT)
    rfonts.set(qn("w:cs"), name)
    if size is not None:
        run.font.size = Pt(size)
    if color:
        run.font.color.rgb = RGBColor.from_string(color)
    if bold is not None:
        run.bold = bold
    if italic is not None:
        run.italic = italic


def set_cell_margins(cell, top=80, start=120, bottom=80, end=120):
    tc_pr = cell._tc.get_or_add_tcPr()
    tc_mar = tc_pr.first_child_found_in("w:tcMar")
    if tc_mar is None:
        tc_mar = OxmlElement("w:tcMar")
        tc_pr.append(tc_mar)
    for margin, value in (("top", top), ("start", start), ("bottom", bottom), ("end", end)):
        node = tc_mar.find(qn(f"w:{margin}"))
        if node is None:
            node = OxmlElement(f"w:{margin}")
            tc_mar.append(node)
        node.set(qn("w:w"), str(value))
        node.set(qn("w:type"), "dxa")


def set_cell_shading(cell, fill):
    tc_pr = cell._tc.get_or_add_tcPr()
    shd = tc_pr.find(qn("w:shd"))
    if shd is None:
        shd = OxmlElement("w:shd")
        tc_pr.append(shd)
    shd.set(qn("w:fill"), fill)


def set_table_geometry(table, widths_dxa):
    table.autofit = False
    tbl_pr = table._tbl.tblPr
    layout = tbl_pr.find(qn("w:tblLayout"))
    if layout is None:
        layout = OxmlElement("w:tblLayout")
        tbl_pr.append(layout)
    layout.set(qn("w:type"), "fixed")
    tbl_ind = tbl_pr.find(qn("w:tblInd"))
    if tbl_ind is None:
        tbl_ind = OxmlElement("w:tblInd")
        tbl_pr.append(tbl_ind)
    tbl_ind.set(qn("w:w"), "120")
    tbl_ind.set(qn("w:type"), "dxa")
    tbl_w = tbl_pr.find(qn("w:tblW"))
    if tbl_w is None:
        tbl_w = OxmlElement("w:tblW")
        tbl_pr.append(tbl_w)
    tbl_w.set(qn("w:w"), str(sum(widths_dxa)))
    tbl_w.set(qn("w:type"), "dxa")
    grid = table._tbl.tblGrid
    for child in list(grid):
        grid.remove(child)
    for width in widths_dxa:
        col = OxmlElement("w:gridCol")
        col.set(qn("w:w"), str(width))
        grid.append(col)
    for row in table.rows:
        for index, cell in enumerate(row.cells):
            width = widths_dxa[min(index, len(widths_dxa) - 1)]
            cell.width = Inches(width / 1440)
            tc_pr = cell._tc.get_or_add_tcPr()
            tc_w = tc_pr.find(qn("w:tcW"))
            if tc_w is None:
                tc_w = OxmlElement("w:tcW")
                tc_pr.append(tc_w)
            tc_w.set(qn("w:w"), str(width))
            tc_w.set(qn("w:type"), "dxa")
            cell.vertical_alignment = WD_CELL_VERTICAL_ALIGNMENT.CENTER
            set_cell_margins(cell)


def add_page_field(paragraph):
    run = paragraph.add_run("第 ")
    set_font(run, size=9, color=MUTED)
    begin = OxmlElement("w:fldChar")
    begin.set(qn("w:fldCharType"), "begin")
    instr = OxmlElement("w:instrText")
    instr.set(qn("xml:space"), "preserve")
    instr.text = " PAGE "
    separate = OxmlElement("w:fldChar")
    separate.set(qn("w:fldCharType"), "separate")
    text = OxmlElement("w:t")
    text.text = "1"
    end = OxmlElement("w:fldChar")
    end.set(qn("w:fldCharType"), "end")
    run._r.extend([begin, instr, separate, text, end])
    tail = paragraph.add_run(" 页")
    set_font(tail, size=9, color=MUTED)


def parse_inline(paragraph, text):
    token_re = re.compile(r"(\\\(.*?\\\)|\*\*.*?\*\*|[\x60].*?[\x60]|\*.*?\*)")
    pos = 0
    for match in token_re.finditer(text):
        if match.start() > pos:
            run = paragraph.add_run(text[pos:match.start()])
            set_font(run)
        token = match.group(0)
        if token.startswith(r"\(") and token.endswith(r"\)"):
            run = paragraph.add_run(token)
            set_font(run, name="Cambria Math", size=10.5, italic=True)
        elif token.startswith("**") and token.endswith("**"):
            run = paragraph.add_run(token[2:-2])
            set_font(run, bold=True)
        elif token.startswith(chr(96)) and token.endswith(chr(96)):
            run = paragraph.add_run(token[1:-1])
            set_font(run, name="Consolas", size=10)
        else:
            run = paragraph.add_run(token.strip("*"))
            set_font(run, italic=True)
        pos = match.end()
    if pos < len(text):
        run = paragraph.add_run(text[pos:])
        set_font(run)


def add_formula(doc, formula):
    paragraph = doc.add_paragraph(style="Formula")
    paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = paragraph.add_run(formula.strip())
    set_font(run, name="Cambria Math", size=9.5)
    return paragraph


def add_quote(doc, text):
    paragraph = doc.add_paragraph(style="Quote")
    parse_inline(paragraph, text)
    return paragraph


def add_table(doc, rows):
    if not rows:
        return
    ncols = max(len(row) for row in rows)
    table = doc.add_table(rows=len(rows), cols=ncols)
    widths = [9360 // ncols] * ncols
    widths[-1] += 9360 - sum(widths)
    set_table_geometry(table, widths)
    for ridx, row in enumerate(rows):
        for cidx in range(ncols):
            cell = table.cell(ridx, cidx)
            cell.text = ""
            p = cell.paragraphs[0]
            p.paragraph_format.space_after = Pt(2)
            p.paragraph_format.line_spacing = 1.08
            value = row[cidx] if cidx < len(row) else ""
            parse_inline(p, value)
            if ridx == 0:
                set_cell_shading(cell, LIGHT_FILL)
                for run in p.runs:
                    run.bold = True
            else:
                set_cell_shading(cell, "FFFFFF")
    spacer = doc.add_paragraph()
    spacer.paragraph_format.space_after = Pt(2)


def parse_table_row(line):
    body = line.strip().strip("|")
    return [part.strip() for part in body.split("|")]


def configure_styles(doc):
    styles = doc.styles
    normal = styles["Normal"]
    normal.font.name = "Calibri"
    normal._element.rPr.rFonts.set(qn("w:eastAsia"), EAST_ASIA_FONT)
    normal.font.size = Pt(11)
    normal.paragraph_format.space_before = Pt(0)
    normal.paragraph_format.space_after = Pt(8)
    normal.paragraph_format.line_spacing = 1.333
    normal.paragraph_format.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY

    for name, size, color, before, after in [
        ("Heading 1", 16, BLUE, 18, 10),
        ("Heading 2", 13, BLUE, 12, 6),
        ("Heading 3", 12, DARK_BLUE, 8, 4),
    ]:
        style = styles[name]
        style.font.name = "Calibri"
        style._element.rPr.rFonts.set(qn("w:eastAsia"), EAST_ASIA_FONT)
        style.font.size = Pt(size)
        style.font.bold = True
        style.font.color.rgb = RGBColor.from_string(color)
        style.paragraph_format.space_before = Pt(before)
        style.paragraph_format.space_after = Pt(after)
        style.paragraph_format.keep_with_next = True

    formula = styles.add_style("Formula", WD_STYLE_TYPE.PARAGRAPH)
    formula.font.name = "Cambria Math"
    formula._element.rPr.rFonts.set(qn("w:eastAsia"), "Cambria Math")
    formula.font.size = Pt(9.5)
    formula.paragraph_format.space_before = Pt(4)
    formula.paragraph_format.space_after = Pt(4)
    formula.paragraph_format.line_spacing = 1.0
    formula.paragraph_format.keep_together = True

    quote = styles["Quote"]
    quote.font.name = "Calibri"
    quote._element.rPr.rFonts.set(qn("w:eastAsia"), EAST_ASIA_FONT)
    quote.font.size = Pt(10)
    quote.font.color.rgb = RGBColor.from_string("4B5563")
    quote.paragraph_format.left_indent = Inches(0.22)
    quote.paragraph_format.right_indent = Inches(0.12)
    quote.paragraph_format.space_before = Pt(5)
    quote.paragraph_format.space_after = Pt(8)
    quote.paragraph_format.line_spacing = 1.15
    ppr = quote._element.get_or_add_pPr()
    shd = OxmlElement("w:shd")
    shd.set(qn("w:fill"), LIGHT_FILL)
    ppr.append(shd)

    for style_name in ("List Bullet", "List Number"):
        style = styles[style_name]
        style.font.name = "Calibri"
        style._element.rPr.rFonts.set(qn("w:eastAsia"), EAST_ASIA_FONT)
        style.font.size = Pt(11)
        style.paragraph_format.left_indent = Inches(0.5)
        style.paragraph_format.first_line_indent = Inches(-0.25)
        style.paragraph_format.space_after = Pt(4)
        style.paragraph_format.line_spacing = 1.208


def configure_section(section):
    section.top_margin = Inches(1)
    section.bottom_margin = Inches(1)
    section.left_margin = Inches(1)
    section.right_margin = Inches(1)
    section.header_distance = Inches(0.492)
    section.footer_distance = Inches(0.492)

    header = section.header
    header.is_linked_to_previous = False
    hp = header.paragraphs[0]
    hp.text = ""
    hp.alignment = WD_ALIGN_PARAGRAPH.LEFT
    hr = hp.add_run("局部感知算力互联网资源调度与多路径路由优化  |  第一版稿件")
    set_font(hr, size=9, color=MUTED)

    footer = section.footer
    footer.is_linked_to_previous = False
    fp = footer.paragraphs[0]
    fp.text = ""
    fp.alignment = WD_ALIGN_PARAGRAPH.RIGHT
    add_page_field(fp)


def write_document():
    lines = SRC.read_text(encoding="utf-8").splitlines()
    doc = Document()
    configure_styles(doc)
    configure_section(doc.sections[0])

    title_line = next((line for line in lines if line.startswith("# ")), "")
    subtitle_line = next((line for line in lines if line.startswith("## ")), "")
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_before = Pt(12)
    p.paragraph_format.space_after = Pt(4)
    run = p.add_run(title_line[2:].strip())
    set_font(run, size=23, color="0B2545", bold=True)
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_after = Pt(3)
    run = p.add_run(subtitle_line[3:].strip() if subtitle_line.startswith("## ") else "")
    set_font(run, size=14, color=MUTED)
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_after = Pt(16)
    run = p.add_run("版本 v0.1  |  2026-08-29  |  讨论稿")
    set_font(run, size=9.5, color=MUTED)

    title_seen = False
    subtitle_seen = False
    i = 0
    while i < len(lines):
        raw = lines[i]
        stripped = raw.strip()
        if raw.startswith("# ") and not title_seen:
            title_seen = True
            i += 1
            continue
        if raw.startswith("## ") and not subtitle_seen:
            subtitle_seen = True
            i += 1
            continue
        if not stripped:
            i += 1
            continue
        if stripped.startswith(">"):
            add_quote(doc, stripped[1:].strip())
            i += 1
            continue
        if stripped == r"\[":
            formula_lines = []
            i += 1
            while i < len(lines) and lines[i].strip() != r"\]":
                formula_lines.append(lines[i])
                i += 1
            if i < len(lines):
                i += 1
            add_formula(doc, "\n".join(formula_lines))
            continue
        heading = re.match(r"^(#{1,3})\s+(.+)$", stripped)
        if heading:
            level = len(heading.group(1))
            text = heading.group(2).strip()
            if level == 1 and text.startswith("研究"):
                doc.add_page_break()
            paragraph = doc.add_paragraph(style=f"Heading {level}")
            parse_inline(paragraph, text)
            i += 1
            continue
        if stripped.startswith("|"):
            table_lines = []
            while i < len(lines) and lines[i].strip().startswith("|"):
                table_lines.append(lines[i].strip())
                i += 1
            rows = []
            for line in table_lines:
                if re.match(r"^\|?\s*:?-{2,}", line):
                    continue
                rows.append(parse_table_row(line))
            add_table(doc, rows)
            continue
        numbered = re.match(r"^\d+\.\s+(.+)$", stripped)
        if numbered:
            paragraph = doc.add_paragraph(style="List Number")
            parse_inline(paragraph, numbered.group(1))
            i += 1
            continue
        bullet = re.match(r"^[-*]\s+(.+)$", stripped)
        if bullet:
            paragraph = doc.add_paragraph(style="List Bullet")
            parse_inline(paragraph, bullet.group(1))
            i += 1
            continue

        paragraph_lines = [stripped]
        i += 1
        while i < len(lines):
            nxt = lines[i].strip()
            if (
                not nxt
                or nxt.startswith((">", "|", r"\["))
                or re.match(r"^(#{1,3})\s+", nxt)
                or re.match(r"^\d+\.\s+", nxt)
                or re.match(r"^[-*]\s+", nxt)
            ):
                break
            paragraph_lines.append(nxt)
            i += 1
        paragraph = doc.add_paragraph()
        parse_inline(paragraph, " ".join(paragraph_lines))

    doc.core_properties.title = "局部感知算力互联网资源调度与多路径路由优化"
    doc.core_properties.subject = "三个研究点第一版稿件"
    doc.core_properties.author = "研究方案工作稿"
    doc.save(DST)


if __name__ == "__main__":
    write_document()
