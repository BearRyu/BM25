"""Typeset report.md as an A4 Korean research note.

Dependencies: reportlab and two TrueType (.ttf) faces with Korean glyphs.
Use --font and --bold-font when the automatic platform lookup is unsuitable.
"""

import argparse
from html import escape
from pathlib import Path
import re
import sys

from reportlab.lib import colors
from reportlab.lib.enums import TA_LEFT, TA_RIGHT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen import canvas
from reportlab.platypus import (
    BaseDocTemplate, Frame, PageBreak, PageTemplate, Paragraph, Spacer,
    Table, TableStyle,
)


BASE = Path(__file__).resolve().parent
PAPER_W, PAPER_H = A4
MARGIN = 49
WIDTH = PAPER_W - 2 * MARGIN
INK = colors.HexColor("#202831")
MUTED = colors.HexColor("#526271")
ACCENT = colors.HexColor("#164657")
PALE = colors.HexColor("#edf3f4")
LINE = colors.HexColor("#b5c4c9")


def default_fonts():
    import os
    windows = Path(os.environ.get("WINDIR", "C:/Windows")) / "Fonts"
    candidates = [
        (windows / "malgun.ttf", windows / "malgunbd.ttf"),
        (Path("/usr/share/fonts/truetype/nanum/NanumGothic.ttf"),
         Path("/usr/share/fonts/truetype/nanum/NanumGothicBold.ttf")),
        (Path("/Library/Fonts/NanumGothic.ttf"), Path("/Library/Fonts/NanumGothicBold.ttf")),
    ]
    return next(((r, b) for r, b in candidates if r.is_file() and b.is_file()), (None, None))


def rich_text(value):
    value = re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", escape(value.strip(), quote=False))
    return re.sub(r"\[([^\]]+)\]\((https?://[^ )]+)\)", r'<a href="\2" color="#164657">\1</a>', value)


def styles():
    base = dict(fontName="PaperRegular", fontSize=10.1, leading=16.4, textColor=INK,
                allowWidows=0, allowOrphans=0)
    def make(name, **changes):
        return ParagraphStyle(name, **{**base, **changes})
    return {
        "title": make("title",fontName="PaperBold",fontSize=20.3,leading=27,
                      textColor=ACCENT,spaceAfter=10),
        "heading": make("heading",fontName="PaperBold",fontSize=14.1,leading=18.7,
                        textColor=ACCENT,spaceBefore=8,spaceAfter=3.0,keepWithNext=True),
        "body": make("body",spaceAfter=5),
        "abstract": make("abstract",fontSize=10.0,leading=16,spaceAfter=7),
        "formula": make("formula",fontSize=10.7,leading=16.0,leftIndent=14,
                        textColor=ACCENT,spaceBefore=1,spaceAfter=6),
        "caption": make("caption",fontName="PaperBold",fontSize=9,leading=13.7,
                        textColor=ACCENT,spaceBefore=4,spaceAfter=4,keepWithNext=True),
        "reference": make("reference",fontSize=8.3,leading=12.2,textColor=MUTED,
                          leftIndent=14,firstLineIndent=-14,spaceAfter=2.3),
        "reference_heading": make("reference_heading",fontName="PaperBold",fontSize=10.2,
                                  leading=14.5,textColor=ACCENT,spaceBefore=7,spaceAfter=4,
                                  keepWithNext=True),
        "table_head": make("table_head",fontName="PaperBold",fontSize=8.6,leading=12.2,
                           textColor=ACCENT,alignment=TA_RIGHT),
        "table_body": make("table_body",fontSize=9.3,leading=13.1,alignment=TA_RIGHT),
    }


def make_table(rows, st):
    rows = [row for row in rows if not all(re.fullmatch(r":?-{2,}:?", c) for c in row)]
    width = len(rows[0])
    if any(len(row) != width for row in rows):
        raise ValueError("Inconsistent number of cells in the Markdown table")
    first = max(76, WIDTH * 0.23)
    cells = []
    for i, row in enumerate(rows):
        style = st["table_head" if i == 0 else "table_body"]
        left = ParagraphStyle(style.name + "_left", parent=style, alignment=TA_LEFT)
        cells.append([Paragraph(rich_text(v), left if j == 0 else style) for j, v in enumerate(row)])
    tab = Table(cells, colWidths=[first] + [(WIDTH - first) / (width - 1)] * (width - 1),
                repeatRows=1)
    tab.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), PALE),
        ("LINEABOVE", (0, 0), (-1, 0), 0.85, ACCENT),
        ("LINEBELOW", (0, 0), (-1, 0), 0.45, LINE),
        ("LINEBELOW", (0, -1), (-1, -1), 0.65, ACCENT),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("LEFTPADDING", (0, 0), (-1, -1), 5),
        ("RIGHTPADDING", (0, 0), (-1, -1), 5),
        ("TOPPADDING", (0, 0), (-1, -1), 3),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 3),
    ]))
    return tab


def flow(source):
    st = styles()
    lines = source.splitlines()
    story = []
    index = 0
    while index < len(lines):
        line = lines[index].strip()
        index += 1
        if not line:
            continue
        if line == "<!-- pagebreak -->":
            story.append(PageBreak())
            continue
        if line.startswith("|"):
            rows = [line.strip("|").split("|")]
            while index < len(lines) and lines[index].lstrip().startswith("|"):
                rows.append(lines[index].strip().strip("|").split("|"))
                index += 1
            story.extend([make_table([[c.strip() for c in r] for r in rows], st), Spacer(1, 6)])
            continue
        if line.startswith("# "):
            kind, value = "title", line[2:]
        elif line == "## References":
            kind, value = "reference_heading", "References"
        elif line.startswith("## "):
            kind, value = "heading", line[3:]
        elif line.startswith("**초록**"):
            kind, value = "abstract", line
        elif line.startswith(("**표 ", "**그림 ")):
            kind, value = "caption", line
        elif line.startswith("> "):
            kind, value = "formula", line[2:]
        elif re.match(r"^\[\d+\]\s", line):
            kind, value = "reference", line
        else:
            kind, value = "body", line
        story.append(Paragraph(rich_text(value), st[kind]))
    return story


class PaperDocument(BaseDocTemplate):
    def __init__(self, destination, title):
        super().__init__(str(destination), pagesize=A4, title=title, author="",
                         leftMargin=MARGIN, rightMargin=MARGIN, topMargin=47,
                         bottomMargin=47, allowSplitting=True)
        self.frame = Frame(MARGIN, 47, WIDTH, PAPER_H - 94, id="main",
                           leftPadding=0, rightPadding=0, topPadding=0, bottomPadding=0)
        self.addPageTemplates(PageTemplate(id="paper", frames=[self.frame], onPage=self.footer))

    def footer(self, cv, doc):
        cv.saveState()
        cv.setStrokeColor(LINE)
        cv.setLineWidth(0.4)
        cv.line(MARGIN, 35, PAPER_W - MARGIN, 35)
        cv.setFillColor(MUTED)
        cv.setFont("PaperRegular", 8)
        cv.drawString(MARGIN, 23, "Qwen 문서 재정렬의 출력층 비교")
        cv.drawRightString(PAPER_W - MARGIN, 23, str(doc.page))
        cv.restoreState()


def main():
    regular, bold = default_fonts()
    args = argparse.ArgumentParser(description=__doc__)
    args.add_argument("--source", type=Path, default=BASE / "report.md")
    args.add_argument("--output", type=Path, default=BASE / "paper.pdf")
    args.add_argument("--font", type=Path, default=regular)
    args.add_argument("--bold-font", type=Path, default=bold)
    opt = args.parse_args()
    if not opt.font or not opt.bold_font or not opt.font.is_file() or not opt.bold_font.is_file():
        args.error("Supply Korean TrueType fonts with --font and --bold-font (e.g. NanumGothic).")
    source = opt.source.read_text(encoding="utf-8")
    non_ascii = {ord(char) for char in source if ord(char) >= 128 and not char.isspace()}
    for key, path in (("PaperRegular", opt.font), ("PaperBold", opt.bold_font)):
        font = TTFont(key, str(path))
        absent = sorted(code for code in non_ascii if not font.face.charToGlyph.get(code))
        if absent:
            codes = ", ".join(f"U+{code:04X}" for code in absent)
            args.error(f"{path.name} is missing glyphs in the manuscript: {codes}")
        pdfmetrics.registerFont(font)
    pdfmetrics.registerFontFamily("PaperRegular", normal="PaperRegular", bold="PaperBold")
    title = next(line[2:] for line in source.splitlines() if line.startswith("# "))
    doc = PaperDocument(opt.output, title)

    def stable_canvas(*args, **kwargs):
        # Stable PDF dates and object IDs for identical source, fonts and ReportLab.
        return canvas.Canvas(*args, **{**kwargs, "invariant": 1})

    doc.build(flow(source), canvasmaker=stable_canvas)
    if doc.page != 2:
        sys.exit(f"Expected 2 pages, rendered {doc.page}. Check the source layout.")
    print(f"{opt.output.name}: {doc.page} pages")


if __name__ == "__main__":
    main()
