"""Turn the markdown CV written by the LLM into a simple, clean Word file (.docx)."""
import io
import re

from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.shared import Pt, RGBColor


def _add_runs(paragraph, text):
    """Write text with **bold** and *italic* parts."""
    for part in re.split(r"(\*\*[^*]+\*\*|\*[^*]+\*)", text):
        if part.startswith("**") and part.endswith("**"):
            paragraph.add_run(part[2:-2]).bold = True
        elif part.startswith("*") and part.endswith("*") and len(part) > 2:
            paragraph.add_run(part[1:-1]).italic = True
        elif part:
            paragraph.add_run(part)


def markdown_to_docx(markdown: str) -> bytes:
    doc = Document()
    style = doc.styles["Normal"]
    style.font.name, style.font.size = "Calibri", Pt(10.5)
    for section in doc.sections:
        section.left_margin = section.right_margin = Pt(54)
        section.top_margin = section.bottom_margin = Pt(48)

    first_heading_done = False
    for raw in markdown.splitlines():
        line = raw.rstrip()
        if not line.strip() or line.strip() == "---":
            continue
        if line.startswith("# "):
            p = doc.add_paragraph()
            run = p.add_run(line[2:].strip())
            run.bold, run.font.size = True, Pt(20)
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER
            first_heading_done = True
            continue
        if first_heading_done and not line.startswith(("#", "-", "*")) and len(doc.paragraphs) == 1:
            p = doc.add_paragraph()          # contact line under the name
            _add_runs(p, line.strip())
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER
            continue
        if line.startswith("## "):
            p = doc.add_paragraph()
            run = p.add_run(line[3:].strip().upper())
            run.bold, run.font.size = True, Pt(12)
            run.font.color.rgb = RGBColor(0x15, 0x65, 0xC0)
            p.paragraph_format.space_before = Pt(10)
            continue
        if line.startswith("### "):
            p = doc.add_paragraph()
            _add_runs(p, "**" + line[4:].strip().strip("*") + "**")
            p.paragraph_format.space_before = Pt(6)
            continue
        if re.match(r"^\s*[-*•] ", line):
            p = doc.add_paragraph(style="List Bullet")
            _add_runs(p, re.sub(r"^\s*[-*•] ", "", line))
            continue
        _add_runs(doc.add_paragraph(), line.strip())

    buf = io.BytesIO()
    doc.save(buf)
    return buf.getvalue()


def text_to_docx(text: str) -> bytes:
    """Plain-text letter -> Word file (one paragraph per block of lines)."""
    doc = Document()
    style = doc.styles["Normal"]
    style.font.name, style.font.size = "Calibri", Pt(11)
    for section in doc.sections:
        section.left_margin = section.right_margin = Pt(72)
    for block in str(text).strip().split("\n\n"):
        p = doc.add_paragraph()
        lines = block.strip().splitlines()
        for i, line in enumerate(lines):
            p.add_run(line.strip().replace("**", ""))
            if i < len(lines) - 1:
                p.add_run().add_break()
    buf = io.BytesIO()
    doc.save(buf)
    return buf.getvalue()
