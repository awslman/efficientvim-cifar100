"""将 ``paper/report.md`` 同源构建为 Word 报告（.docx）与最终 PDF。

- Word：读取 ``paper/report_template.docx``，只保留封面 XML 元素（前 10 个
  非 sectPr 元素），清空旧正文后按 Markdown 追加新正文。
- PDF：用 ``reportlab`` 按 A4 版心（左右边距 2cm）排版，嵌入系统宋体/黑体/Times
  字体；封面用模板内校徽原图按原模板结构绘制（题目、带边框成员/班级/导师/学期
  表格、评分与评语栏），正文页脚自动编号；表格跨页自动重复表头，图注与图片同页。
- 排版保证：``**粗体**`` 转成真实粗体，绝不残留字面 ``**``；表格与图片均来自
  Markdown 中引用的脚本产物，不手写实验数值。

用法：
    python scripts/build_report.py
"""

import argparse
import re
import zipfile
from contextlib import contextmanager
from pathlib import Path
from typing import Any
from xml.sax.saxutils import escape

import docx
from docx.enum.style import WD_STYLE_TYPE
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt, RGBColor
from PIL import Image
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import cm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import (
    BaseDocTemplate,
    Frame,
    KeepTogether,
    NextPageTemplate,
    PageBreak,
    PageTemplate,
    Paragraph,
    Spacer,
    Table,
    TableStyle,
)
from reportlab.platypus import (
    Image as RLImage,
)

REPO_ROOT = Path(__file__).resolve().parents[1]

MEMBER_LINE = "202425310816-麦俊荣"
CLASS_LINE = "24级计算机8班"
ADVISOR_LINE = "蓝连涛"
TERM_LINE = "2026-2027-1"
COVER_TITLE = "《EfficientViM：轻量视觉模型复现与效率分析》论文复现报告"


# ---------------------------------------------------------------------------
# Word (.docx) builders
# ---------------------------------------------------------------------------


def set_run_font(
    run: Any,
    east_asia: str = "宋体",
    ascii_font: str = "Times New Roman",
    size_pt: float | None = None,
    bold: bool | None = None,
) -> None:
    """Apply East Asian and Latin fonts explicitly on a docx run."""
    run.font.name = ascii_font
    rpr = run._element.get_or_add_rPr()
    rfonts = rpr.find(qn("w:rFonts"))
    if rfonts is None:
        rfonts = OxmlElement("w:rFonts")
        rpr.insert(0, rfonts)
    rfonts.set(qn("w:eastAsia"), east_asia)
    rfonts.set(qn("w:ascii"), ascii_font)
    rfonts.set(qn("w:hAnsi"), ascii_font)
    if size_pt is not None:
        run.font.size = Pt(size_pt)
    if bold is not None:
        run.bold = bold


def set_shading_docx(element: Any, fill_hex: str) -> None:
    """Add w:shd background fill to a docx paragraph pPr or cell tcPr."""
    pr = (
        element.get_or_add_pPr()
        if hasattr(element, "get_or_add_pPr")
        else element.get_or_add_tcPr()
    )
    shd = pr.find(qn("w:shd"))
    if shd is None:
        shd = OxmlElement("w:shd")
        pr.append(shd)
    shd.set(qn("w:fill"), fill_hex)


def add_inline_runs_docx(
    para: Any, text: str, size_pt: float | None = 10.5
) -> None:
    """Parse ``**bold**`` and `` `code` `` into docx runs."""
    for part in re.split(r"(\*\*.*?\*\*|`.*?`)", text):
        if not part:
            continue
        if part.startswith("**") and part.endswith("**") and len(part) > 4:
            r = para.add_run(part[2:-2])
            set_run_font(r, size_pt=size_pt, bold=True)
        elif part.startswith("`") and part.endswith("`") and len(part) > 2:
            r = para.add_run(part[1:-1])
            set_run_font(
                r,
                ascii_font="Consolas",
                size_pt=(size_pt - 0.5 if size_pt else 9.5),
            )
        else:
            r = para.add_run(part.replace("**", ""))
            set_run_font(r, size_pt=size_pt)


def ensure_heading_style(doc: Any, level: int) -> Any:
    """Return heading style for ``level``, creating H3/H4 if missing."""
    name = f"Heading {level}"
    try:
        return doc.styles[name]
    except KeyError:
        style = doc.styles.add_style(name, WD_STYLE_TYPE.PARAGRAPH)
        style.base_style = doc.styles["Normal"]
        style.font.bold = True
        style.font.color.rgb = RGBColor(0, 0, 0)
        ppr = style.element.get_or_add_pPr()
        outline = OxmlElement("w:outlineLvl")
        outline.set(qn("w:val"), str(level - 1))
        ppr.append(outline)
        return style


def set_cell_text_docx(cell: Any, text: str, size_pt: float = 10.5) -> None:
    """Set cover table cell text preserving first-run formatting."""
    p = cell.paragraphs[0]
    for extra_p in cell.paragraphs[1:]:
        extra_p._element.getparent().remove(extra_p._element)
    if p.runs:
        p.runs[0].text = text
        for r in p.runs[1:]:
            r._element.getparent().remove(r._element)
        set_run_font(p.runs[0], size_pt=size_pt)
    else:
        r = p.add_run(text)
        set_run_font(r, size_pt=size_pt)


def prepare_cover_docx(template_path: Path) -> Any:
    """Open cover template, strip old body and fill cover fields."""
    doc = docx.Document(str(template_path))
    body_children = [
        el for el in list(doc.element.body) if el.tag != qn("w:sectPr")
    ]
    if len(body_children) < 11:
        raise ValueError("template docx does not have expected cover layout")
    for el in body_children[10:]:
        el.getparent().remove(el)
    tbl = doc.tables[0]
    set_cell_text_docx(tbl.rows[0].cells[1], COVER_TITLE, 11)
    set_cell_text_docx(tbl.rows[1].cells[1], MEMBER_LINE, 12)
    set_cell_text_docx(tbl.rows[2].cells[1], "", 12)
    set_cell_text_docx(tbl.rows[3].cells[1], CLASS_LINE, 12)
    for level, size_pt in ((1, 14), (2, 12), (3, 11)):
        st = ensure_heading_style(doc, level)
        st.font.name = "Times New Roman"
        st.font.size = Pt(size_pt)
        st.font.bold = True
        st.font.color.rgb = RGBColor(0, 0, 0)
        rpr = st.element.get_or_add_rPr()
        rfonts = rpr.find(qn("w:rFonts"))
        if rfonts is None:
            rfonts = OxmlElement("w:rFonts")
            rpr.insert(0, rfonts)
        rfonts.set(qn("w:eastAsia"), "黑体")
    return doc


def display_width(text: str) -> int:
    """Display width approximation (CJK counts as 2 columns)."""
    return sum(2 if ord(ch) > 127 else 1 for ch in text)


def _is_table_sep(line: str) -> bool:
    """Return True for Markdown alignment separator row."""
    cells = [c.strip() for c in line.strip().strip("|").split("|")]
    return bool(cells) and all(re.fullmatch(r":?-{2,}:?", c) for c in cells)


def _parse_table_rows(block_lines: list[str]) -> list[list[str]]:
    """Parse Markdown table lines into rectangular string matrix."""
    rows = []
    for ln in block_lines:
        if _is_table_sep(ln):
            continue
        rows.append([c.strip() for c in ln.strip().strip("|").split("|")])
    ncols = max((len(r) for r in rows), default=0)
    return [r + [""] * (ncols - len(r)) for r in rows]


def _col_widths(rows: list[list[str]], avail: float) -> list[float]:
    """Compute smoothed proportional column widths from text lengths."""
    ncols = len(rows[0])
    weights = []
    for ci in range(ncols):
        body_ws = [
            display_width(r[ci].replace("**", "")) for r in rows[1:]
        ] or [display_width(rows[0][ci])]
        max_w = max(body_ws)
        header_w = display_width(rows[0][ci].replace("**", ""))
        raw = max(4.0, min(float(max(max_w, min(header_w, 16))), 28.0))
        weights.append(raw**0.5)
    weights[0] *= 1.35
    total = sum(weights)
    return [avail * w / total for w in weights]


def add_table_docx(doc: Any, block_lines: list[str], avail_cm: float) -> None:
    """Add bordered Word table with header shading and repeated header row."""
    rows = _parse_table_rows(block_lines)
    if not rows:
        return
    ncols = len(rows[0])
    table = doc.add_table(rows=len(rows), cols=ncols)
    table.style = "Table Grid"
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    table.autofit = False
    widths = _col_widths(rows, avail_cm)
    for ri, rdata in enumerate(rows):
        row = table.rows[ri]
        trpr = row._tr.get_or_add_trPr()
        trpr.append(OxmlElement("w:cantSplit"))
        if ri == 0:
            trpr.append(OxmlElement("w:tblHeader"))
        for ci, val in enumerate(rdata):
            cell = row.cells[ci]
            cell.width = Cm(widths[ci])
            p = cell.paragraphs[0]
            p.paragraph_format.space_before = Pt(2)
            p.paragraph_format.space_after = Pt(2)
            if ri == 0:
                set_shading_docx(cell._tc, "D9E2F3")
                p.alignment = WD_ALIGN_PARAGRAPH.CENTER
            add_inline_runs_docx(p, val, size_pt=7.5 if ncols >= 8 else 8.5)
            if ri == 0:
                for run in p.runs:
                    run.bold = True


def resolve_image_path(rel_path: str, md_dir: Path) -> Path:
    """Resolve figure path relative to repo root then markdown directory."""
    p_rel = Path(rel_path)
    candidates = (
        [p_rel]
        if p_rel.is_absolute()
        else [
            REPO_ROOT / p_rel,
            md_dir / p_rel,
        ]
    )
    found = next((p for p in candidates if p.exists()), None)
    if found is None:
        raise FileNotFoundError(f"figure not found: {rel_path}")
    return found


def add_image_docx(
    doc: Any, caption: str, rel_path: str, md_dir: Path
) -> None:
    """Insert centered picture scaled to fit box and caption kept together."""
    img_path = resolve_image_path(rel_path, md_dir)
    with Image.open(img_path) as im:
        w_px, h_px = im.size
        dpi = im.info.get("dpi", (200, 200))[0] or 200
    natural_w_cm = w_px / dpi * 2.54
    disp_w_cm = min(16.5, natural_w_cm, 19.5 * (w_px / h_px))
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.keep_with_next = True
    p.paragraph_format.space_before = Pt(6)
    p.add_run().add_picture(str(img_path), width=Cm(disp_w_cm))
    cap = doc.add_paragraph()
    cap.alignment = WD_ALIGN_PARAGRAPH.CENTER
    cap.paragraph_format.space_after = Pt(8)
    r = cap.add_run(caption)
    set_run_font(r, size_pt=9.5, bold=True)


def load_markdown_lines(markdown_path: Path) -> list[str]:
    """Expand standalone include directives into script tables."""
    out: list[str] = []
    for line in markdown_path.read_text(encoding="utf-8").splitlines():
        m = re.fullmatch(r"\{\{include:(.+?)\}\}", line.strip())
        if m:
            inc_path = Path(m.group(1))
            if not inc_path.is_absolute():
                inc_path = REPO_ROOT / inc_path
            if not inc_path.exists():
                raise FileNotFoundError(f"included table missing: {inc_path}")
            inc_text = inc_path.read_text(encoding="utf-8")
            inc_text = re.sub(r"<!--.*?-->", "", inc_text, flags=re.S)
            for inc_line in inc_text.strip().splitlines():
                if inc_line.startswith("## "):
                    inc_line = "### " + inc_line[3:]
                elif inc_line.startswith("### "):
                    inc_line = "#### " + inc_line[4:]
                out.append(inc_line)
            out.append("")
        else:
            out.append(line)
    text = re.sub(r"<!--.*?-->", "", "\n".join(out), flags=re.S)
    return text.splitlines()


def build_docx(
    markdown_path: Path, template_path: Path, out_docx: Path
) -> Path:
    """Convert Markdown into cover-preserving Word document."""
    doc = prepare_cover_docx(template_path)
    section = doc.sections[0]
    avail_cm = (
        section.page_width.cm
        - section.left_margin.cm
        - section.right_margin.cm
        - 0.3
    )
    lines = load_markdown_lines(markdown_path)
    first_body = True

    def mark_first(para: Any) -> None:
        nonlocal first_body
        if first_body:
            para.paragraph_format.page_break_before = True
            first_body = False

    i = 0
    while i < len(lines):
        stripped = lines[i].strip()
        if not stripped:
            i += 1
            continue
        if stripped.startswith("```"):
            i += 1
            code_lines = []
            while i < len(lines) and not lines[i].strip().startswith("```"):
                code_lines.append(lines[i])
                i += 1
            i += 1
            for idx, cl in enumerate(code_lines):
                p = doc.add_paragraph()
                p.paragraph_format.space_before = Pt(0)
                p.paragraph_format.space_after = Pt(0)
                p.paragraph_format.left_indent = Cm(0.5)
                set_shading_docx(p._p, "F4F4F4")
                if idx == 0:
                    mark_first(p)
                r = p.add_run(cl if cl else " ")
                set_run_font(r, ascii_font="Consolas", size_pt=8.5)
            continue
        if stripped.startswith("|"):
            block = []
            while i < len(lines) and lines[i].strip().startswith("|"):
                block.append(lines[i].strip())
                i += 1
            add_table_docx(doc, block, avail_cm)
            first_body = False
            continue
        m_img = re.match(r"^!\[(.*?)\]\((.*?)\)$", stripped)
        if m_img:
            add_image_docx(
                doc, m_img.group(1), m_img.group(2), markdown_path.parent
            )
            if first_body:
                doc.paragraphs[-2].paragraph_format.page_break_before = True
                first_body = False
            i += 1
            continue
        m_head = re.match(r"^(#{1,4})\s+(.*)$", stripped)
        if m_head:
            hashes, text = m_head.groups()
            text = text.replace("**", "")
            if len(hashes) == 1:
                p = doc.add_paragraph()
                p.alignment = WD_ALIGN_PARAGRAPH.CENTER
                p.paragraph_format.space_after = Pt(10)
                r = p.add_run(text)
                set_run_font(r, east_asia="黑体", size_pt=15, bold=True)
            else:
                level = len(hashes) - 1
                st = ensure_heading_style(doc, level)
                p = doc.add_paragraph(style=st)
                p.paragraph_format.space_before = Pt(10 if level == 1 else 6)
                p.paragraph_format.space_after = Pt(5)
                p.paragraph_format.keep_with_next = True
                r = p.add_run(text)
                set_run_font(
                    r,
                    east_asia="黑体",
                    size_pt={1: 14, 2: 12, 3: 11}[level],
                    bold=True,
                )
            mark_first(p)
            i += 1
            continue
        if stripped.startswith(">"):
            p = doc.add_paragraph()
            p.paragraph_format.left_indent = Cm(0.4)
            p.paragraph_format.space_after = Pt(4)
            add_inline_runs_docx(p, stripped.lstrip("> ").strip(), 9.0)
            mark_first(p)
            i += 1
            continue
        m_bullet = re.match(r"^[-*]\s+(.*)$", stripped)
        m_num = re.match(r"^(\d+[.)])\s+(.*)$", stripped)
        if m_bullet or m_num:
            p = doc.add_paragraph()
            p.paragraph_format.left_indent = Cm(0.74)
            p.paragraph_format.first_line_indent = Cm(-0.4)
            p.paragraph_format.space_after = Pt(2)
            prefix = "•  " if m_bullet else ""
            body_txt = (
                m_bullet.group(1)
                if m_bullet
                else (m_num.group(1) + " " + m_num.group(2))
            )
            add_inline_runs_docx(p, prefix + body_txt, 10.5)
            mark_first(p)
            i += 1
            continue

        para_text = stripped
        i += 1
        while i < len(lines):
            nxt = lines[i].strip()
            if (
                not nxt
                or nxt.startswith(("#", "|", ">", "```", "- ", "* ", "!["))
                or re.match(r"^\d+[.)]\s+", nxt)
            ):
                break
            para_text += nxt
            i += 1
        p = doc.add_paragraph()
        p.paragraph_format.first_line_indent = Pt(21)
        p.paragraph_format.line_spacing = 1.3
        p.paragraph_format.space_after = Pt(4)
        if para_text.startswith("关键词") or para_text.startswith("**关键词"):
            p.paragraph_format.first_line_indent = Pt(0)
        add_inline_runs_docx(p, para_text, 10.5)
        mark_first(p)

    out_docx.parent.mkdir(parents=True, exist_ok=True)
    doc.save(str(out_docx))
    return out_docx


# ---------------------------------------------------------------------------
# PDF (reportlab) builders
# ---------------------------------------------------------------------------


def register_pdf_fonts() -> None:
    """Register embedded Chinese and Latin fonts from Windows Fonts."""
    fonts_dir = Path("C:/Windows/Fonts")
    pdfmetrics.registerFont(
        TTFont("SimSun", str(fonts_dir / "simsun.ttc"), subfontIndex=0)
    )
    pdfmetrics.registerFont(TTFont("SimHei", str(fonts_dir / "simhei.ttf")))
    pdfmetrics.registerFont(TTFont("Times", str(fonts_dir / "times.ttf")))
    pdfmetrics.registerFont(
        TTFont("Times-Bold", str(fonts_dir / "timesbd.ttf"))
    )
    pdfmetrics.registerFontFamily(
        "SimSun",
        normal="SimSun",
        bold="SimHei",
        italic="SimSun",
        boldItalic="SimHei",
    )


def _mix_fonts_segment(seg: str) -> str:
    """Wrap contiguous ASCII spans in Times font tag."""
    out = []
    for part in re.split(r"([\x00-\x7F]+)", seg):
        if not part:
            continue
        if all(ord(c) < 128 for c in part):
            out.append(f'<font name="Times">{escape(part)}</font>')
        else:
            out.append(escape(part))
    return "".join(out)


def md_inline_to_pdf(text: str) -> str:
    """Convert inline Markdown to reportlab Paragraph XML markup."""
    out = []
    for part in re.split(r"(\*\*.*?\*\*|`.*?`)", text):
        if not part:
            continue
        if part.startswith("**") and part.endswith("**") and len(part) > 4:
            inner_b = part[2:-2].replace("`", "")
            out.append(f"<b>{_mix_fonts_segment(inner_b)}</b>")
        elif part.startswith("`") and part.endswith("`") and len(part) > 2:
            inner = escape(part[1:-1])
            out.append(f'<font name="SimSun">{inner}</font>')
        else:
            out.append(_mix_fonts_segment(part.replace("**", "")))
    return "".join(out).replace("`", "")


def extract_logo_image(template_path: Path, tmp_dir: Path) -> Path:
    """Extract school logo JPEG (image1) from cover template docx."""
    tmp_dir.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(template_path) as z:
        data = z.read("word/media/image1.jpeg")
    logo_path = tmp_dir / "cover_logo.jpeg"
    logo_path.write_bytes(data)
    return logo_path


def make_cover_page_template(
    logo_path: Path,
) -> tuple[Any, Any]:
    """Build Cover PageTemplate drawing original template layout elements."""
    page_w, page_h = A4

    def draw_cover(canvas: Any, _doc: Any) -> None:
        canvas.saveState()
        logo_w = 13.2 * cm
        logo_h = logo_w * (322.0 / 1175.0)
        canvas.drawImage(
            str(logo_path),
            (page_w - logo_w) / 2,
            page_h - 4.2 * cm - logo_h,
            width=logo_w,
            height=logo_h,
        )
        canvas.setFont("SimHei", 22)
        canvas.drawCentredString(
            page_w / 2, page_h - 10.2 * cm, "《深度学习》课程项目报告"
        )

        rows_data = [
            ["题    目：", COVER_TITLE],
            ["小组成员：", MEMBER_LINE],
            ["", ""],
            ["专业班级：", CLASS_LINE],
            ["指导老师：", ADVISOR_LINE],
            ["开课时间：", TERM_LINE],
        ]
        tstyle = ParagraphStyle(
            "cover_cell",
            fontName="SimSun",
            fontSize=10.5,
            leading=15,
        )
        tstyle_lbl = ParagraphStyle(
            "cover_lbl", parent=tstyle, alignment=TA_CENTER
        )
        tstyle_title = ParagraphStyle(
            "cover_title", parent=tstyle, fontSize=10
        )
        pdata = [
            [
                Paragraph(escape(r[0]).replace(" ", "&nbsp;"), tstyle_lbl),
                Paragraph(escape(r[1]), tstyle_title if ri == 0 else tstyle),
            ]
            for ri, r in enumerate(rows_data)
        ]
        t = Table(
            pdata, colWidths=[4.2 * cm, 9.8 * cm], rowHeights=[1.35 * cm] * 6
        )
        t.setStyle(
            TableStyle(
                [
                    ("GRID", (0, 0), (-1, -1), 0.8, colors.black),
                    ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                    ("BACKGROUND", (0, 0), (-1, -1), colors.white),
                ]
            )
        )
        tw, th = t.wrapOn(canvas, 14 * cm, 10 * cm)
        t.drawOn(canvas, (page_w - tw) / 2, page_h - 12.2 * cm - th)

        # 评分 / 评语 area (preserving original labels and boxes)
        box_x = (page_w - 14.0 * cm) / 2
        box_top = page_h - 22.6 * cm
        canvas.setFont("SimSun", 12)
        canvas.drawString(box_x + 0.3 * cm, box_top + 0.25 * cm, "评分：")
        canvas.line(
            box_x + 2.2 * cm,
            box_top + 0.2 * cm,
            box_x + 6.5 * cm,
            box_top + 0.2 * cm,
        )
        box_h = 3.8 * cm
        canvas.rect(box_x, box_top - box_h, 14.0 * cm, box_h, stroke=1, fill=0)
        canvas.setFont("SimSun", 12)
        canvas.drawString(box_x + 0.3 * cm, box_top - 0.7 * cm, "评语：")
        canvas.restoreState()

    def draw_body_bg(canvas: Any, _doc: Any) -> None:
        canvas.saveState()
        canvas.setFont("Times", 9.5)
        canvas.drawCentredString(
            page_w / 2, 1.1 * cm, str(canvas.getPageNumber() - 1)
        )
        canvas.restoreState()

    cover_frame = Frame(
        1.5 * cm, 1.5 * cm, page_w - 3 * cm, page_h - 3 * cm, id="cover_f"
    )
    body_frame = Frame(
        2.0 * cm, 1.8 * cm, page_w - 4.0 * cm, page_h - 3.4 * cm, id="body_f"
    )
    cover_tpl = PageTemplate(
        id="Cover", frames=[cover_frame], onPage=draw_cover
    )
    body_tpl = PageTemplate(
        id="Body", frames=[body_frame], onPage=draw_body_bg
    )
    return cover_tpl, body_tpl


@contextmanager
def tempfile_dir() -> Any:
    """Yield a fresh temporary directory (auto-cleaned)."""
    import tempfile

    with tempfile.TemporaryDirectory(prefix="evim_report_") as d:
        yield Path(d)


def build_pdf(markdown_path: Path, template_path: Path, out_pdf: Path) -> Path:
    """Render Markdown to A4 PDF with embedded fonts and cover layout."""
    register_pdf_fonts()
    page_w, _page_h = A4
    avail_w = page_w - 4.0 * cm

    st_title = ParagraphStyle(
        "title",
        fontName="SimHei",
        fontSize=15,
        leading=22,
        alignment=TA_CENTER,
        spaceAfter=12,
    )
    st_h1 = ParagraphStyle(
        "h1",
        fontName="SimHei",
        fontSize=13.5,
        leading=20,
        spaceBefore=11,
        spaceAfter=6,
        keepWithNext=True,
    )
    st_h2 = ParagraphStyle(
        "h2",
        fontName="SimHei",
        fontSize=11.5,
        leading=17,
        spaceBefore=7,
        spaceAfter=4,
        keepWithNext=True,
    )
    st_h3 = ParagraphStyle(
        "h3",
        fontName="SimHei",
        fontSize=10.5,
        leading=15,
        spaceBefore=5,
        spaceAfter=3,
        keepWithNext=True,
    )
    st_body = ParagraphStyle(
        "body",
        fontName="SimSun",
        fontSize=10.5,
        leading=17,
        spaceAfter=4,
        firstLineIndent=21,
    )
    st_note = ParagraphStyle(
        "note",
        fontName="SimSun",
        fontSize=9,
        leading=13,
        leftIndent=10,
        spaceAfter=5,
        textColor=colors.HexColor("#333333"),
    )
    st_bullet = ParagraphStyle(
        "bullet",
        parent=st_body,
        leftIndent=18,
        firstLineIndent=-12,
        spaceAfter=2,
    )
    st_cap = ParagraphStyle(
        "cap",
        fontName="SimSun",
        fontSize=9.5,
        leading=13,
        alignment=TA_CENTER,
        spaceBefore=3,
        spaceAfter=8,
    )
    st_cell = ParagraphStyle(
        "cell", fontName="SimSun", fontSize=8.5, leading=12
    )
    st_cell_h = ParagraphStyle(
        "cellh", parent=st_cell, fontName="SimHei", alignment=TA_CENTER
    )
    st_cell_sm = ParagraphStyle(
        "cellsm", fontName="SimSun", fontSize=7.5, leading=10
    )
    st_cell_h_sm = ParagraphStyle(
        "cellhsm", parent=st_cell_sm, fontName="SimHei", alignment=TA_CENTER
    )

    with tempfile_dir() as tmp_dir:
        logo_path = extract_logo_image(template_path, Path(tmp_dir))
        cover_tpl, body_tpl = make_cover_page_template(logo_path)
        doc = BaseDocTemplate(
            str(out_pdf),
            pagesize=A4,
            leftMargin=2.0 * cm,
            rightMargin=2.0 * cm,
            topMargin=1.8 * cm,
            bottomMargin=1.8 * cm,
            title="EfficientViM 论文复现报告",
            author="麦俊荣 202425310816",
        )
        doc.addPageTemplates([cover_tpl, body_tpl])

        story: list[Any] = [
            Spacer(1, 1),
            NextPageTemplate("Body"),
            PageBreak(),
        ]
        lines = load_markdown_lines(markdown_path)
        i = 0
        while i < len(lines):
            stripped = lines[i].strip()
            if not stripped:
                i += 1
                continue
            if stripped.startswith("```"):
                i += 1
                code_lines = []
                while i < len(lines) and not lines[i].strip().startswith(
                    "```"
                ):
                    code_lines.append(lines[i])
                    i += 1
                i += 1
                # Render code lines as consecutive shaded paragraphs: uniform
                # background, no split-box seams, and natural page breaking.
                st_code_line = ParagraphStyle(
                    "codeline",
                    fontName="SimSun",
                    fontSize=8.5,
                    leading=11.8,
                    leftIndent=6,
                    rightIndent=6,
                    spaceBefore=0,
                    spaceAfter=0,
                    backColor=colors.HexColor("#F4F4F4"),
                )
                story.append(Spacer(1, 4))
                for cl in code_lines:
                    txt = escape(cl) if cl.strip() else "&nbsp;"
                    story.append(Paragraph(txt, st_code_line))
                story.append(Spacer(1, 6))
                continue
            if stripped.startswith("|"):
                block = []
                while i < len(lines) and lines[i].strip().startswith("|"):
                    block.append(lines[i].strip())
                    i += 1
                rows = _parse_table_rows(block)
                if rows:
                    widths = _col_widths(rows, avail_w)
                    ncols = len(rows[0])
                    cs, chs = (
                        (st_cell_sm, st_cell_h_sm)
                        if ncols >= 8
                        else (st_cell, st_cell_h)
                    )
                    data = [
                        [
                            Paragraph(
                                md_inline_to_pdf(c),
                                chs if ri == 0 else cs,
                            )
                            for c in row
                        ]
                        for ri, row in enumerate(rows)
                    ]
                    t = Table(data, colWidths=widths, repeatRows=1)
                    t.setStyle(
                        TableStyle(
                            [
                                (
                                    "GRID",
                                    (0, 0),
                                    (-1, -1),
                                    0.5,
                                    colors.HexColor("#666666"),
                                ),
                                (
                                    "BACKGROUND",
                                    (0, 0),
                                    (-1, 0),
                                    colors.HexColor("#D9E2F3"),
                                ),
                                ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                                ("LEFTPADDING", (0, 0), (-1, -1), 3),
                                ("RIGHTPADDING", (0, 0), (-1, -1), 3),
                                ("TOPPADDING", (0, 0), (-1, -1), 3),
                                ("BOTTOMPADDING", (0, 0), (-1, -1), 3),
                            ]
                        )
                    )
                    story.append(Spacer(1, 3))
                    story.append(t)
                    story.append(Spacer(1, 6))
                continue
            m_img = re.match(r"^!\[(.*?)\]\((.*?)\)$", stripped)
            if m_img:
                caption, rel = m_img.group(1), m_img.group(2)
                img_path = resolve_image_path(rel, markdown_path.parent)
                with Image.open(img_path) as im:
                    w_px, h_px = im.size
                    dpi = im.info.get("dpi", (200, 200))[0] or 200
                natural_w_pt = w_px / dpi * 72.0
                disp_w = min(avail_w, natural_w_pt)
                scale = min(disp_w / w_px, 19.0 * cm / h_px)
                rl_img = RLImage(
                    str(img_path), width=w_px * scale, height=h_px * scale
                )
                rl_img.hAlign = "CENTER"
                story.append(
                    KeepTogether(
                        [
                            Spacer(1, 6),
                            rl_img,
                            Paragraph(md_inline_to_pdf(caption), st_cap),
                        ]
                    )
                )
                i += 1
                continue
            m_head = re.match(r"^(#{1,4})\s+(.*)$", stripped)
            if m_head:
                hashes, text = m_head.groups()
                clean = escape(text.replace("**", ""))
                if len(hashes) == 1:
                    story.append(Paragraph(clean, st_title))
                elif len(hashes) == 2:
                    story.append(Paragraph(clean, st_h1))
                elif len(hashes) == 3:
                    story.append(Paragraph(clean, st_h2))
                else:
                    story.append(Paragraph(clean, st_h3))
                i += 1
                continue
            if stripped.startswith(">"):
                story.append(
                    Paragraph(
                        md_inline_to_pdf(stripped.lstrip("> ").strip()),
                        st_note,
                    )
                )
                i += 1
                continue
            m_bullet = re.match(r"^[-*]\s+(.*)$", stripped)
            m_num = re.match(r"^(\d+[.)])\s+(.*)$", stripped)
            if m_bullet or m_num:
                txt = (
                    ("•  " + m_bullet.group(1))
                    if m_bullet
                    else (m_num.group(1) + "  " + m_num.group(2))
                )
                story.append(Paragraph(md_inline_to_pdf(txt), st_bullet))
                i += 1
                continue

            para_text = stripped
            i += 1
            while i < len(lines):
                nxt = lines[i].strip()
                if (
                    not nxt
                    or nxt.startswith(("#", "|", ">", "```", "- ", "* ", "!["))
                    or re.match(r"^\d+[.)]\s+", nxt)
                ):
                    break
                para_text += nxt
                i += 1
            if para_text.startswith("关键词") or para_text.startswith(
                "**关键词"
            ):
                st_kw = ParagraphStyle("kw", parent=st_body, firstLineIndent=0)
                story.append(Paragraph(md_inline_to_pdf(para_text), st_kw))
            else:
                story.append(Paragraph(md_inline_to_pdf(para_text), st_body))

        out_pdf.parent.mkdir(parents=True, exist_ok=True)
        doc.build(story)
    return out_pdf


def verify_pdf_output(pdf_path: Path) -> None:
    """Extract PDF text with pypdf and assert required/forbidden content."""
    from pypdf import PdfReader

    reader = PdfReader(str(pdf_path))
    raw = "\n".join(page.extract_text() or "" for page in reader.pages)
    compact = re.sub(r"\s+", "", raw)
    forbidden = [
        "**",
        "TODO_HUMAN",
        "待填",
        "********",
        "*班",
        "见附录pareto",
        "并非实现失败",
        "高2.5个点",
        "0.48–0.55",
        "B.封面信息",
    ]
    for token in forbidden:
        target = re.sub(r"\s+", "", token)
        if target in compact:
            raise AssertionError(f"PDF contains forbidden text: {token!r}")
    required = ["14923-14933", "分工", "贡献", "生成式AI", "EfficientViM"]
    for token in required:
        target = re.sub(r"\s+", "", token)
        if target not in compact:
            raise AssertionError(f"PDF missing required text: {token!r}")
    print(
        f"PDF verification OK: {len(reader.pages)} pages, text checks passed",
        flush=True,
    )


def main(argv: list[str] | None = None) -> None:
    """CLI entry point for building report docx and PDF from same Markdown."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--markdown", default="paper/report.md")
    parser.add_argument("--template", default="paper/report_template.docx")
    parser.add_argument(
        "--docx-out", default="paper/EfficientViM_论文复现报告.docx"
    )
    parser.add_argument("--pdf-out", default="paper/麦俊荣 202425310816.pdf")
    args = parser.parse_args(argv)

    out_docx = build_docx(
        Path(args.markdown), Path(args.template), Path(args.docx_out)
    )
    print(f"docx saved -> {out_docx}", flush=True)
    out_pdf = build_pdf(
        Path(args.markdown), Path(args.template), Path(args.pdf_out)
    )
    print(f"pdf saved -> {out_pdf}", flush=True)
    verify_pdf_output(out_pdf)


if __name__ == "__main__":
    main()
