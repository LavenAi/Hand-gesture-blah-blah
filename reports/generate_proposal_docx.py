#!/usr/bin/env python3
"""Generate the NUOL AI Major Project Design Proposal (.docx) and its academic figures.

Outputs:
  - reports/crisp_ml_diagram.png
  - reports/system_architecture.png
  - reports/gantt_chart_16w.png
  - reports/Project_Design_Proposal_Lao_Sign_Language.docx
"""

from __future__ import annotations

import math
import zipfile
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
import docx
from docx.enum.table import WD_ALIGN_VERTICAL, WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement, parse_xml
from docx.oxml.ns import nsdecls, qn
from docx.shared import Inches, Pt, RGBColor

ROOT = Path(__file__).resolve().parent.parent
REPORTS_DIR = ROOT / "reports"
UPLOADED_TEMPLATE = Path(
    "/home/antigravity/upload/c198796c-aa5c-4829-9fd5-a138660f7192/Update_ບົດລາຍງານວິຊາ_Project_Design.docx"
)
EMBLEM_PATH = REPORTS_DIR / "nuol_emblem.png"
CRISP_IMG = REPORTS_DIR / "crisp_ml_diagram.png"
ARCH_IMG = REPORTS_DIR / "system_architecture.png"
GANTT_IMG = REPORTS_DIR / "gantt_chart_16w.png"
OUT_DOCX = REPORTS_DIR / "Project_Design_Proposal_Lao_Sign_Language.docx"

LAO_FONT = "Phetsarath OT"
INK = RGBColor(0x18, 0x1C, 0x22)
TEAL = RGBColor(0x0F, 0x5E, 0x58)
MUTED = RGBColor(0x52, 0x5A, 0x65)


def extract_emblem() -> Path | None:
    if EMBLEM_PATH.is_file():
        return EMBLEM_PATH
    if UPLOADED_TEMPLATE.is_file():
        with zipfile.ZipFile(UPLOADED_TEMPLATE) as z:
            if "word/media/image1.png" in z.namelist():
                EMBLEM_PATH.parent.mkdir(parents=True, exist_ok=True)
                EMBLEM_PATH.write_bytes(z.read("word/media/image1.png"))
                return EMBLEM_PATH
    return None


def generate_crisp_ml_diagram(out_path: Path) -> None:
    """Create a crisp 6-phase CRISP-ML diagram with Lao + English labels."""
    fig, ax = plt.subplots(figsize=(9.0, 5.8), dpi=220)
    ax.set_xlim(-4.6, 4.6)
    ax.set_ylim(-3.1, 3.2)
    ax.axis("off")

    # Central hub
    center_circle = mpatches.Circle((0, 0), 1.02, facecolor="#ecfdf5", edgecolor="#0f766e", linewidth=2.2)
    ax.add_patch(center_circle)
    ax.text(0, 0.22, "CRISP-ML", ha="center", va="center", fontsize=14, fontweight="bold", color="#0f766e")
    ax.text(0, -0.18, "ຂະບວນການພັດທະນາ\nແບບຈຳລອງ AI", ha="center", va="center", fontsize=8.8, color="#1f2937")

    phases = [
        (90, "1. ກຳນົດບັນຫາ ແລະ ເປົ້າໝາຍ", "Problem & Goal Definition", "#0f766e"),
        (30, "2. ສຶກສາ ແລະ ເກັບກຳຂໍ້ມູນ", "Data Understanding & Collection", "#0284c7"),
        (-30, "3. ກະກຽມ ແລະ ຈັດການຂໍ້ມູນ", "Data Preparation & Augmentation", "#0369a1"),
        (-90, "4. ສ້າງ ແລະ ຝຶກສອນແບບຈຳລອງ", "Modeling & Training (4 Models)", "#d97706"),
        (-150, "5. ປະເມີນຜົນແບບຈຳລອງ", "Evaluation (Acc, F1, Latency)", "#b45309"),
        (150, "6. ນຳໃຊ້ແບບຈຳລອງ", "Deployment (ONNX Web & CLI)", "#047857"),
    ]

    rx, ry = 2.95, 2.15
    box_w, box_h = 2.55, 0.88

    coords = []
    for deg, lao_title, eng_sub, color in phases:
        rad = math.radians(deg)
        cx, cy = rx * math.cos(rad), ry * math.sin(rad)
        coords.append((cx, cy, deg))

        box = mpatches.FancyBboxPatch(
            (cx - box_w / 2, cy - box_h / 2),
            box_w,
            box_h,
            boxstyle="round,pad=0.06,rounding_size=0.14",
            facecolor="#ffffff",
            edgecolor=color,
            linewidth=2.0,
            zorder=3,
        )
        ax.add_patch(box)
        ax.text(cx, cy + 0.14, lao_title, ha="center", va="center", fontsize=8.4, fontweight="bold", color="#111827", zorder=4)
        ax.text(cx, cy - 0.19, eng_sub, ha="center", va="center", fontsize=7.6, color=color, fontweight="bold", zorder=4)

    # Clean outer clockwise arrows connecting each consecutive phase box cleanly
    arrow_pairs = [
        ((1.35, 2.05), (1.88, 1.58), -0.18),   # 1 -> 2
        ((2.98, 0.56), (2.98, -0.56), -0.12),  # 2 -> 3
        ((1.88, -1.58), (1.35, -2.05), -0.18), # 3 -> 4
        ((-1.35, -2.05), (-1.88, -1.58), -0.18), # 4 -> 5
        ((-2.98, -0.56), (-2.98, 0.56), -0.12),  # 5 -> 6
        ((-1.88, 1.58), (-1.35, 2.05), -0.18), # 6 -> 1
    ]
    for p1, p2, rad_curve in arrow_pairs:
        arrow = mpatches.FancyArrowPatch(
            p1,
            p2,
            connectionstyle=f"arc3,rad={rad_curve}",
            arrowstyle="-|>",
            mutation_scale=16,
            color="#334155",
            linewidth=2.0,
            zorder=5,
        )
        ax.add_patch(arrow)

    ax.text(
        0,
        2.95,
        "ແຜນວາດຂະບວນການ CRISP-ML ສຳລັບລະບົບຮູ້ຈຳພາສາມືລາວ (CRISP-ML Workflow)",
        ha="center",
        va="center",
        fontsize=11.5,
        fontweight="bold",
        color="#111827",
    )
    fig.tight_layout()
    fig.savefig(out_path, dpi=220, facecolor="white")
    plt.close(fig)


def generate_system_architecture_diagram(out_path: Path) -> None:
    """Create a crisp end-to-end 4-stage + custom ONNX architecture diagram."""
    fig, ax = plt.subplots(figsize=(10.8, 3.9), dpi=220)
    ax.set_xlim(0, 10.8)
    ax.set_ylim(0, 3.7)
    ax.axis("off")

    ax.text(
        5.4,
        3.38,
        "ສະຖາປັດຕະຍະກຳລະບົບຮູ້ຈຳພາສາມືລາວແບບເວລາຈິງ (End-to-End ONNX Architecture)",
        ha="center",
        va="center",
        fontsize=11,
        fontweight="bold",
        color="#111827",
    )

    stages = [
        (0.25, "1. Input\nກ້ອງ Webcam", "RGB Frame\n(Client-Side)", "#334155", "#f8fafc"),
        (2.35, "2. Palm Detector\nhand_detector.onnx", "[1,192,192,3]\n2016 SSD Anchors", "#0284c7", "#f0f9ff"),
        (4.45, "3. 3D Landmarks\nhand_landmarks.onnx", "[1,224,224,3]\n21 3D Points", "#0f766e", "#ecfdf5"),
        (6.55, "4. Feature Fusion\n192-d Vector", "128-d Embedder +\n63-d 3D + Hand", "#d97706", "#fffbeb"),
        (8.65, "5. LSL Classifier\nlsl_classifier.onnx", "Trained MLP ONNX\n14-20 Lao Signs", "#047857", "#ecfdf5"),
    ]

    w, h = 1.72, 1.55
    y0 = 1.22
    for idx, (x0, title, sub, edge, fill) in enumerate(stages):
        rect = mpatches.FancyBboxPatch(
            (x0, y0),
            w,
            h,
            boxstyle="round,pad=0.04,rounding_size=0.12",
            facecolor=fill,
            edgecolor=edge,
            linewidth=1.9,
            zorder=3,
        )
        ax.add_patch(rect)
        ax.text(x0 + w / 2, y0 + 1.06, title, ha="center", va="center", fontsize=7.9, fontweight="bold", color="#111827", zorder=4)
        ax.text(x0 + w / 2, y0 + 0.38, sub, ha="center", va="center", fontsize=7.1, color=edge, fontweight="bold", zorder=4)
        if idx < len(stages) - 1:
            arrow = mpatches.FancyArrowPatch(
                (x0 + w + 0.06, y0 + h / 2),
                (stages[idx + 1][0] - 0.06, y0 + h / 2),
                arrowstyle="-|>",
                mutation_scale=14,
                color="#334155",
                linewidth=1.8,
                zorder=5,
            )
            ax.add_patch(arrow)

    # Bottom deployment bar
    deploy_box = mpatches.FancyBboxPatch(
        (0.25, 0.22),
        10.12,
        0.64,
        boxstyle="round,pad=0.03,rounding_size=0.10",
        facecolor="#f1f5f9",
        edgecolor="#94a3b8",
        linewidth=1.3,
    )
    ax.add_patch(deploy_box)
    ax.text(
        5.31,
        0.54,
        "Deployment:  Browser Web App (ONNX Runtime Web / GitHub Pages: Collect LSL · Learn Signs · Arcade)   +   Python CLI / Future Desktop App",
        ha="center",
        va="center",
        fontsize=7.3,
        fontweight="bold",
        color="#1e293b",
    )

    fig.tight_layout()
    fig.savefig(out_path, dpi=220, facecolor="white")
    plt.close(fig)


def generate_gantt_chart(out_path: Path) -> None:
    """Generate a crisp 16-week (4-month) project Gantt chart with Lao + English tasks."""
    tasks = [
        ("1. ກຳນົດບັນຫາ, ທົບທວນທິດສະດີ ແລະ ຂຽນ Proposal", 1, 2, "#0f766e"),
        ("2. ອອກແບບລະບົບ ແລະ ສ້າງເຄື່ອງມືເກັບຂໍ້ມູນ LSL", 2, 3, "#0284c7"),
        ("3. ເກັບກຳຂໍ້ມູນພາສາມືລາວ (14-20 ທ່າ, ຫຼາຍຜູ້ສະແດງ)", 4, 3, "#0369a1"),
        ("4. ກະກຽມຂໍ້ມູນ, ສະກັດ 192-d Features & Augmentation", 6, 3, "#0d9488"),
        ("5. ຝຶກສອນ ແລະ ປຽບທຽບ 4 ແບບຈຳລອງ (MLP/SVM/RF/kNN)", 8, 3, "#d97706"),
        ("6. ປະເມີນຜົນ (CV, Confusion Matrix, Latency) & Export ONNX", 10, 2, "#b45309"),
        ("7. ນຳໃຊ້ໃນເວັບແອັບ (Learn Coach & Arcade) ແລະ ທົດສອບຜູ້ໃຊ້", 12, 3, "#047857"),
        ("8. ສະຫຼຸບຜົນ, ຂຽນບົດລາຍງານສະບັບສົມບູນ ແລະ ປ້ອງກັນບົດ", 14, 3, "#334155"),
    ]

    fig, ax = plt.subplots(figsize=(10.2, 4.9), dpi=220)
    y_pos = np.arange(len(tasks))[::-1]

    for y, (label, start, dur, color) in zip(y_pos, tasks):
        ax.barh(y, dur, left=start - 0.5, height=0.56, color=color, edgecolor="white", linewidth=0.8, alpha=0.92)
        ax.text(
            start - 0.5 + dur / 2,
            y,
            f"W{start}–W{start + dur - 1}",
            ha="center",
            va="center",
            color="white",
            fontsize=7.5,
            fontweight="bold",
        )

    ax.set_yticks(y_pos)
    ax.set_yticklabels([t[0] for t in tasks], fontsize=8.3, color="#111827")
    ax.set_xlim(0.5, 16.5)
    ax.set_xticks(range(1, 17))
    ax.set_xticklabels([f"W{w}" for w in range(1, 17)], fontsize=8.2, fontweight="bold")
    ax.set_xlabel("ໄລຍະເວລາດຳເນີນໂຄງການ — 16 ອາທິດ / 4 ເດືອນ (Weeks 1–16)", fontsize=9.5, fontweight="bold", labelpad=8)
    ax.set_title("ແຜນດຳເນີນໂຄງການ (Project Gantt Chart — 16 Weeks)", fontsize=11.5, fontweight="bold", pad=22)

    # Month separators & top labels
    for m_idx, m_start in enumerate([1, 5, 9, 13], start=1):
        if m_start > 1:
            ax.axvline(m_start - 0.5, color="#94a3b8", linestyle="--", linewidth=1.0, alpha=0.7)
        ax.text(
            m_start + 1.5,
            len(tasks) - 0.25,
            f"ເດືອນ {m_idx} (Month {m_idx})",
            ha="center",
            va="bottom",
            fontsize=8.3,
            fontweight="bold",
            color="#0f766e",
        )

    ax.grid(axis="x", linestyle=":", alpha=0.4)
    ax.set_axisbelow(True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    fig.tight_layout()
    fig.savefig(out_path, dpi=220, facecolor="white")
    plt.close(fig)


# =============================================================================
# DOCX Helpers (NUOL Official Styling: A4, 1in margins, Phetsarath OT 11/14pt)
# =============================================================================

def set_run_font(run, *, size: float = 11.0, bold: bool = False, italic: bool = False, color: RGBColor = INK):
    run.bold = bold
    run.italic = italic
    run.font.name = LAO_FONT
    run.font.size = Pt(size)
    run.font.color.rgb = color
    rPr = run._r.get_or_add_rPr()
    rFonts = rPr.find(qn("w:rFonts"))
    if rFonts is None:
        rFonts = OxmlElement("w:rFonts")
        rPr.insert(0, rFonts)
    rFonts.set(qn("w:ascii"), LAO_FONT)
    rFonts.set(qn("w:hAnsi"), LAO_FONT)
    rFonts.set(qn("w:cs"), LAO_FONT)
    rFonts.set(qn("w:eastAsia"), LAO_FONT)


def set_cell_shading(cell, fill_hex: str):
    tcPr = cell._tc.get_or_add_tcPr()
    shading = parse_xml(f'<w:shd {nsdecls("w")} w:fill="{fill_hex}"/>')
    tcPr.append(shading)


def set_table_borders(table, color: str = "CBD5E1"):
    tblPr = table._tbl.tblPr
    borders = parse_xml(
        f'<w:tblBorders {nsdecls("w")}>'
        f'  <w:top w:val="single" w:sz="4" w:space="0" w:color="{color}"/>'
        f'  <w:left w:val="single" w:sz="4" w:space="0" w:color="{color}"/>'
        f'  <w:bottom w:val="single" w:sz="4" w:space="0" w:color="{color}"/>'
        f'  <w:right w:val="single" w:sz="4" w:space="0" w:color="{color}"/>'
        f'  <w:insideH w:val="single" w:sz="4" w:space="0" w:color="{color}"/>'
        f'  <w:insideV w:val="single" w:sz="4" w:space="0" w:color="{color}"/>'
        f"</w:tblBorders>"
    )
    tblPr.append(borders)


def add_p(
    doc: docx.Document,
    text: str,
    *,
    size: float = 11.0,
    bold: bool = False,
    italic: bool = False,
    color: RGBColor = INK,
    align: WD_ALIGN_PARAGRAPH = WD_ALIGN_PARAGRAPH.LEFT,
    space_before: float = 0,
    space_after: float = 4,
    first_line_indent: float = 0,
    left_indent: float = 0,
):
    p = doc.add_paragraph()
    p.alignment = align
    pf = p.paragraph_format
    pf.space_before = Pt(space_before)
    pf.space_after = Pt(space_after)
    pf.line_spacing = 1.25
    if first_line_indent:
        pf.first_line_indent = Inches(first_line_indent)
    if left_indent:
        pf.left_indent = Inches(left_indent)
    run = p.add_run(text)
    set_run_font(run, size=size, bold=bold, italic=italic, color=color)
    return p


def add_heading_1(doc: docx.Document, text: str):
    p = add_p(
        doc,
        text,
        size=13.5,
        bold=True,
        color=TEAL,
        space_before=12,
        space_after=4,
    )
    p.paragraph_format.keep_with_next = True
    return p


def add_heading_2(doc: docx.Document, text: str):
    p = add_p(
        doc,
        text,
        size=11.5,
        bold=True,
        color=INK,
        space_before=8,
        space_after=3,
    )
    p.paragraph_format.keep_with_next = True
    return p


def add_bullet(doc: docx.Document, lead: str, body: str = ""):
    p = doc.add_paragraph()
    pf = p.paragraph_format
    pf.left_indent = Inches(0.35)
    pf.first_line_indent = Inches(-0.18)
    pf.space_before = Pt(1)
    pf.space_after = Pt(3)
    pf.line_spacing = 1.22
    r_dot = p.add_run("• ")
    set_run_font(r_dot, size=11.0, bold=True, color=TEAL)
    r_lead = p.add_run(lead)
    set_run_font(r_lead, size=11.0, bold=bool(body), color=INK)
    if body:
        r_body = p.add_run(body)
        set_run_font(r_body, size=11.0, bold=False, color=INK)
    return p


def add_figure(doc: docx.Document, img_path: Path, caption: str, width_in: float = 6.1):
    p_img = doc.add_paragraph()
    p_img.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_img.paragraph_format.space_before = Pt(6)
    p_img.paragraph_format.space_after = Pt(2)
    p_img.paragraph_format.keep_with_next = True
    p_img.add_run().add_picture(str(img_path), width=Inches(width_in))
    add_p(
        doc,
        caption,
        size=9.5,
        italic=True,
        color=MUTED,
        align=WD_ALIGN_PARAGRAPH.CENTER,
        space_before=0,
        space_after=8,
    )


def add_page_number_footer(section):
    footer = section.footer
    p = footer.paragraphs[0]
    p.alignment = WD_ALIGN_PARAGRAPH.RIGHT
    run = p.add_run()
    set_run_font(run, size=10.0, color=MUTED)
    fld1 = parse_xml(r'<w:fldChar %s w:fldCharType="begin"/>' % nsdecls("w"))
    instr = parse_xml(r'<w:instrText %s xml:space="preserve"> PAGE </w:instrText>' % nsdecls("w"))
    fld2 = parse_xml(r'<w:fldChar %s w:fldCharType="end"/>' % nsdecls("w"))
    run._r.append(fld1)
    run._r.append(instr)
    run._r.append(fld2)


def add_styled_table(doc: docx.Document, headers: list[str], rows: list[list[str]], col_widths: list[float]):
    table = doc.add_table(rows=1 + len(rows), cols=len(headers))
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    set_table_borders(table)

    # Header row
    hdr_cells = table.rows[0].cells
    for i, h in enumerate(headers):
        hdr_cells[i].width = Inches(col_widths[i])
        hdr_cells[i].vertical_alignment = WD_ALIGN_VERTICAL.CENTER
        set_cell_shading(hdr_cells[i], "0F5E58")
        p = hdr_cells[i].paragraphs[0]
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER if i == 0 else WD_ALIGN_PARAGRAPH.LEFT
        p.paragraph_format.space_before = Pt(4)
        p.paragraph_format.space_after = Pt(4)
        r = p.add_run(h)
        set_run_font(r, size=10.5, bold=True, color=RGBColor(0xFF, 0xFF, 0xFF))

    # Data rows
    for r_idx, row_data in enumerate(rows):
        cells = table.rows[r_idx + 1].cells
        fill = "F8FAFC" if r_idx % 2 == 1 else "FFFFFF"
        for c_idx, val in enumerate(row_data):
            cells[c_idx].width = Inches(col_widths[c_idx])
            cells[c_idx].vertical_alignment = WD_ALIGN_VERTICAL.CENTER
            set_cell_shading(cells[c_idx], fill)
            p = cells[c_idx].paragraphs[0]
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER if c_idx == 0 and len(val) <= 4 else WD_ALIGN_PARAGRAPH.LEFT
            p.paragraph_format.space_before = Pt(3.5)
            p.paragraph_format.space_after = Pt(3.5)
            r = p.add_run(val)
            set_run_font(r, size=10.0, bold=(c_idx == 0 and len(val) > 4), color=INK)
    return table


def build_proposal_docx():
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    emblem = extract_emblem()
    generate_crisp_ml_diagram(CRISP_IMG)
    generate_system_architecture_diagram(ARCH_IMG)
    generate_gantt_chart(GANTT_IMG)

    doc = docx.Document()

    # Exact NUOL A4 page layout (matching template)
    sec = doc.sections[0]
    sec.page_width = Inches(8.27)
    sec.page_height = Inches(11.69)
    sec.left_margin = Inches(1.0)
    sec.right_margin = Inches(1.0)
    sec.top_margin = Inches(0.95)
    sec.bottom_margin = Inches(0.95)
    add_page_number_footer(sec)

    # Default style font
    normal = doc.styles["Normal"]
    normal.font.name = LAO_FONT
    normal.font.size = Pt(11)

    # =========================================================================
    # OFFICIAL NUOL HEADER BLOCK
    # =========================================================================
    if emblem and emblem.is_file():
        p_emb = doc.add_paragraph()
        p_emb.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p_emb.paragraph_format.space_after = Pt(2)
        p_emb.add_run().add_picture(str(emblem), width=Inches(0.85))

    add_p(doc, "ສາທາລະນະລັດ ປະຊາທິປະໄຕ ປະຊາຊົນລາວ", size=12, bold=True, align=WD_ALIGN_PARAGRAPH.CENTER, space_after=1)
    add_p(doc, "ສັນຕິພາບ ເອກະລາດ ປະຊາທິປະໄຕ ເອກະພາບ ວັດທະນາຖາວອນ", size=11, bold=True, align=WD_ALIGN_PARAGRAPH.CENTER, space_after=8)

    add_p(doc, "ມະຫາວິທະຍາໄລແຫ່ງຊາດ", size=11.5, bold=True, space_after=1)
    add_p(doc, "ຄະນະວິທະຍາສາດທຳມະຊາດ", size=11.5, bold=True, space_after=1)
    add_p(doc, "ພາກວິຊາວິທະຍາສາດຄອມພິວເຕີ", size=11.5, bold=True, space_after=10)

    add_p(doc, "ບົດລາຍງານວິຊາ Project Design", size=14, bold=True, color=TEAL, align=WD_ALIGN_PARAGRAPH.CENTER, space_after=2)
    add_p(doc, "ສາຂາ ປັນຍາປະດິດ (AI)", size=12.5, bold=True, align=WD_ALIGN_PARAGRAPH.CENTER, space_after=10)

    # =========================================================================
    # TITLE & PROJECT TEAM
    # =========================================================================
    add_heading_1(doc, "ຊື່ບົດໂຄງການ (Title)")
    p_lao = doc.add_paragraph()
    p_lao.paragraph_format.space_after = Pt(4)
    p_lao.paragraph_format.line_spacing = 1.25
    r1 = p_lao.add_run("ພາສາລາວ: ")
    set_run_font(r1, size=11, bold=True, color=TEAL)
    r2 = p_lao.add_run(
        "ການພັດທະນາລະບົບຮູ້ຈຳພາສາມືລາວແບບເວລາຈິງ ດ້ວຍເຕັກນິກຈຸດສຳຄັນຂອງມື 3 ມິຕິ ແລະ ໂຄງຂ່າຍປະສາດທຽມ ຜ່ານ ONNX Runtime ໃນເວັບບຣາວເຊີ"
    )
    set_run_font(r2, size=11, bold=True)

    p_eng = doc.add_paragraph()
    p_eng.paragraph_format.space_after = Pt(8)
    p_eng.paragraph_format.line_spacing = 1.25
    r3 = p_eng.add_run("ພາສາອັງກິດ: ")
    set_run_font(r3, size=11, bold=True, color=TEAL)
    r4 = p_eng.add_run(
        "Development of a Real-Time Lao Sign Language Recognition and Interactive Practice System Using 3D Hand Landmarks and Neural Networks via ONNX Runtime Web"
    )
    set_run_font(r4, size=11, bold=True)

    add_heading_2(doc, "ລາຍຊື່ນັກສຶກສາຂຽນບົດ (Project Team)")
    add_styled_table(
        doc,
        ["ລ/ດ", "ລະຫັດນັກສຶກສາ", "ຊື່ ແລະ ນາມສະກຸນ", "ເບີໂທ"],
        [
            ["1", "[ໃສ່ລະຫັດນັກສຶກສາ 1]", "[ໃສ່ຊື່ ແລະ ນາມສະກຸນ 1]", "[020 XXXX XXXX]"],
            ["2", "[ໃສ່ລະຫັດນັກສຶກສາ 2]", "[ໃສ່ຊື່ ແລະ ນາມສະກຸນ 2]", "[020 XXXX XXXX]"],
        ],
        [0.55, 1.55, 2.75, 1.42],
    )
    add_p(doc, "ອາຈານສອນ: ຮສ.ປອ.ນ ລັດສະໝີ ຈິດຕະວົງ", size=11, bold=True, space_before=8, space_after=6)

    # =========================================================================
    # 1. SIGNIFICANCE OF THE PROBLEM
    # =========================================================================
    add_heading_1(doc, "1. ຄວາມສຳຄັນຂອງບັນຫາ (Significance of the Problem)")
    add_p(
        doc,
        "ພາສາມືລາວ (Lao Sign Language: LSL) ເປັນພາສາທາງສາຍຕາ ແລະ ທ່າທາງທີ່ມີຄວາມສຳຄັນຢ່າງຍິ່ງຕໍ່ການສື່ສານຂອງຊຸມຊົນຄົນຫູໜວກ ແລະ ຜູ້ພິການທາງການໄດ້ຍິນໃນ ສປປ ລາວ. ອີງຕາມຂໍ້ມູນການຄົ້ນຄວ້າດ້ານພາສາມືລາວ, ໃນປະເທດລາວມີຜູ້ພິການປະມານ 80,000 ຄົນ ເຊິ່ງສ່ວນໜຶ່ງທີ່ສຳຄັນໃຊ້ພາສາມືລາວເປັນສື່ກາງຫຼັກໃນການສື່ສານປະຈຳວັນ (Phanthavong et al., 2025). ຢ່າງໃດກໍຕາມ, ເມື່ອທຽບໃສ່ພາສາມືສາກົນເຊັ່ນ: ພາສາມືອາເມລິກາ (ASL), ພາສາມືລາວຍັງຂາດແຄນທັງຊຸດຂໍ້ມູນມາດຕະຖານ (Datasets), ສື່ການຮຽນຮູ້ແບບໂຕ້ຕອບ ແລະ ເຕັກໂນໂລຊີຊ່ວຍແປພາສາມືແບບອັດຕະໂນມັດ ຈຶ່ງສ້າງອຸປະສັກຕໍ່ການເຂົ້າເຖິງການສຶກສາ, ການບໍລິການສາທາລະນະສຸກ ແລະ ການສື່ສານກັບສັງຄົມທົ່ວໄປ.",
        first_line_indent=0.35,
        space_after=5,
    )
    add_p(
        doc,
        "ໃນປັດຈຸບັນ, ການຄົ້ນຄວ້າດ້ານການຮູ້ຈຳພາສາມືລາວດ້ວຍ Deep Learning ທີ່ຜ່ານມາມັກອີງໃສ່ການປະມວນຜົນພາບວິດີໂອ RGB ໂດຍກົງເຊັ່ນ: ສະຖາປັດຕະຍະກຳ CNN-LSTM (Phanthavong et al., 2025). ເຖິງແມ່ນຈະໄດ້ຄວາມແມ່ນຍຳສູງໃນຊຸດທົດສອບແບບຄວບຄຸມ, ແຕ່ແບບຈຳລອງທີ່ອີງໃສ່ພິກເຊວ RGB ໂດຍກົງຍັງພົບບັນຫາຫຼັກ 3 ປະການຄື: (1) ຊ່ອງຫວ່າງດ້ານການຂະຫຍາຍຜົນ (Generalization Gap) ເຊິ່ງແບບຈຳລອງມັກຈື່ຈຳສາກຫຼັງ, ແສງສະຫວ່າງ ຫຼື ຜູ້ສະແດງຄົນເດີມ; (2) ຂະໜາດແບບຈຳລອງໃຫຍ່ ແລະ ຕ້ອງການເຄື່ອງຄອມພິວເຕີທີ່ມີ GPU ຫຼື ເຊີເວີໃນການປະມວນຜົນ; ແລະ (3) ຍັງຂາດລະບົບຝຶກຫັດແບບໂຕ້ຕອບ (Interactive Practice) ທີ່ຊ່ວຍໃຫ້ຜູ້ຮຽນທົ່ວໄປສາມາດຝຶກເຮັດທ່າພາສາມືລາວຜ່ານກ້ອງ Webcam ໄດ້ທັນທີໂດຍບໍ່ຕ້ອງຕິດຕັ້ງໂປຣແກຣມທີ່ຊັບຊ້ອນ.",
        first_line_indent=0.35,
        space_after=5,
    )
    add_p(
        doc,
        "ດ້ວຍເຫດຜົນດັ່ງກ່າວ, ໂຄງການນີ້ຈຶ່ງສະເໜີການພັດທະນາລະບົບຮູ້ຈຳພາສາມືລາວແບບເວລາຈິງ ໂດຍໃຊ້ເຕັກນິກການສະກັດຈຸດສຳຄັນຂອງມື 3 ມິຕິ (21 3D Hand Landmarks) ຮ່ວມກັບຄຸນລັກສະນະແຝງຂອງທ່າມື (128-d Pose Embedding) ຈາກແບບຈຳລອງ MediaPipe ໃນຮູບແບບ ONNX (anira-project) ມາຝຶກສອນແບບຈຳລອງຈຳແນກພາສາມືລາວສະເພາະ (Custom MLP Classifier) ທີ່ບໍ່ຂຶ້ນກັບສາກຫຼັງ ແລະ ແສງສະຫວ່າງ, ແລ້ວນຳໄປໃຊ້ງານຈິງໃນເວັບບຣາວເຊີຜ່ານ ONNX Runtime Web ພ້ອມລະບົບເກັບຂໍ້ມູນ, ລະບົບຝຶກສອນທ່າມື (Sign Coach) ແລະ ເກມທົດສອບທັກສະ (Arcade Games).",
        first_line_indent=0.35,
        space_after=6,
    )

    # =========================================================================
    # 2. OBJECTIVES
    # =========================================================================
    add_heading_1(doc, "2. ຈຸດປະສົງຂອງການຄົ້ນຄ້ວາ (Objectives)")
    add_bullet(
        doc,
        "ເພື່ອເກັບກຳຂໍ້ມູນ (Data Collection): ",
        "ສ້າງເຄື່ອງມືເກັບກຳຂໍ້ມູນພາສາມືລາວຜ່ານກ້ອງ Webcam ແລະ ເກັບກຳຊຸດຂໍ້ມູນຈຸດສຳຄັນຂອງມື 3 ມິຕິ ແລະ Pose Embeddings ສຳລັບທ່າພາສາມືລາວພື້ນຖານ 14–20 ທ່າ (10 ພະຍັນຊະນະຫຼັກ ແລະ 4–10 ຄຳສັບປະຈຳວັນ) ຈາກຜູ້ສະແດງຫຼາຍຄົນ ຢູ່ຄະນະວິທະຍາສາດທຳມະຊາດ ມະຫາວິທະຍາໄລແຫ່ງຊາດ.",
    )
    add_bullet(
        doc,
        "ເພື່ອອອກແບບ ແລະ ສ້າງແບບຈຳລອງ (Model Design & Training): ",
        "ອອກແບບຂະບວນການສ້າງຄຸນລັກສະນະ 192 ມິຕິ (128-d Embedding + 63-d 3D World Landmarks + Handedness), ເພີ່ມຂໍ້ມູນແບບ 3 ມິຕິ (Landmark Augmentation), ຝຶກສອນ ແລະ ປຽບທຽບປະສິດທິພາບຂອງ 4 ແບບຈຳລອງ (MLP Neural Network, SVM-RBF, Random Forest ແລະ k-NN) ພ້ອມສົ່ງອອກແບບຈຳລອງໂຄງຂ່າຍປະສາດທຽມເປັນໄຟລ໌ ONNX ຂະໜາດນ້ອຍ (< 200 KB).",
    )
    add_bullet(
        doc,
        "ເພື່ອທົດລອງນຳໃຊ້ແບບຈຳລອງ (Model Deployment & Testing): ",
        "ນຳແບບຈຳລອງພາສາມືລາວ ONNX ໄປຕິດຕັ້ງ ແລະ ທົດລອງໃຊ້ງານຈິງແບບເວລາຈິງໃນເວັບແອັບພລິເຄຊັນ (Hand Gesture Studio ຜ່ານ GitHub Pages) ເຊິ່ງປະກອບມີໂໝດເກັບຂໍ້ມູນ, ໂໝດຝຶກສອນພາສາມື (Learn Signs), ໂໝດເກມທົດສອບ (Arcade Games) ແລະ ໂໝດກວດສອບ (Sandbox) ໂດຍຮອງຮັບການຂະຫຍາຍເປັນແອັບພລິເຄຊັນ Desktop ໃນອະນາຄົດ.",
    )

    # =========================================================================
    # 3. SCOPE OF RESEARCH
    # =========================================================================
    add_heading_1(doc, "3. ຂອບເຂດການຄົ້ນຄ້ວາ (Scope)")
    add_heading_2(doc, "3.1 ວິທີເກັບກຳຂໍ້ມູນ ແລະ ທີ່ມາຂອງຂໍ້ມູນ")
    add_bullet(
        doc,
        "ຂອບເຂດທ່າພາສາມືລາວ: ",
        "ຄອບຄຸມ 14–20 ທ່າພາສາມືລາວພື້ນຖານ ປະກອບດ້ວຍ 10 ພະຍັນຊະນະຫຼັກ (ກ, ຂ, ຄ, ງ, ຈ, ສ, ຍ, ດ, ຕ, ນ) ແລະ 4–10 ຄຳສັບພື້ນຖານປະຈຳວັນ (ເຊັ່ນ: ສະບາຍດີ, ຂອບໃຈ, ດີ, ຮັກ ແລະ ຄຳສັບເພີ່ມເຕີມ), ໂດຍລະບົບອອກແບບໃຫ້ສາມາດຂະຫຍາຍເພີ່ມໄດ້ຈົນຄົບພະຍັນຊະນະລາວ 27 ຕົວ.",
    )
    add_bullet(
        doc,
        "ທີ່ມາ ແລະ ວິທີການເກັບຂໍ້ມູນ: ",
        "ເກັບກຳຂໍ້ມູນໃໝ່ດ້ວຍຕົນເອງຜ່ານເຄື່ອງມື Browser LSL Dataset Collector ທີ່ພັດທະນາຂຶ້ນ ໂດຍບັນທຶກແບບ Burst (≥ 30 ເຟຣມ/ທ່າ/ຜູ້ສະແດງ) ຈາກອາສາສະໝັກນັກສຶກສາຫຼາຍຄົນ (≥ 3–5 Signers) ໃນສະພາບແສງ ແລະ ມຸມກ້ອງທີ່ແຕກຕ່າງກັນ ຢູ່ຄະນະວິທະຍາສາດທຳມະຊາດ ມຊ, ໂດຍບັນທຶກສະເພາະຄ່າພິກັດ 3 ມິຕິ ແລະ Embedding (ບໍ່ເກັບພາບໃບໜ້າ ເພື່ອຄວາມເປັນສ່ວນຕົວ).",
    )
    add_heading_2(doc, "3.2 ເຕັກນິກການວິເຄາະຂໍ້ມູນ ແລະ ສ້າງແບບຈຳລອງ")
    add_bullet(
        doc,
        "ການສະກັດຄຸນລັກສະນະ (Feature Extraction): ",
        "ໃຊ້ລະບົບຕ່ອງໂສ້ MediaPipe ONNX (hand_detector → hand_landmarks_detector → gesture_embedder) ຈາກ anira-project/mediapipe-gesture-recognizer ເພື່ອສະກັດເວັກເຕີ 192 ມິຕິ ປະກອບດ້ວຍ 128-d Pose Embedding + 63-d ຈຸດສຳຄັນ 3 ມິຕິທີ່ປັບມາດຕະຖານອີງໃສ່ຂໍ້ມື + 1-d Handedness.",
    )
    add_bullet(
        doc,
        "ການເພີ່ມຂໍ້ມູນ ແລະ ການປ້ອງກັນ Data Leakage: ",
        "ແບ່ງຊຸດຂໍ້ມູນ Train/Test (80/20) ແບບ Stratified ຫຼື Group-by-Signer ກ່ອນແລ້ວຈຶ່ງເຮັດ 3D Landmark Augmentation (ສະທ້ອນຊ້າຍ-ຂວາ, ໝຸນ 3 ມິຕິ ±12°, ປັບຂະໜາດ ±8% ແລະ ເພີ່ມ Gaussian Noise) ສະເພາະໃນຊຸດຝຶກສອນ.",
    )
    add_bullet(
        doc,
        "ການຝຶກສອນ, ປະເມີນຜົນ ແລະ ການນຳໃຊ້: ",
        "ປຽບທຽບ 4 ອັລກໍຣິທຶມ (MLP Neural Network 192→128→64→C, SVM-RBF, Random Forest, k-NN) ດ້ວຍ Stratified/Group K-Fold Cross-Validation ແລະ Hold-Out Test Set ວັດແທກດ້ວຍ Accuracy, Macro-Precision, Macro-Recall, Macro-F1, Confusion Matrix ແລະ ຄວາມໄວ (Latency ms/frame), ຈາກນັ້ນ Export ເປັນ ONNX Opset-13 ແລ້ວນຳໃຊ້ແບບ Client-Side ຜ່ານ ONNX Runtime Web.",
    )

    # =========================================================================
    # 4. EXPECTED OUTCOMES
    # =========================================================================
    add_heading_1(doc, "4. ປະໂຫຍດຄາດວ່າຈະໄດ້ (Expected Outcome of the Project)")
    add_p(doc, "ຫຼັງຈາກສຳເລັດໂຄງການນີ້ ຄາດວ່າຈະໄດ້ຮັບຜົນສຳເລັດທີ່ສອດຄ່ອງກັບຈຸດປະສົງທັງ 3 ຂໍ້ ດັ່ງນີ້:", space_after=4)
    add_bullet(
        doc,
        "ໄດ້ຊຸດຂໍ້ມູນພາສາມືລາວແບບ 3 ມິຕິ ແລະ ເຄື່ອງມືເກັບຂໍ້ມູນ: ",
        "ຊຸດຂໍ້ມູນມາດຕະຖານຮູບແບບ JSON ຂອງທ່າພາສາມືລາວ 14–20 ທ່າ ຈາກຫຼາຍຜູ້ສະແດງ ພ້ອມເຄື່ອງມື Browser LSL Collector ທີ່ສາມາດຂະຫຍາຍເພີ່ມທ່າໃໝ່ໄດ້ງ່າຍ.",
    )
    add_bullet(
        doc,
        "ໄດ້ແບບຈຳລອງຮູ້ຈຳພາສາມືລາວທີ່ມີປະສິດທິພາບສູງ ແລະ ຂະໜາດນ້ອຍ: ",
        "ແບບຈຳລອງ MLP ຮູບແບບ ONNX (lsl_classifier.onnx) ທີ່ມີຄວາມແມ່ນຍຳເປົ້າໝາຍ ≥ 90% ໃນຊຸດທົດສອບ, ທົນທານຕໍ່ການປ່ຽນສາກຫຼັງ/ແສງສະຫວ່າງ ແລະ ປະມວນຜົນໄວລະດັບເວລາຈິງ (< 1 ms ສຳລັບຂັ້ນຕອນຈຳແນກ), ພ້ອມຜົນການປຽບທຽບທາງວິຊາການລະຫວ່າງ 4 ແບບຈຳລອງ.",
    )
    add_bullet(
        doc,
        "ໄດ້ເວັບແອັບພລິເຄຊັນຮຽນຮູ້ ແລະ ທົດສອບພາສາມືລາວທີ່ໃຊ້ງານໄດ້ຈິງ: ",
        "ລະບົບ Hand Gesture Studio ທີ່ເປີດໃຊ້ງານໄດ້ທັນທີຜ່ານເວັບບຣາວເຊີ (ບໍ່ຕ້ອງຕິດຕັ້ງ, ບໍ່ສົ່ງພາບກ້ອງຂຶ້ນ Server) ປະກອບດ້ວຍລະບົບຝຶກສອນທ່າມືພ້ອມຄຳແນະນຳນິ້ວມືແບບເວລາຈິງ ແລະ ເກມທົດສອບຄວາມໄວ ທີ່ເປັນປະໂຫຍດຕໍ່ນັກສຶກສາ ແລະ ສັງຄົມລາວ.",
    )

    # =========================================================================
    # 5. LITERATURE REVIEW & RELATED WORKS
    # =========================================================================
    add_heading_1(doc, "5. ທົບທວນທິດສະດີ ແລະ ບົດຄົ້ນຄວ້າທີ່ກ່ຽວຂ້ອງ")

    add_heading_2(doc, "5.1 ທົບທວນທິດສະດີ (Theoretical Review)")
    add_bullet(
        doc,
        "ການປະມວນຜົນພາບ ແລະ ຄອມພິວເຕີວິຊັນ (OpenCV & Image Preprocessing): ",
        "OpenCV ເປັນໄລບຣາຣີມາດຕະຖານແບບ Open-source ສຳລັບວຽກງານຄອມພິວເຕີວິຊັນ ແລະ ການປະມວນຜົນພາບແບບເວລາຈິງ ເຊັ່ນ: ການອ່ານເຟຣມວິດີໂອ, ການແປງລະບົບສີ RGB/BGR, ການປັບຂະໜາດແບບ Letterbox ແລະ ການແປງພິກັດແບບ Affine Transformation (Bradski, 2000).",
    )
    add_bullet(
        doc,
        "MediaPipe Hand Tracking & Gesture Recognizer: ",
        "MediaPipe Hands ໃຊ້ສະຖາປັດຕະຍະກຳແບບ 2 ຂັ້ນຕອນ ຄື: ແບບຈຳລອງກວດຈັບຝ່າມື (BlazePalm SSD Detector ທີ່ມີ 2,016 Anchors) ແລະ ແບບຈຳລອງທຳນາຍຈຸດສຳຄັນຂອງມື 21 ຈຸດ ໃນພິກັດ 2.5D/3D ພ້ອມຄ່າ Handedness ແລະ ຄວາມໝັ້ນໃຈ (Zhang et al., 2020). ໃນຊຸດ MediaPipe Gesture Recognizer ຍັງມີ Gesture Embedder ທີ່ແປງຈຸດສຳຄັນຂອງມືເປັນເວັກເຕີ 128 ມິຕິ ເພື່ອໃຊ້ໃນການຈຳແນກທ່າທາງຢ່າງແມ່ນຍຳ.",
    )
    add_bullet(
        doc,
        "ANIRA & ONNX Runtime / ONNX Runtime Web: ",
        "ANIRA ເປັນສະຖາປັດຕະຍະກຳສຳລັບການປະມວນຜົນໂຄງຂ່າຍປະສາດທຽມແບບ Real-Time Safe (Schulz & Ackva, 2025) ເຊິ່ງໄດ້ແປງແບບຈຳລອງ MediaPipe Gesture Recognizer ເປັນມາດຕະຖານ ONNX (anira-project/mediapipe-gesture-recognizer). ONNX Runtime ຊ່ວຍໃຫ້ສາມາດປະມວນຜົນແບບຈຳລອງດຽວກັນໄດ້ທັງໃນ Python (CPU/GPU) ແລະ ໃນເວັບບຣາວເຊີຜ່ານ WebAssembly (WASM) / WebGPU ໂດຍບໍ່ຕ້ອງອີງໃສ່ Server (ONNX Runtime Developers, 2021).",
    )
    add_bullet(
        doc,
        "ໂຄງຂ່າຍປະສາດທຽມ (MLP) ແລະ ອັລກໍຣິທຶມ Machine Learning ປຽບທຽບ: ",
        "Multilayer Perceptron (MLP) ເປັນໂຄງຂ່າຍປະສາດທຽມແບບ Feedforward ທີ່ປະກອບດ້ວຍຊັ້ນ Input, ຊັ້ນ Hidden ທີ່ໃຊ້ຟັງຊັນກະຕຸ້ນ ReLU ແລະ ຊັ້ນ Output Softmax ຝຶກສອນດ້ວຍ Adam Optimizer (Goodfellow et al., 2016). ນອກຈາກນີ້ ໂຄງການຍັງນຳໃຊ້ Support Vector Machine (SVM-RBF), Random Forest ແລະ k-Nearest Neighbors (Cosine) ຈາກ scikit-learn ເປັນແບບຈຳລອງປຽບທຽບມາດຕະຖານ (Pedregosa et al., 2011).",
    )
    add_bullet(
        doc,
        "ເຕັກນິກການປະເມີນແບບຈຳລອງ (Model Evaluation Techniques): ",
        "ການປະເມີນປະສິດທິພາບຂອງແບບຈຳລອງຈຳແນກຫຼາຍກຸ່ມ (Multi-Class Classification) ໃຊ້ຕົວຊີ້ວັດມາດຕະຖານ ໄດ້ແກ່: Accuracy, Macro-Precision, Macro-Recall, Macro F1-Score ແລະ Confusion Matrix ເພື່ອວິເຄາະຄວາມຜິດພາດລະຫວ່າງທ່າມືທີ່ຄ້າຍຄືກັນ (Powers, 2011), ຮ່ວມກັບ K-Fold Cross-Validation ແລະ ການວັດແທກເວລາປະມວນຜົນ (Inference Latency ໃນໜ່ວຍ ms/frame).",
    )

    add_figure(
        doc,
        ARCH_IMG,
        "ຮູບທີ 1: ສະຖາປັດຕະຍະກຳລະບົບຮູ້ຈຳພາສາມືລາວແບບເວລາຈິງ ຜ່ານ ONNX Runtime Web",
        width_in=6.2,
    )

    add_heading_2(doc, "5.2 ບົດຄົ້ນຄວ້າທີ່ກ່ຽວຂ້ອງ (Related Works)")
    add_p(
        doc,
        "Phanthavong, Chidtavong, Vongpasith, & Phonekhamma (2025) ໄດ້ພັດທະນາລະບົບຮູ້ຈຳພາສາມືລາວ (LSL) ດ້ວຍ Deep Learning ຢູ່ພາກວິຊາວິທະຍາສາດຄອມພິວເຕີ ຄະນະວິທະຍາສາດທຳມະຊາດ ມະຫາວິທະຍາໄລແຫ່ງຊາດ ໂດຍສ້າງຊຸດຂໍ້ມູນວິດີໂອ 60 ທ່າ (180 ຄລິບ) ແລະ ປຽບທຽບ 4 ສະຖາປັດຕະຍະກຳ (CNN-LSTM, Hybrid-Attention, TD-CNN-Global Pool ແລະ 3DCNN-LSTM) ດ້ວຍ 5-Fold Group K-Fold Cross-Validation. ຜົນການທົດລອງພົບວ່າ CNN-LSTM ທີ່ໃຊ້ Transfer Learning ຈາກ MobileNetV2 ໄດ້ຄວາມແມ່ນຍຳສູງສຸດ 93.33% ໃນຊຸດ Hold-Out Test, ແຕ່ຜູ້ຄົ້ນຄວ້າໄດ້ຊີ້ໃຫ້ເຫັນຂໍ້ຈຳກັດສຳຄັນດ້ານ 'Generalization Gap' ເມື່ອທົດສອບກັບຜູ້ສະແດງ ແລະ ສະພາບແວດລ້ອມໃໝ່.",
        first_line_indent=0.35,
        space_after=5,
    )
    add_p(
        doc,
        "Sengthong & Nouanlaongsy (2025) ໄດ້ຄົ້ນຄວ້າລະບົບແປພາສາມືລາວສຳລັບຜູ້ພິການທາງການໄດ້ຍິນດ້ວຍເຕັກນິກ Deep Learning ຢູ່ຄະນະວິທະຍາສາດທຳມະຊາດ ມຊ ເຊິ່ງສະແດງໃຫ້ເຫັນເຖິງທ່າແຮງຂອງ AI ໃນການຊ່ວຍຫຼຸດຊ່ອງຫວ່າງການສື່ສານໃນສັງຄົມລາວ. ຂະນະດຽວກັນ, ການສຶກສາດ້ານການຮູ້ຈຳພາສາມືສາກົນດ້ວຍ MediaPipe Landmarks ຮ່ວມກັບ MLP/1D-CNN ແລະ Random Forest ໄດ້ພິສູດວ່າການໃຊ້ພິກັດຈຸດສຳຄັນ 21 ຈຸດແທນພາບ RGB ໂດຍກົງຊ່ວຍຫຼຸດຜົນກະທົບຈາກສາກຫຼັງ, ຫຼຸດຂະໜາດແບບຈຳລອງລົງຫຼາຍສິບເທົ່າ ແລະ ເຮັດວຽກແບບເວລາຈິງໄດ້ດ້ວຍກ້ອງ Webcam ທຳມະດາ (Zhang et al., 2020). ໂຄງການນີ້ຈຶ່ງຕໍ່ຍອດແນວຄິດດັ່ງກ່າວເຂົ້າກັບພາສາມືລາວ ພ້ອມນຳໃຊ້ ONNX Runtime Web ເພື່ອໃຫ້ໃຊ້ງານໄດ້ທັນທີໃນເວັບບຣາວເຊີ.",
        first_line_indent=0.35,
        space_after=6,
    )

    # =========================================================================
    # 6. RESEARCH METHODOLOGY (CRISP-ML)
    # =========================================================================
    add_heading_1(doc, "6. ວິທີດຳເນີນການຄົ້ນຄ້ວາ (Research Methodology)")
    add_p(
        doc,
        "ການດຳເນີນການຄົ້ນຄວ້າໃນໂຄງການນີ້ ອີງຕາມຂະບວນການມາດຕະຖານ CRISP-ML(Q) (Cross-Industry Standard Process for Machine Learning with Quality Assurance) ເຊິ່ງພັດທະນາຕໍ່ຍອດຈາກ CRISP-DM ໃຫ້ເໝາະສົມກັບໂຄງການ Machine Learning ໂດຍສະເພາະ (Studer et al., 2021) ປະກອບມີ 6 ໄລຍະຫຼັກ ດັ່ງສະແດງໃນຮູບທີ 2:",
        first_line_indent=0.35,
        space_after=4,
    )

    add_figure(
        doc,
        CRISP_IMG,
        "ຮູບທີ 2: ຂະບວນການດຳເນີນການຄົ້ນຄວ້າຕາມມາດຕະຖານ CRISP-ML (6 ໄລຍະ)",
        width_in=5.8,
    )

    phases_detail = [
        (
            "6.1 ໄລຍະກຳນົດບັນຫາ ແລະ ເປົ້າໝາຍ (Problem & Goal Definition)",
            "ວິເຄາະບັນຫາການສື່ສານພາສາມືລາວ ແລະ ຂໍ້ຈຳກັດຂອງແບບຈຳລອງພາບ RGB ທີ່ມີຢູ່, ກຳນົດຂອບເຂດທ່າພາສາມືລາວ 14–20 ທ່າ, ກຳນົດຕົວຊີ້ວັດຄວາມສຳເລັດ (ເປົ້າໝາຍ Test Accuracy ≥ 90%, Macro F1 ≥ 0.90, ຄວາມໄວແບບເວລາຈິງໃນເວັບບຣາວເຊີ) ແລະ ວາງແຜນສະຖາປັດຕະຍະກຳແບບ Client-Side ONNX.",
        ),
        (
            "6.2 ໄລຍະສຶກສາ ແລະ ເກັບກຳຂໍ້ມູນ (Data Understanding & Collection)",
            "ພັດທະນາ ແລະ ນຳໃຊ້ໂໝດ Collect LSL ໃນເວັບແອັບ Hand Gesture Studio ເພື່ອບັນທຶກຕົວຢ່າງທ່າພາສາມືລາວຜ່ານກ້ອງ Webcam ແບບ 30-frame burst ຈາກຜູ້ສະແດງຫຼາຍຄົນ (ລະບຸ Signer ID ຊັດເຈນ) ຢູ່ຄະນະວິທະຍາສາດທຳມະຊາດ ມຊ, ພ້ອມກວດສອບຄຸນນະພາບເບື້ອງຕົ້ນດ້ວຍ Live k-NN Preview ແລະ ສົ່ງອອກເປັນໄຟລ໌ JSON.",
        ),
        (
            "6.3 ໄລຍະກະກຽມ ແລະ ຈັດການຂໍ້ມູນ (Data Preparation & Management)",
            "ກວດສອບຄວາມສົມບູນຂອງຂໍ້ມູນ (ກັ່ນຕອງຄ່າ NaN/Infinity ຫຼື ຕົວຢ່າງທີ່ບໍ່ພົບມື), ສ້າງເວັກເຕີຄຸນລັກສະນະມາດຕະຖານ 192 ມິຕິ (128-d Embedding + 63-d 3D World Landmarks ທີ່ປັບຈຸດກຳເນີດຢູ່ຂໍ້ມື ແລະ ປັບຂະໜາດໃຫ້ເປັນໜຶ່ງໜ່ວຍ + 1-d Handedness), ແບ່ງ Train/Test ແບບ Stratified ຫຼື Group-by-Signer (80/20) ແລະ ເຮັດ 3D Landmark Augmentation (ສະທ້ອນຊ້າຍ-ຂວາ, ໝຸນ ±12°, ປັບຂະໜາດ ±8%, ເພີ່ມ Noise) ສະເພາະໃນຊຸດຝຶກສອນ.",
        ),
        (
            "6.4 ໄລຍະສ້າງ ແລະ ຝຶກສອນແບບຈຳລອງ (Model Building & Training)",
            "ຝຶກສອນ ແລະ ປັບແຕ່ງພາຣາມິເຕີ (Hyperparameter Tuning) ຂອງ 4 ແບບຈຳລອງຄື: (1) MLP Neural Network (192 → 128 → 64 → C ດ້ວຍ StandardScaler + ReLU + Adam + L2 Regularization), (2) SVM ດ້ວຍ RBF Kernel, (3) Random Forest (200 ຕົ້ນໄມ້) ແລະ (4) k-NN (Cosine Distance), ໂດຍໃຊ້ 5-Fold Cross-Validation ແບບບໍ່ມີ Data Leakage.",
        ),
        (
            "6.5 ໄລຍະປະເມີນຜົນແບບຈຳລອງ (Model Evaluation)",
            "ປະເມີນແບບຈຳລອງທັງ 4 ເທິງຊຸດ Hold-Out Test Set ທີ່ບໍ່ເຄີຍຜ່ານການຝຶກສອນ ດ້ວຍ Accuracy, Macro-Precision, Macro-Recall, Macro-F1, Confusion Matrix, Training Convergence Curve ແລະ Latency (ms/sample), ພ້ອມກວດສອບຄວາມຖືກຕ້ອງຂອງການແປງໄຟລ໌ ONNX (Numerical Parity Check ລະຫວ່າງ scikit-learn ກັບ ONNX Runtime ຕ້ອງຕ່ຳກວ່າ 1e-4).",
        ),
        (
            "6.6 ໄລຍະນຳໃຊ້ແບບຈຳລອງ (Model Deployment)",
            "ສົ່ງອອກແບບຈຳລອງ MLP ທີ່ດີທີ່ສຸດເປັນໄຟລ໌ lsl_classifier.onnx ແລະ metadata.json ໄປຕິດຕັ້ງໃນໂຟລເດີ docs/models/ ຂອງເວັບແອັບ Hand Gesture Studio ຜ່ານ GitHub Pages ເພື່ອໃຫ້ຜູ້ໃຊ້ທົດລອງໃຊ້ງານຈິງໄດ້ທັນທີຜ່ານເວັບບຣາວເຊີ (ທັງໂໝດ Learn Signs, Arcade Games ແລະ Sandbox), ລວມທັງຮອງຮັບການໃຊ້ງານຜ່ານ Python CLI (run.py) ເພື່ອຕໍ່ຍອດສູ່ Desktop App ໃນໄລຍະຕໍ່ໄປ.",
        ),
    ]
    for title, desc in phases_detail:
        add_heading_2(doc, title)
        add_p(doc, desc, first_line_indent=0.35, space_after=4)

    # =========================================================================
    # 7. STUDY SITE
    # =========================================================================
    add_heading_1(doc, "7. ສະຖານທີ່ສຶກສາ (Study Site)")
    add_p(
        doc,
        "ພາກວິຊາວິທະຍາສາດຄອມພິວເຕີ, ຄະນະວິທະຍາສາດທຳມະຊາດ, ມະຫາວິທະຍາໄລແຫ່ງຊາດ (Department of Computer Science, Faculty of Natural Sciences, National University of Laos, ວິທະຍາເຂດດົງໂດກ, ນະຄອນຫຼວງວຽງຈັນ) — ເປັນສະຖານທີ່ຫຼັກໃນການເກັບກຳຊຸດຂໍ້ມູນພາສາມືລາວຈາກອາສາສະໝັກນັກສຶກສາ, ການຝຶກສອນແບບຈຳລອງ ແລະ ການທົດສອບການນຳໃຊ້ລະບົບ.",
        first_line_indent=0.35,
        space_after=6,
    )

    # =========================================================================
    # 8. DURATION & GANTT CHART (16 WEEKS / 4 MONTHS)
    # =========================================================================
    add_heading_1(doc, "8. ໄລຍະປະຕິບັດ (Duration)")
    add_p(
        doc,
        "ໂຄງການນີ້ມີໄລຍະເວລາດຳເນີນການທັງໝົດ 16 ອາທິດ (4 ເດືອນ / 1 ພາກຮຽນ) ໂດຍແບ່ງກິດຈະກຳຕາມຂະບວນການ CRISP-ML ດັ່ງສະແດງໃນຕາຕະລາງທີ 1 ແລະ ແຜນວາດ Gantt Chart (ຮູບທີ 3):",
        first_line_indent=0.35,
        space_after=5,
    )
    add_styled_table(
        doc,
        ["ໄລຍະ", "ກິດຈະກຳຫຼັກ", "ໄລຍະເວລາ", "ຜົນຜະລິດ (Deliverables)"],
        [
            ["1", "ກຳນົດບັນຫາ, ທົບທວນທິດສະດີ & ຂຽນ Proposal", "ອາທິດ 1–2", "ບົດສະເໜີໂຄງການ (Proposal)"],
            ["2", "ອອກແບບລະບົບ & ເຄື່ອງມື Collect LSL ໃນເວັບ", "ອາທິດ 2–4", "Browser LSL Collector & Repo"],
            ["3", "ເກັບກຳຂໍ້ມູນພາສາມືລາວ (14–20 ທ່າ, ຫຼາຍຜູ້ສະແດງ)", "ອາທິດ 4–6", "ຊຸດຂໍ້ມູນດິບ (data/raw/*.json)"],
            ["4", "ກະກຽມຂໍ້ມູນ, ສະກັດ 192-d Features & Augmentation", "ອາທິດ 6–8", "Train/Test Split (dataset.npz)"],
            ["5", "ຝຶກສອນ & ປຽບທຽບ 4 ແບບຈຳລອງ (MLP/SVM/RF/kNN)", "ອາທິດ 8–10", "ຜົນການທົດລອງ CV & ແບບຈຳລອງ"],
            ["6", "ປະເມີນຜົນ (Confusion Matrix, F1) & Export ONNX", "ອາທິດ 10–11", "lsl_classifier.onnx & ກຣາຟປະເມີນ"],
            ["7", "Deploy ເທິງ GitHub Pages & ທົດສອບກັບຜູ້ໃຊ້ຈິງ", "ອາທິດ 12–14", "ເວັບແອັບ Hand Gesture Studio"],
            ["8", "ສະຫຼຸບຜົນ, ຂຽນບົດລາຍງານສະບັບສົມບູນ & ປ້ອງກັນບົດ", "ອາທິດ 14–16", "ບົດລາຍງານສົມບູນ & ສະໄລ້"],
        ],
        [0.48, 2.55, 1.05, 2.19],
    )
    add_figure(
        doc,
        GANTT_IMG,
        "ຮູບທີ 3: ແຜນດຳເນີນໂຄງການ 16 ອາທິດ / 4 ເດືອນ (Gantt Chart — ສາມາດນຳໄປປັບແຕ່ງເພີ່ມໃນ MS Visio ໄດ້)",
        width_in=6.25,
    )

    # =========================================================================
    # 9. DEVELOPMENT TOOLS (HARDWARE & SOFTWARE)
    # =========================================================================
    add_heading_1(doc, "9. ເຄື່ອງມືທີ່ນຳໃຊ້ໃນການພັດທະນາ (Development Tools)")
    add_styled_table(
        doc,
        ["ປະເພດ", "ເຄື່ອງມື / ສະເປັກ", "ໜ້າທີ່ນຳໃຊ້ໃນໂຄງການ"],
        [
            ["Hardware", "ຄອມພິວເຕີ Laptop/PC (CPU 4-Core+, RAM ≥ 8 GB)", "ພັດທະນາໂຄ້ດ, ຝຶກສອນແບບຈຳລອງ ແລະ ທົດສອບລະບົບ"],
            ["Hardware", "ກ້ອງ Webcam (720p / 1080p, 30 fps)", "ເກັບກຳຂໍ້ມູນທ່າພາສາມືລາວ ແລະ ທົດສອບແບບເວລາຈິງ"],
            ["Software", "Python 3.12, NumPy, scikit-learn, Matplotlib", "ກະກຽມຂໍ້ມູນ, Augmentation, ຝຶກສອນ 4 ແບບຈຳລອງ & ສ້າງກຣາຟ"],
            ["Software", "ONNX, ONNX Runtime & ONNX Runtime Web (WASM/WebGPU)", "ແປງ ແລະ ປະມວນຜົນແບບຈຳລອງ MediaPipe + Custom LSL ແບບເວລາຈິງ"],
            ["Software", "HTML5, CSS3, JavaScript (ES Modules), Canvas & Web Audio API", "ພັດທະນາເວັບແອັບ Collect LSL, Learn Signs, Arcade Games & Sandbox"],
            ["Software", "Git, GitHub, GitHub Pages, pytest, Playwright", "ຄວບຄຸມເວີຊັນ, ທົດສອບອັດຕະໂນມັດ ແລະ ເຜີຍແຜ່ເວັບແອັບ HTTPS"],
            ["Software", "Visual Studio Code, Microsoft Word, Microsoft Visio", "ຂຽນໂປຣແກຣມ, ຂຽນບົດລາຍງານ ແລະ ອອກແບບແຜນວາດ"],
        ],
        [0.95, 2.55, 2.77],
    )

    # =========================================================================
    # 10. REFERENCES
    # =========================================================================
    add_heading_1(doc, "10. ເອກະສານອ້າງອີງ (References)")
    references = [
        "Bradski, G. (2000). The OpenCV Library. Dr. Dobb's Journal of Software Tools, 25(11), 120–123.",
        "Goodfellow, I., Bengio, Y., & Courville, A. (2016). Deep Learning. MIT Press, Cambridge, MA.",
        "ONNX Runtime Developers. (2021). ONNX Runtime: Cross-Platform, High Performance ML Inferencing and Training Accelerator. URL: https://onnxruntime.ai/",
        "Pedregosa, F., Varoquaux, G., Gramfort, A., Michel, V., Thirion, B., Grisel, O., Blondel, M., Prettenhofer, P., Weiss, R., Dubourg, V., Vanderplas, J., Passos, A., Cournapeau, D., Brucher, M., Perrot, M., & Duchesnay, É. (2011). Scikit-learn: Machine Learning in Python. Journal of Machine Learning Research, 12, 2825–2830.",
        "Phanthavong, P., Chidtavong, L., Vongpasith, P., & Phonekhamma, C. (2025). Lao Sign Language Recognition Using Deep Learning. International Journal of Neural Networks and Deep Learning (IJNNDL), 2(2), 15–23. DOI: https://doi.org/10.34218/IJNNDL_02_02_002",
        "Powers, D. M. W. (2011). Evaluation: From Precision, Recall and F-Measure to ROC, Informedness, Markedness and Correlation. Journal of Machine Learning Technologies, 2(1), 37–63.",
        "Schulz, F., & Ackva, V. (2025). ANIRA: An Architecture for Neural Network Inference in Real-Time Audio Applications. arXiv preprint arXiv:2506.12665. URL: https://arxiv.org/abs/2506.12665",
        "Sengthong, A., & Nouanlaongsy, T. (2025). Lao Sign Language Translator for Hearing-Impaired using Deep Learning Technique. Department of Computer Science, Faculty of Natural Sciences, National University of Laos, Vientiane, Lao PDR.",
        "Studer, S., Bui, T. B., Drescher, C., Hanuschkin, A., Winkler, L., Peters, S., & Müller, K.-R. (2021). Towards CRISP-ML(Q): A Machine Learning Process Model with Quality Assurance Methodology. Machine Learning and Knowledge Extraction, 3(2), 392–413.",
        "Zhang, F., Bazarevsky, V., Vakunov, A., Tkachenka, A., Sung, G., Chang, C.-L., & Grundmann, M. (2020). MediaPipe Hands: On-device Real-time Hand Tracking. arXiv preprint arXiv:2006.10214. URL: https://arxiv.org/abs/2006.10214",
    ]
    for ref in references:
        p = doc.add_paragraph()
        p.paragraph_format.left_indent = Inches(0.35)
        p.paragraph_format.first_line_indent = Inches(-0.35)
        p.paragraph_format.space_before = Pt(1)
        p.paragraph_format.space_after = Pt(4)
        p.paragraph_format.line_spacing = 1.2
        r = p.add_run(ref)
        set_run_font(r, size=10.0, color=INK)

    # =========================================================================
    # OFFICIAL SIGNATURE BLOCK
    # =========================================================================
    sig_table = doc.add_table(rows=2, cols=3)
    sig_table.alignment = WD_TABLE_ALIGNMENT.CENTER
    # Borderless signature layout
    tblPr = sig_table._tbl.tblPr
    tblPr.append(
        parse_xml(
            f'<w:tblBorders {nsdecls("w")}>'
            '  <w:top w:val="none"/><w:left w:val="none"/><w:bottom w:val="none"/>'
            '  <w:right w:val="none"/><w:insideH w:val="none"/><w:insideV w:val="none"/>'
            "</w:tblBorders>"
        )
    )
    dates = ["ວັນທີ ……/……./………", "ວັນທີ ……/……./………", "ວັນທີ ……/……./………"]
    roles = ["ລາຍເຊັນຄະນະກຳມະການ", "ລາຍເຊັນອາຈານທີ່ປຶກສາ", "ລາຍເຊັນນັກສຶກສາ"]
    for i in range(3):
        c0 = sig_table.rows[0].cells[i]
        c0.width = Inches(2.09)
        p0 = c0.paragraphs[0]
        p0.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p0.paragraph_format.space_before = Pt(18)
        p0.paragraph_format.space_after = Pt(3)
        set_run_font(p0.add_run(dates[i]), size=10.5)

        c1 = sig_table.rows[1].cells[i]
        c1.width = Inches(2.09)
        p1 = c1.paragraphs[0]
        p1.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p1.paragraph_format.space_after = Pt(28)
        set_run_font(p1.add_run(roles[i]), size=10.5, bold=True)

    doc.save(str(OUT_DOCX))
    print(f"Generated proposal DOCX -> {OUT_DOCX} ({OUT_DOCX.stat().st_size / 1024:.1f} KB)")


if __name__ == "__main__":
    build_proposal_docx()
