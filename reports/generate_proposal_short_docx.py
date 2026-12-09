#!/usr/bin/env python3
"""Generate the concise (~3-5 lines per section) NUOL Project Design Proposal (.docx).

Outputs:
  - reports/Project_Design_Proposal_Short_Lao_Sign_Language.docx
"""

from __future__ import annotations

from pathlib import Path

import docx
from docx.enum.table import WD_ALIGN_VERTICAL, WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement, parse_xml
from docx.oxml.ns import nsdecls, qn
from docx.shared import Inches, Pt, RGBColor

from reports.generate_proposal_docx import (
    CRISP_IMG,
    GANTT_IMG,
    INK,
    LAO_FONT,
    MUTED,
    REPORTS_DIR,
    TEAL,
    add_page_number_footer,
    extract_emblem,
    generate_crisp_ml_diagram,
    generate_gantt_chart,
    set_cell_shading,
    set_run_font,
    set_table_borders,
)

OUT_SHORT_DOCX = REPORTS_DIR / "Project_Design_Proposal_Short_Lao_Sign_Language.docx"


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
    space_after: float = 3,
    first_line_indent: float = 0,
):
    p = doc.add_paragraph()
    p.alignment = align
    pf = p.paragraph_format
    pf.space_before = Pt(space_before)
    pf.space_after = Pt(space_after)
    pf.line_spacing = 1.18
    if first_line_indent:
        pf.first_line_indent = Inches(first_line_indent)
    r = p.add_run(text)
    set_run_font(r, size=size, bold=bold, italic=italic, color=color)
    return p


def add_h1(doc: docx.Document, text: str):
    p = add_p(doc, text, size=12.5, bold=True, color=TEAL, space_before=9, space_after=2.5)
    p.paragraph_format.keep_with_next = True
    return p


def add_h2(doc: docx.Document, text: str):
    p = add_p(doc, text, size=11.0, bold=True, color=INK, space_before=5, space_after=1.5)
    p.paragraph_format.keep_with_next = True
    return p


def add_item(doc: docx.Document, lead: str, body: str = "", *, bullet: str = "• "):
    p = doc.add_paragraph()
    pf = p.paragraph_format
    pf.left_indent = Inches(0.32)
    pf.first_line_indent = Inches(-0.16)
    pf.space_before = Pt(0.5)
    pf.space_after = Pt(2)
    pf.line_spacing = 1.16
    r0 = p.add_run(bullet)
    set_run_font(r0, size=10.5, bold=True, color=TEAL)
    r1 = p.add_run(lead)
    set_run_font(r1, size=10.5, bold=bool(body), color=INK)
    if body:
        r2 = p.add_run(body)
        set_run_font(r2, size=10.5, bold=False, color=INK)
    return p


def add_compact_table(doc: docx.Document, headers: list[str], rows: list[list[str]], col_widths: list[float]):
    table = doc.add_table(rows=1 + len(rows), cols=len(headers))
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    set_table_borders(table)
    for i, h in enumerate(headers):
        cell = table.rows[0].cells[i]
        cell.width = Inches(col_widths[i])
        cell.vertical_alignment = WD_ALIGN_VERTICAL.CENTER
        set_cell_shading(cell, "0F5E58")
        p = cell.paragraphs[0]
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER if i == 0 else WD_ALIGN_PARAGRAPH.LEFT
        p.paragraph_format.space_before = Pt(3)
        p.paragraph_format.space_after = Pt(3)
        set_run_font(p.add_run(h), size=10.0, bold=True, color=RGBColor(0xFF, 0xFF, 0xFF))

    for r_idx, row_data in enumerate(rows):
        fill = "F8FAFC" if r_idx % 2 == 1 else "FFFFFF"
        for c_idx, val in enumerate(row_data):
            cell = table.rows[r_idx + 1].cells[c_idx]
            cell.width = Inches(col_widths[c_idx])
            cell.vertical_alignment = WD_ALIGN_VERTICAL.CENTER
            set_cell_shading(cell, fill)
            p = cell.paragraphs[0]
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER if c_idx == 0 and len(val) <= 3 else WD_ALIGN_PARAGRAPH.LEFT
            p.paragraph_format.space_before = Pt(2.5)
            p.paragraph_format.space_after = Pt(2.5)
            set_run_font(p.add_run(val), size=10.0, bold=(c_idx == 0 and len(val) > 3), color=INK)
    return table


def add_compact_figure(doc: docx.Document, img_path: Path, caption: str, width_in: float):
    p_img = doc.add_paragraph()
    p_img.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_img.paragraph_format.space_before = Pt(4)
    p_img.paragraph_format.space_after = Pt(1.5)
    p_img.paragraph_format.keep_with_next = True
    p_img.add_run().add_picture(str(img_path), width=Inches(width_in))
    add_p(doc, caption, size=9.0, italic=True, color=MUTED, align=WD_ALIGN_PARAGRAPH.CENTER, space_after=5)


def build_short_proposal_docx():
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    emblem = extract_emblem()
    if not CRISP_IMG.is_file():
        generate_crisp_ml_diagram(CRISP_IMG)
    if not GANTT_IMG.is_file():
        generate_gantt_chart(GANTT_IMG)

    doc = docx.Document()
    sec = doc.sections[0]
    sec.page_width = Inches(8.27)
    sec.page_height = Inches(11.69)
    sec.left_margin = Inches(0.95)
    sec.right_margin = Inches(0.95)
    sec.top_margin = Inches(0.8)
    sec.bottom_margin = Inches(0.8)
    add_page_number_footer(sec)

    normal = doc.styles["Normal"]
    normal.font.name = LAO_FONT
    normal.font.size = Pt(10.5)

    # =========================================================================
    # HEADER
    # =========================================================================
    if emblem and emblem.is_file():
        p_e = doc.add_paragraph()
        p_e.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p_e.paragraph_format.space_after = Pt(1)
        p_e.add_run().add_picture(str(emblem), width=Inches(0.72))

    add_p(doc, "ສາທາລະນະລັດ ປະຊາທິປະໄຕ ປະຊາຊົນລາວ", size=11.5, bold=True, align=WD_ALIGN_PARAGRAPH.CENTER, space_after=0.5)
    add_p(doc, "ສັນຕິພາບ ເອກະລາດ ປະຊາທິປະໄຕ ເອກະພາບ ວັດທະນາຖາວອນ", size=10.5, bold=True, align=WD_ALIGN_PARAGRAPH.CENTER, space_after=6)

    add_p(doc, "ມະຫາວິທະຍາໄລແຫ່ງຊາດ  |  ຄະນະວິທະຍາສາດທຳມະຊາດ  |  ພາກວິຊາວິທະຍາສາດຄອມພິວເຕີ", size=10.5, bold=True, align=WD_ALIGN_PARAGRAPH.CENTER, space_after=6)
    add_p(doc, "ບົດລາຍງານວິຊາ Project Design — ສາຂາ ປັນຍາປະດິດ (AI)", size=13.5, bold=True, color=TEAL, align=WD_ALIGN_PARAGRAPH.CENTER, space_after=8)

    # =========================================================================
    # TITLE & TEAM
    # =========================================================================
    add_h1(doc, "ຊື່ບົດໂຄງການ (Title)")
    p_l = doc.add_paragraph()
    p_l.paragraph_format.space_after = Pt(2)
    set_run_font(p_l.add_run("ພາສາລາວ: "), size=10.5, bold=True, color=TEAL)
    set_run_font(
        p_l.add_run("ການພັດທະນາລະບົບຮູ້ຈຳພາສາມືລາວແບບເວລາຈິງ ດ້ວຍຈຸດສຳຄັນຂອງມື 3 ມິຕິ ແລະ ໂຄງຂ່າຍປະສາດທຽມ ຜ່ານ ONNX Runtime ໃນເວັບບຣາວເຊີ"),
        size=10.5,
        bold=True,
    )
    p_en = doc.add_paragraph()
    p_en.paragraph_format.space_after = Pt(6)
    set_run_font(p_en.add_run("ພາສາອັງກິດ: "), size=10.5, bold=True, color=TEAL)
    set_run_font(
        p_en.add_run("Real-Time Lao Sign Language Recognition and Practice System Using 3D Hand Landmarks and Neural Networks via ONNX Runtime Web"),
        size=10.5,
        bold=True,
    )

    add_h2(doc, "ລາຍຊື່ນັກສຶກສາຂຽນບົດ (Project Team)")
    add_compact_table(
        doc,
        ["ລ/ດ", "ລະຫັດນັກສຶກສາ", "ຊື່ ແລະ ນາມສະກຸນ", "ເບີໂທ"],
        [
            ["1", "[ໃສ່ລະຫັດ 1]", "[ໃສ່ຊື່ ແລະ ນາມສະກຸນ 1]", "[020 XXXX XXXX]"],
            ["2", "[ໃສ່ລະຫັດ 2]", "[ໃສ່ຊື່ ແລະ ນາມສະກຸນ 2]", "[020 XXXX XXXX]"],
        ],
        [0.5, 1.5, 2.9, 1.47],
    )
    add_p(doc, "ອາຈານສອນ: ຮສ.ປອ.ນ ລັດສະໝີ ຈິດຕະວົງ", size=10.5, bold=True, space_before=5, space_after=4)

    # =========================================================================
    # 1. SIGNIFICANCE (~4 lines)
    # =========================================================================
    add_h1(doc, "1. ຄວາມສຳຄັນຂອງບັນຫາ")
    add_p(
        doc,
        "ພາສາມືລາວ (LSL) ເປັນສື່ກາງຫຼັກຂອງຜູ້ພິການທາງການໄດ້ຍິນໃນ ສປປ ລາວ, ແຕ່ຍັງຂາດແຄນຊຸດຂໍ້ມູນ ແລະ ເຄື່ອງມືຊ່ວຍຮຽນຮູ້-ແປພາສາອັດຕະໂນມັດ (Phanthavong et al., 2025). ແບບຈຳລອງ Deep Learning ທີ່ໃຊ້ພາບ RGB ໂດຍກົງມັກມີບັນຫາ Generalization Gap ເມື່ອປ່ຽນສາກຫຼັງ ຫຼື ຜູ້ສະແດງໃໝ່ ແລະ ຕ້ອງການເຄື່ອງຄອມພິວເຕີສະເປັກສູງ. ດັ່ງນັ້ນ, ໂຄງການນີ້ຈຶ່ງນຳໃຊ້ຈຸດສຳຄັນຂອງມື 3 ມິຕິ (21 3D Landmarks) ຮ່ວມກັບ Pose Embedding 128 ມິຕິ ຈາກ MediaPipe ONNX ມາຝຶກສອນແບບຈຳລອງພາສາມືລາວຂະໜາດນ້ອຍ ທີ່ທົນທານຕໍ່ສາກຫຼັງ ແລະ ໃຊ້ງານໄດ້ແບບເວລາຈິງໃນເວັບບຣາວເຊີ.",
        size=10.5,
        first_line_indent=0.3,
        space_after=4,
    )

    # =========================================================================
    # 2. OBJECTIVES (3 crisp lines)
    # =========================================================================
    add_h1(doc, "2. ຈຸດປະສົງຂອງການຄົ້ນຄ້ວາ (Objectives)")
    add_item(doc, "ເພື່ອເກັບກຳຂໍ້ມູນ: ", "ເກັບກຳຊຸດຂໍ້ມູນຈຸດສຳຄັນຂອງມື 3 ມິຕິ ແລະ Embedding ສຳລັບທ່າພາສາມືລາວພື້ນຖານ 14–20 ທ່າ ຈາກຜູ້ສະແດງຫຼາຍຄົນ ຜ່ານກ້ອງ Webcam.", bullet="1. ")
    add_item(doc, "ເພື່ອອອກແບບ ແລະ ສ້າງແບບຈຳລອງ: ", "ສ້າງຄຸນລັກສະນະ 192 ມິຕິ, ຝຶກສອນ ແລະ ປຽບທຽບ 4 ແບບຈຳລອງ (MLP, SVM-RBF, Random Forest, k-NN) ແລ້ວ Export ແບບຈຳລອງ MLP ເປັນໄຟລ໌ ONNX.", bullet="2. ")
    add_item(doc, "ເພື່ອທົດລອງນຳໃຊ້ແບບຈຳລອງ: ", "ນຳແບບຈຳລອງ ONNX ໄປໃຊ້ງານຈິງໃນເວັບແອັບ (Hand Gesture Studio: ໂໝດເກັບຂໍ້ມູນ, ໂໝດຝຶກສອນພາສາມື ແລະ ເກມ Arcade) ໂດຍບໍ່ຕ້ອງຕິດຕັ້ງ.", bullet="3. ")

    # =========================================================================
    # 3. SCOPE (~4 lines)
    # =========================================================================
    add_h1(doc, "3. ຂອບເຂດການຄົ້ນຄ້ວາ (Scope)")
    add_item(doc, "ວິທີເກັບກຳ ແລະ ທີ່ມາຂອງຂໍ້ມູນ: ", "ເກັບຂໍ້ມູນໃໝ່ 14–20 ທ່າພາສາມືລາວ (10 ພະຍັນຊະນະ ກ–ນ + 4–10 ຄຳສັບປະຈຳວັນ ເຊັ່ນ: ສະບາຍດີ, ຂອບໃຈ, ດີ, ຮັກ; ສາມາດຂະຫຍາຍເປັນ 27 ຕົວ) ຈຳນວນ ≥ 30 ເຟຣມ/ທ່າ/ຜູ້ສະແດງ ຈາກອາສາສະໝັກ 3–5 ຄົນ ຢູ່ ຄວທ ມຊ ຜ່ານເຄື່ອງມື Browser LSL Collector.")
    add_item(doc, "ເຕັກນິກການວິເຄາະ ແລະ ສ້າງແບບຈຳລອງ: ", "ສະກັດຄຸນລັກສະນະ 192 ມິຕິດ້ວຍ MediaPipe ONNX (anira-project), ແບ່ງ Train/Test 80/20 ພ້ອມ 3D Landmark Augmentation ສະເພາະຊຸດຝຶກສອນ, ປຽບທຽບ 4 ແບບຈຳລອງດ້ວຍ K-Fold CV ແລ້ວວັດຜົນດ້ວຍ Accuracy, Precision, Recall, F1-Score, Confusion Matrix ແລະ Latency.")

    # =========================================================================
    # 4. EXPECTED OUTCOMES (3 crisp lines matching objectives)
    # =========================================================================
    add_h1(doc, "4. ປະໂຫຍດຄາດວ່າຈະໄດ້ (Expected Outcomes)")
    add_item(doc, "ຊຸດຂໍ້ມູນພາສາມືລາວ 3 ມິຕິ (14–20 ທ່າ): ", "ໄດ້ຊຸດຂໍ້ມູນ JSON ມາດຕະຖານຈາກຫຼາຍຜູ້ສະແດງ ພ້ອມເຄື່ອງມືເກັບຂໍ້ມູນທີ່ເພີ່ມທ່າໃໝ່ໄດ້ງ່າຍ.", bullet="1. ")
    add_item(doc, "ແບບຈຳລອງ LSL ONNX ປະສິດທິພາບສູງ: ", "ໄດ້ແບບຈຳລອງ MLP ONNX ຂະໜາດນ້ອຍ (< 200 KB) ຄວາມແມ່ນຍຳເປົ້າໝາຍ ≥ 90%, ທົນທານຕໍ່ສາກຫຼັງ ພ້ອມຜົນປຽບທຽບ 4 ອັລກໍຣິທຶມ.", bullet="2. ")
    add_item(doc, "ເວັບແອັບຮຽນຮູ້ພາສາມືລາວແບບເວລາຈິງ: ", "ໄດ້ລະບົບຝຶກສອນທ່າມື ແລະ ເກມທົດສອບເທິງ GitHub Pages ທີ່ເຮັດວຽກໃນບຣາວເຊີທັນທີ ແລະ ຕໍ່ຍອດເປັນ Desktop App ໄດ້.", bullet="3. ")

    # =========================================================================
    # 5. LITERATURE REVIEW & RELATED WORKS (concise 2–3 lines each)
    # =========================================================================
    add_h1(doc, "5. ທົບທວນທິດສະດີ ແລະ ບົດຄົ້ນຄວ້າທີ່ກ່ຽວຂ້ອງ")
    add_h2(doc, "5.1 ທົບທວນທິດສະດີ")
    add_item(doc, "OpenCV & ການປະມວນຜົນພາບ: ", "ໄລບຣາຣີຄອມພິວເຕີວິຊັນສຳລັບອ່ານວິດີໂອ, ແປງສີ RGB, Letterbox ແລະ Affine Transform (Bradski, 2000).")
    add_item(doc, "MediaPipe Hands & Gesture Embedder: ", "ກວດຈັບຝ່າມື (2,016 SSD Anchors) ແລະ ທຳນາຍຈຸດສຳຄັນມື 21 ຈຸດ 3 ມິຕິ ພ້ອມ Pose Embedding 128 ມິຕິ (Zhang et al., 2020).")
    add_item(doc, "ANIRA & ONNX Runtime Web: ", "ສະຖາປັດຕະຍະກຳປະມວນຜົນແບບເວລາຈິງ (Schulz & Ackva, 2025) ທີ່ແລ່ນໄຟລ໌ ONNX ໄດ້ໂດຍກົງໃນບຣາວເຊີຜ່ານ WASM/WebGPU (ONNX Runtime Developers, 2021).")
    add_item(doc, "MLP & ແບບຈຳລອງປຽບທຽບ: ", "ໂຄງຂ່າຍປະສາດທຽມ MLP (ReLU + Adam) (Goodfellow et al., 2016) ປຽບທຽບກັບ SVM-RBF, Random Forest ແລະ k-NN ຈາກ scikit-learn (Pedregosa et al., 2011).")
    add_item(doc, "ເຕັກນິກການປະເມີນ Model: ", "ໃຊ້ Accuracy, Macro-Precision, Macro-Recall, Macro-F1, Confusion Matrix (Powers, 2011) ຮ່ວມກັບ K-Fold CV ແລະ Inference Latency (ms).")

    add_h2(doc, "5.2 ບົດຄົ້ນຄວ້າທີ່ກ່ຽວຂ້ອງ")
    add_p(
        doc,
        "Phanthavong et al. (2025) ໄດ້ພັດທະນາລະບົບຮູ້ຈຳພາສາມືລາວ 60 ທ່າດ້ວຍ MobileNetV2 + CNN-LSTM ຢູ່ ມຊ ໄດ້ຄວາມແມ່ນຍຳ 93.33% ແຕ່ພົບບັນຫາ Generalization Gap ກັບຜູ້ສະແດງ ແລະ ສາກຫຼັງໃໝ່; ຂະນະທີ່ Sengthong & Nouanlaongsy (2025) ໄດ້ສຶກສາລະບົບແປພາສາມືລາວດ້ວຍ Deep Learning. ໂຄງການນີ້ຈຶ່ງຕໍ່ຍອດໂດຍໃຊ້ພິກັດ 3 ມິຕິແທນພາບ RGB ເພື່ອຫຼຸດການເພິ່ງພາສາກຫຼັງ ແລະ ໃຊ້ງານໄດ້ທັນທີໃນບຣາວເຊີ.",
        size=10.5,
        first_line_indent=0.3,
        space_after=4,
    )

    # =========================================================================
    # 6. METHODOLOGY — CRISP-ML (compact diagram + 2 lines per phase)
    # =========================================================================
    add_h1(doc, "6. ວິທີດຳເນີນການຄົ້ນຄ້ວາ (Research Methodology — CRISP-ML)")
    add_p(
        doc,
        "ອີງຕາມຂະບວນການມາດຕະຖານ CRISP-ML(Q) 6 ໄລຍະ (Studer et al., 2021) ດັ່ງຮູບທີ 1:",
        size=10.5,
        first_line_indent=0.3,
        space_after=2,
    )
    add_compact_figure(doc, CRISP_IMG, "ຮູບທີ 1: ຂະບວນການພັດທະນາແບບຈຳລອງຕາມມາດຕະຖານ CRISP-ML", width_in=4.9)

    add_item(doc, "ໄລຍະກຳນົດບັນຫາ ແລະ ເປົ້າໝາຍ: ", "ກຳນົດທ່າພາສາມືລາວ 14–20 ທ່າ, ເປົ້າໝາຍ Test Accuracy ≥ 90% ແລະ ການແລ່ນແບບເວລາຈິງໃນບຣາວເຊີ.", bullet="1) ")
    add_item(doc, "ໄລຍະສຶກສາ ແລະ ເກັບກຳຂໍ້ມູນ: ", "ບັນທຶກຕົວຢ່າງ 30-frame burst ຜ່ານໂໝດ Collect LSL ຈາກຫຼາຍຜູ້ສະແດງ (ລະບຸ Signer ID) ແລ້ວ Export ເປັນ JSON.", bullet="2) ")
    add_item(doc, "ໄລຍະກະກຽມ ແລະ ຈັດການຂໍ້ມູນ: ", "ກັ່ນຕອງຂໍ້ມູນຜິດພາດ, ສ້າງເວັກເຕີ 192 ມິຕິ, ແບ່ງ Train/Test 80/20 ແລະ ເຮັດ 3D Augmentation ສະເພາະຊຸດຝຶກສອນ.", bullet="3) ")
    add_item(doc, "ໄລຍະສ້າງ ແລະ ຝຶກສອນແບບຈຳລອງ: ", "ຝຶກສອນ MLP (192→128→64→C), SVM-RBF, Random Forest ແລະ k-NN ດ້ວຍ 5-Fold Cross-Validation.", bullet="4) ")
    add_item(doc, "ໄລຍະປະເມີນຜົນແບບຈຳລອງ: ", "ປະເມີນ Hold-Out Test ດ້ວຍ Accuracy, Precision, Recall, F1, Confusion Matrix, Latency ແລະ ONNX Parity Check (< 1e-4).", bullet="5) ")
    add_item(doc, "ໄລຍະນຳໃຊ້ແບບຈຳລອງ: ", "Export ແບບຈຳລອງ MLP ເປັນ lsl_classifier.onnx ຕິດຕັ້ງເທິງ GitHub Pages (Learn Coach, Arcade, Sandbox) ແລະ Python CLI.", bullet="6) ")

    # =========================================================================
    # 7. STUDY SITE (2 lines)
    # =========================================================================
    add_h1(doc, "7. ສະຖານທີ່ສຶກສາ (Study Site)")
    add_p(
        doc,
        "ພາກວິຊາວິທະຍາສາດຄອມພິວເຕີ, ຄະນະວິທະຍາສາດທຳມະຊາດ, ມະຫາວິທະຍາໄລແຫ່ງຊາດ (ວິທະຍາເຂດດົງໂດກ, ນະຄອນຫຼວງວຽງຈັນ) ສຳລັບການເກັບກຳຂໍ້ມູນຈາກອາສາສະໝັກນັກສຶກສາ ແລະ ການທົດສອບລະບົບ.",
        size=10.5,
        first_line_indent=0.3,
        space_after=4,
    )

    # =========================================================================
    # 8. DURATION & GANTT CHART (compact)
    # =========================================================================
    add_h1(doc, "8. ໄລຍະປະຕິບັດ (Duration)")
    add_p(
        doc,
        "ໄລຍະເວລາດຳເນີນໂຄງການທັງໝົດ 16 ອາທິດ (4 ເດືອນ / 1 ພາກຮຽນ) ຕາມແຜນວາດ Gantt Chart ໃນຮູບທີ 2:",
        size=10.5,
        first_line_indent=0.3,
        space_after=2,
    )
    add_compact_figure(doc, GANTT_IMG, "ຮູບທີ 2: ແຜນດຳເນີນໂຄງການ 16 ອາທິດ / 4 ເດືອນ (Gantt Chart)", width_in=5.6)

    # =========================================================================
    # 9. DEVELOPMENT TOOLS (compact 2-row table)
    # =========================================================================
    add_h1(doc, "9. ເຄື່ອງມືທີ່ນຳໃຊ້ໃນການພັດທະນາ (Development Tools)")
    add_compact_table(
        doc,
        ["ປະເພດ", "ເຄື່ອງມືທີ່ນຳໃຊ້"],
        [
            ["Hardware", "ຄອມພິວເຕີ Laptop/PC (CPU ≥ 4-Core, RAM ≥ 8 GB) ແລະ ກ້ອງ Webcam (720p/1080p)"],
            ["Software", "Python 3.12, NumPy, scikit-learn, Matplotlib, ONNX, ONNX Runtime & ONNX Runtime Web, HTML5/CSS3/JS, Git/GitHub Pages, VS Code, MS Word & MS Visio"],
        ],
        [1.15, 5.22],
    )

    # =========================================================================
    # 10. REFERENCES (compact)
    # =========================================================================
    add_h1(doc, "10. ເອກະສານອ້າງອີງ (References)")
    refs = [
        "Bradski, G. (2000). The OpenCV Library. Dr. Dobb's Journal of Software Tools, 25(11), 120–123.",
        "Goodfellow, I., Bengio, Y., & Courville, A. (2016). Deep Learning. MIT Press, Cambridge, MA.",
        "ONNX Runtime Developers. (2021). ONNX Runtime: Cross-Platform ML Inferencing Accelerator. URL: https://onnxruntime.ai/",
        "Pedregosa, F. et al. (2011). Scikit-learn: Machine Learning in Python. Journal of Machine Learning Research, 12, 2825–2830.",
        "Phanthavong, P., Chidtavong, L., Vongpasith, P., & Phonekhamma, C. (2025). Lao Sign Language Recognition Using Deep Learning. IJNNDL, 2(2), 15–23. DOI: https://doi.org/10.34218/IJNNDL_02_02_002",
        "Powers, D. M. W. (2011). Evaluation: From Precision, Recall and F-Measure to ROC, Informedness, Markedness and Correlation. JMLT, 2(1), 37–63.",
        "Schulz, F., & Ackva, V. (2025). ANIRA: An Architecture for Neural Network Inference in Real-Time Audio Applications. arXiv:2506.12665.",
        "Sengthong, A., & Nouanlaongsy, T. (2025). Lao Sign Language Translator for Hearing-Impaired using Deep Learning Technique. Dept. of Computer Science, FNS, NUOL.",
        "Studer, S. et al. (2021). Towards CRISP-ML(Q): A Machine Learning Process Model with Quality Assurance Methodology. Machine Learning and Knowledge Extraction, 3(2), 392–413.",
        "Zhang, F. et al. (2020). MediaPipe Hands: On-device Real-time Hand Tracking. arXiv:2006.10214.",
    ]
    for ref in refs:
        p = doc.add_paragraph()
        p.paragraph_format.left_indent = Inches(0.3)
        p.paragraph_format.first_line_indent = Inches(-0.3)
        p.paragraph_format.space_before = Pt(0.5)
        p.paragraph_format.space_after = Pt(2.5)
        p.paragraph_format.line_spacing = 1.12
        set_run_font(p.add_run(ref), size=9.5, color=INK)

    # =========================================================================
    # SIGNATURE BLOCK
    # =========================================================================
    sig = doc.add_table(rows=2, cols=3)
    sig.alignment = WD_TABLE_ALIGNMENT.CENTER
    sig._tbl.tblPr.append(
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
        c0 = sig.rows[0].cells[i]
        c0.width = Inches(2.12)
        p0 = c0.paragraphs[0]
        p0.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p0.paragraph_format.space_before = Pt(14)
        p0.paragraph_format.space_after = Pt(2)
        set_run_font(p0.add_run(dates[i]), size=10.0)

        c1 = sig.rows[1].cells[i]
        c1.width = Inches(2.12)
        p1 = c1.paragraphs[0]
        p1.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p1.paragraph_format.space_after = Pt(22)
        set_run_font(p1.add_run(roles[i]), size=10.0, bold=True)

    doc.save(str(OUT_SHORT_DOCX))
    print(f"Generated short proposal DOCX -> {OUT_SHORT_DOCX} ({OUT_SHORT_DOCX.stat().st_size / 1024:.1f} KB)")


if __name__ == "__main__":
    build_short_proposal_docx()
