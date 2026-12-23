#!/usr/bin/env python3
"""Generate a clean, visual-first, keyword-only 16:9 PowerPoint deck (.pptx) for CardioVision.

Follows the clean white-canvas + big visuals + minimal keywords + bottom dark takeaway banner
format (12 main slides + 2 Q&A backup slides).
Uses pure Python stdlib (zipfile + valid ECMA-376 OpenXML PresentationML).

Outputs:
    /home/ayu/bootcamp/reports/CardioVision_Presentation.pptx
"""

from __future__ import annotations

import base64
import re
import struct
import xml.etree.ElementTree as ET
import zipfile
from pathlib import Path
from typing import Dict, List, Optional, Tuple
from xml.sax.saxutils import escape

ROOT = Path("/home/ayu/bootcamp")
REPORT_DIR = ROOT / "reports"
OUT_PPTX = REPORT_DIR / "CardioVision_Presentation.pptx"

EMU_PER_INCH = 914400
SLIDE_W = int(13.333333 * EMU_PER_INCH)  # 12192000 (16:9 widescreen)
SLIDE_H = int(7.5 * EMU_PER_INCH)        # 6858000

FONT_MAIN = "Malgun Gothic"

# Professor-Template Clean Palette (White Canvas + Slate Banner + Gold Accent + Clean Blues)
C_WHITE = "FFFFFF"
C_BLACK = "111827"
C_TEXT = "1E293B"
C_MUTED = "64748B"
C_BANNER = "3F5165"      # Signature bottom takeaway bar
C_GOLD = "FFC000"        # Signature takeaway highlight
C_BLUE = "2563EB"
C_BLUE_MID = "4E89C8"    # Clean template blue (TO-BE upper)
C_BLUE_SKY = "0EA5E9"    # Clean sky blue (TO-BE lower)
C_BLUE_SOFT = "EFF6FF"
C_BLUE_BDR = "93C5FD"
C_GRAY_BOX = "E5E7EB"    # AS-IS neutral gray
C_GRAY_LIGHT = "F8FAFC"
C_BORDER = "CBD5E1"
C_LINE = "E2E8F0"
C_GREEN = "059669"
C_GREEN_SOFT = "ECFDF5"
C_AMBER = "D97706"
C_AMBER_SOFT = "FFFBEB"
C_RED = "DC2626"
C_RED_SOFT = "FEF2F2"


def emu(inches: float) -> int:
    return int(round(inches * EMU_PER_INCH))


def get_image_dim(data: bytes) -> Tuple[str, int, int]:
    if data[:8] == b"\x89PNG\r\n\x1a\n":
        w, h = struct.unpack(">II", data[16:24])
        return "png", w, h
    if data[:2] == b"\xff\xd8":
        i = 2
        while i < len(data):
            while i < len(data) and data[i] == 0xFF:
                i += 1
            if i >= len(data):
                break
            marker = data[i]
            i += 1
            if marker in (0xC0, 0xC1, 0xC2):
                h, w = struct.unpack(">HH", data[i + 3 : i + 7])
                return "jpeg", w, h
            seg_len = struct.unpack(">H", data[i : i + 2])[0]
            i += seg_len
    return "png", 1000, 600


def fit_box(img_w: int, img_h: int, x: float, y: float, max_w: float, max_h: float) -> Tuple[float, float, float, float]:
    if img_w <= 0 or img_h <= 0:
        return x, y, max_w, max_h
    ratio = img_w / float(img_h)
    box_ratio = max_w / float(max_h)
    if ratio >= box_ratio:
        w = max_w
        h = w / ratio
    else:
        h = max_h
        w = h * ratio
    return x + (max_w - w) / 2.0, y + (max_h - h) / 2.0, w, h


def load_real_images() -> Dict[str, bytes]:
    imgs: Dict[str, bytes] = {}
    html_p = REPORT_DIR / "CardioVision_AI_Master_Report.html"
    if html_p.exists():
        html = html_p.read_text(encoding="utf-8", errors="ignore")
        matches = re.findall(r"data:(image/(?:png|jpeg|jpg));base64,([A-Za-z0-9+/=]+)", html)
        if len(matches) >= 7:
            imgs["contour"] = base64.b64decode(matches[2][1])
            imgs["triptych"] = base64.b64decode(matches[3][1])
            imgs["webapp"] = base64.b64decode(matches[6][1])

    worst_dir = ROOT / "eval_outputs/worst_cases_nnunet"
    for key, fname in [
        ("worst1", "rank01_CAMUS_patient0360_2CH_ES_dice0.752.png"),
        ("worst2", "rank02_CAMUS_patient0096_4CH_ES_dice0.761.png"),
        ("worst3", "rank03_CAMUS_patient0291_4CH_ES_dice0.820.png"),
    ]:
        p = worst_dir / fname
        if p.exists():
            imgs[key] = p.read_bytes()
    return imgs


class Slide:
    def __init__(self, num: int, total_main: int, is_backup: bool = False) -> None:
        self.num = num
        self.total_main = total_main
        self.is_backup = is_backup
        self.shapes: List[str] = []
        self.rels: List[Tuple[str, str, str]] = []
        self._next_id = 2
        self._next_rid = 2

    def _id(self) -> int:
        v = self._next_id
        self._next_id += 1
        return v

    def _rpr(self, size_pt: float, color: str = C_TEXT, bold: bool = False, italic: bool = False) -> str:
        sz = int(round(size_pt * 100))
        b = ' b="1"' if bold else ""
        it = ' i="1"' if italic else ""
        return (
            f'<a:rPr lang="ko-KR" altLang="en-US" sz="{sz}"{b}{it} dirty="0">'
            f'<a:solidFill><a:srgbClr val="{color}"/></a:solidFill>'
            f'<a:latin typeface="{FONT_MAIN}"/><a:ea typeface="{FONT_MAIN}"/><a:cs typeface="{FONT_MAIN}"/>'
            f"</a:rPr>"
        )

    def _p_xml(
        self,
        runs: List[Tuple[str, float, str, bool]],
        align: str = "l",
        space_after: int = 4,
        line_pct: int = 120,
    ) -> str:
        r_xml = "".join(
            f"<a:r>{self._rpr(sz, col, b)}<a:t>{escape(txt)}</a:t></a:r>"
            for txt, sz, col, b in runs
        )
        return (
            f'<a:p><a:pPr algn="{align}">'
            f'<a:lnSpc><a:spcPct val="{line_pct * 1000}"/></a:lnSpc>'
            f'<a:spcAft><a:spcPts val="{space_after * 100}"/></a:spcAft>'
            f"</a:pPr>{r_xml}</a:p>"
        )

    def rect(
        self,
        x: float,
        y: float,
        w: float,
        h: float,
        fill: Optional[str] = C_WHITE,
        line: Optional[str] = C_BORDER,
        line_pt: float = 0.9,
        rounded: bool = False,
        radius_adj: int = 4500,
    ) -> None:
        sid = self._id()
        geom = (
            f'<a:prstGeom prst="roundRect"><a:avLst><a:gd name="adj" fmla="val {radius_adj}"/></a:avLst></a:prstGeom>'
            if rounded
            else '<a:prstGeom prst="rect"><a:avLst/></a:prstGeom>'
        )
        fill_xml = f'<a:solidFill><a:srgbClr val="{fill}"/></a:solidFill>' if fill else "<a:noFill/>"
        ln_xml = (
            f'<a:ln w="{int(round(line_pt * 12700))}"><a:solidFill><a:srgbClr val="{line}"/></a:solidFill></a:ln>'
            if line
            else "<a:ln><a:noFill/></a:ln>"
        )
        self.shapes.append(
            f"<p:sp>"
            f'<p:nvSpPr><p:cNvPr id="{sid}" name="Rect {sid}"/><p:cNvSpPr/><p:nvPr/></p:nvSpPr>'
            f'<p:spPr><a:xfrm><a:off x="{emu(x)}" y="{emu(y)}"/><a:ext cx="{emu(w)}" cy="{emu(h)}"/></a:xfrm>'
            f"{geom}{fill_xml}{ln_xml}</p:spPr>"
            f"<p:txBody><a:bodyPr/><a:lstStyle/><a:p/></p:txBody>"
            f"</p:sp>"
        )

    def block_arrow(
        self,
        x: float,
        y: float,
        w: float,
        h: float,
        direction: str = "right",
        fill: str = C_BLUE_MID,
        line: Optional[str] = "2F5D8A",
    ) -> None:
        sid = self._id()
        prst = "rightArrow" if direction == "right" else "downArrow"
        ln_xml = (
            f'<a:ln w="9525"><a:solidFill><a:srgbClr val="{line}"/></a:solidFill></a:ln>'
            if line
            else "<a:ln><a:noFill/></a:ln>"
        )
        self.shapes.append(
            f"<p:sp>"
            f'<p:nvSpPr><p:cNvPr id="{sid}" name="Arrow {sid}"/><p:cNvSpPr/><p:nvPr/></p:nvSpPr>'
            f'<p:spPr><a:xfrm><a:off x="{emu(x)}" y="{emu(y)}"/><a:ext cx="{emu(w)}" cy="{emu(h)}"/></a:xfrm>'
            f'<a:prstGeom prst="{prst}"><a:avLst/></a:prstGeom>'
            f'<a:solidFill><a:srgbClr val="{fill}"/></a:solidFill>{ln_xml}</p:spPr>'
            f"<p:txBody><a:bodyPr/><a:lstStyle/><a:p/></p:txBody>"
            f"</p:sp>"
        )

    def callout_arrow(
        self,
        x1: float,
        y1: float,
        x2: float,
        y2: float,
        color: str = C_RED,
        width_pt: float = 1.8,
    ) -> None:
        sid = self._id()
        x = min(x1, x2)
        y = min(y1, y2)
        cx = max(0.01, abs(x2 - x1))
        cy = max(0.01, abs(y2 - y1))
        fh = ' flipH="1"' if x2 < x1 else ""
        fv = ' flipV="1"' if y2 < y1 else ""
        w_emu = int(round(width_pt * 12700))
        self.shapes.append(
            f"<p:cxnSp>"
            f'<p:nvCxnSpPr><p:cNvPr id="{sid}" name="Line {sid}"/><p:cNvCxnSpPr/><p:nvPr/></p:nvCxnSpPr>'
            f"<p:spPr>"
            f'<a:xfrm{fh}{fv}><a:off x="{emu(x)}" y="{emu(y)}"/><a:ext cx="{emu(cx)}" cy="{emu(cy)}"/></a:xfrm>'
            f'<a:prstGeom prst="line"><a:avLst/></a:prstGeom>'
            f'<a:ln w="{w_emu}"><a:solidFill><a:srgbClr val="{color}"/></a:solidFill>'
            f'<a:tailEnd type="triangle" w="med" len="med"/></a:ln>'
            f"</p:spPr>"
            f"</p:cxnSp>"
        )

    def text_rich(
        self,
        x: float,
        y: float,
        w: float,
        h: float,
        paragraphs: List[Tuple[List[Tuple[str, float, str, bool]], str, int, int]],
        valign: str = "t",
        pad_lr: float = 0.06,
        pad_tb: float = 0.03,
    ) -> None:
        sid = self._id()
        p_xml = "".join(self._p_xml(runs, algn, sp_aft, ln_pct) for runs, algn, sp_aft, ln_pct in paragraphs)
        self.shapes.append(
            f"<p:sp>"
            f'<p:nvSpPr><p:cNvPr id="{sid}" name="Text {sid}"/><p:cNvSpPr txBox="1"/><p:nvPr/></p:nvSpPr>'
            f'<p:spPr><a:xfrm><a:off x="{emu(x)}" y="{emu(y)}"/><a:ext cx="{emu(w)}" cy="{emu(h)}"/></a:xfrm>'
            f'<a:prstGeom prst="rect"><a:avLst/></a:prstGeom><a:noFill/><a:ln><a:noFill/></a:ln></p:spPr>'
            f"<p:txBody>"
            f'<a:bodyPr wrap="square" anchor="{valign}" lIns="{emu(pad_lr)}" tIns="{emu(pad_tb)}" rIns="{emu(pad_lr)}" bIns="{emu(pad_tb)}"/>'
            f"<a:lstStyle/>{p_xml}"
            f"</p:txBody>"
            f"</p:sp>"
        )

    def text(
        self,
        x: float,
        y: float,
        w: float,
        h: float,
        txt: str,
        size: float = 13.0,
        color: str = C_TEXT,
        bold: bool = False,
        align: str = "l",
        valign: str = "t",
        line_pct: int = 120,
        pad_tb: float = 0.02,
    ) -> None:
        lines = txt.split("\n")
        paras = [([(ln, size, color, bold)], align, 2, line_pct) for ln in lines]
        self.text_rich(x, y, w, h, paras, valign=valign, pad_tb=pad_tb)

    def pill(
        self,
        x: float,
        y: float,
        w: float,
        h: float,
        txt: str,
        fill: str,
        color: str = C_WHITE,
        size: float = 11.0,
        border: Optional[str] = None,
    ) -> None:
        self.rect(x, y, w, h, fill=fill, line=border, line_pt=0.8, rounded=True, radius_adj=35000)
        self.text(x, y, w, h, txt, size=size, color=color, bold=True, align="ctr", valign="ctr", pad_tb=0.0)

    def image(
        self,
        media_name: str,
        img_bytes: bytes,
        x: float,
        y: float,
        max_w: float,
        max_h: float,
        border: Optional[str] = C_BORDER,
    ) -> Tuple[float, float, float, float]:
        _, iw, ih = get_image_dim(img_bytes)
        fx, fy, fw, fh = fit_box(iw, ih, x, y, max_w, max_h)
        sid = self._id()
        rid = f"rId{self._next_rid}"
        self._next_rid += 1
        self.rels.append(
            (rid, "http://schemas.openxmlformats.org/officeDocument/2006/relationships/image", f"../media/{media_name}")
        )
        ln_xml = (
            f'<a:ln w="9525"><a:solidFill><a:srgbClr val="{border}"/></a:solidFill></a:ln>'
            if border
            else "<a:ln><a:noFill/></a:ln>"
        )
        self.shapes.append(
            f"<p:pic>"
            f'<p:nvPicPr><p:cNvPr id="{sid}" name="{escape(media_name)}"/><p:cNvPicPr><a:picLocks noChangeAspect="1"/></p:cNvPicPr><p:nvPr/></p:nvPicPr>'
            f'<p:blipFill><a:blip r:embed="{rid}"/><a:stretch><a:fillRect/></a:stretch></p:blipFill>'
            f'<p:spPr><a:xfrm><a:off x="{emu(fx)}" y="{emu(fy)}"/><a:ext cx="{emu(fw)}" cy="{emu(fh)}"/></a:xfrm>'
            f'<a:prstGeom prst="rect"><a:avLst/></a:prstGeom>{ln_xml}</p:spPr>'
            f"</p:pic>"
        )
        return fx, fy, fw, fh

    def table(
        self,
        x: float,
        y: float,
        w: float,
        h: float,
        headers: List[str],
        rows: List[List[str]],
        col_widths: List[float],
        font_size: float = 10.0,
        highlight_rows: Optional[set] = None,
        aligns: Optional[List[str]] = None,
    ) -> None:
        sid = self._id()
        scale = w / sum(col_widths)
        cw_emu = [emu(c * scale) for c in col_widths]
        hdr_h_in = min(0.42, max(0.32, h / (len(rows) + 1) * 0.85))
        body_h_in = (h - hdr_h_in) / max(1, len(rows))
        hi = highlight_rows or set()
        grid_cols = "".join(f'<a:gridCol w="{cw}"/>' for cw in cw_emu)

        def cell(txt: str, bg: str, col: str, bold: bool, al: str) -> str:
            ln = f'<a:lnL><a:noFill/></a:lnL><a:lnR><a:noFill/></a:lnR><a:lnT><a:noFill/></a:lnT><a:lnB w="9525"><a:solidFill><a:srgbClr val="{C_LINE}"/></a:solidFill></a:lnB>'
            ps = "".join(
                f'<a:p><a:pPr algn="{al}"><a:lnSpc><a:spcPct val="115000"/></a:lnSpc></a:pPr>'
                f"<a:r>{self._rpr(font_size, col, bold)}<a:t>{escape(ln_t)}</a:t></a:r></a:p>"
                for ln_t in txt.split("\n")
            )
            return (
                f"<a:tc><a:txBody><a:bodyPr/><a:lstStyle/>{ps}</a:txBody>"
                f'<a:tcPr marL="54000" marR="54000" marT="28000" marB="28000" anchor="ctr">'
                f'{ln}<a:solidFill><a:srgbClr val="{bg}"/></a:solidFill></a:tcPr></a:tc>'
            )

        tr_xml = [
            f'<a:tr h="{emu(hdr_h_in)}">'
            + "".join(cell(h_t, C_BANNER, C_WHITE, True, aligns[i] if aligns else "ctr") for i, h_t in enumerate(headers))
            + "</a:tr>"
        ]
        for ri, row in enumerate(rows):
            is_hi = ri in hi
            bg = C_BLUE_SOFT if is_hi else (C_WHITE if ri % 2 == 0 else C_GRAY_LIGHT)
            cells = [
                cell(v, bg, C_BLUE if (is_hi and ci == 0) else C_TEXT, is_hi or ci == 0, aligns[ci] if aligns else ("l" if ci == 0 else "ctr"))
                for ci, v in enumerate(row)
            ]
            tr_xml.append(f'<a:tr h="{emu(body_h_in)}">{"".join(cells)}</a:tr>')

        self.shapes.append(
            f"<p:graphicFrame>"
            f'<p:nvGraphicFramePr><p:cNvPr id="{sid}" name="Table {sid}"/><p:cNvGraphicFramePr><a:graphicFrameLocks noGrp="1"/></p:cNvGraphicFramePr><p:nvPr/></p:nvGraphicFramePr>'
            f'<p:xfrm><a:off x="{emu(x)}" y="{emu(y)}"/><a:ext cx="{emu(w)}" cy="{emu(h)}"/></p:xfrm>'
            f'<a:graphic><a:graphicData uri="http://schemas.openxmlformats.org/drawingml/2006/table">'
            f'<a:tbl><a:tblPr firstRow="1" bandRow="1"/><a:tblGrid>{grid_cols}</a:tblGrid>{"".join(tr_xml)}</a:tbl>'
            f"</a:graphicData></a:graphic></p:graphicFrame>"
        )

    def header(self, title: str, show_page: bool = True) -> None:
        self.text(0.65, 0.34, 10.5, 0.56, title, size=24.0, color=C_BLACK, bold=True, pad_tb=0.0)
        self.rect(0.65, 0.94, 12.03, 0.018, fill=C_LINE, line=None)
        if show_page:
            lbl = f"Backup {self.num - self.total_main}" if self.is_backup else f"{self.num} / {self.total_main}"
            self.text(11.6, 7.08, 1.15, 0.30, lbl, size=11.0, color=C_MUTED, bold=True, align="r", pad_tb=0.0)

    def banner(self, segments: List[Tuple[str, bool]]) -> None:
        """Signature professor-template dark slate bottom conclusion banner with gold highlights."""
        self.rect(0.70, 6.26, 11.93, 0.72, fill=C_BANNER, line=None)
        runs = [
            (txt, 15.0, C_GOLD if is_gold else C_WHITE, True)
            for txt, is_gold in segments
        ]
        self.text_rich(0.90, 6.26, 11.53, 0.72, [(runs, "ctr", 0, 115)], valign="ctr", pad_tb=0.0)

    def to_slide_xml(self) -> str:
        return (
            '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
            '<p:sld xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main" '
            'xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships" '
            'xmlns:p="http://schemas.openxmlformats.org/presentationml/2006/main">'
            "<p:cSld>"
            '<p:bg><p:bgPr><a:solidFill><a:srgbClr val="FFFFFF"/></a:solidFill><a:effectLst/></p:bgPr></p:bg>'
            "<p:spTree>"
            '<p:nvGrpSpPr><p:cNvPr id="1" name=""/><p:cNvGrpSpPr/><p:nvPr/></p:nvGrpSpPr>'
            '<p:grpSpPr><a:xfrm><a:off x="0" y="0"/><a:ext cx="0" cy="0"/><a:chOff x="0" y="0"/><a:chExt cx="0" cy="0"/></a:xfrm></p:grpSpPr>'
            f'{"".join(self.shapes)}'
            "</p:spTree></p:cSld>"
            '<p:clrMapOvr><a:masterClrMapping/></p:clrMapOvr>'
            "</p:sld>"
        )

    def to_rels_xml(self) -> str:
        items = [
            '<Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/slideLayout" Target="../slideLayouts/slideLayout1.xml"/>'
        ] + [f'<Relationship Id="{rid}" Type="{rt}" Target="{tgt}"/>' for rid, rt, tgt in self.rels]
        return (
            '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
            '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
            f'{"".join(items)}'
            "</Relationships>"
        )


def build_deck(imgs: Dict[str, bytes]) -> Tuple[List[Slide], Dict[str, bytes]]:
    slides: List[Slide] = []
    media: Dict[str, bytes] = {}
    total_main = 12

    def reg(key: str, fname: str) -> Optional[Tuple[str, bytes]]:
        if key not in imgs:
            return None
        media[fname] = imgs[key]
        return fname, imgs[key]

    # =========================================================================
    # SLIDE 1: 표지 (Clean White — Professor Template Exact Style)
    # =========================================================================
    s1 = Slide(1, total_main)
    s1.text(0.70, 0.55, 3.5, 0.42, "안양대학교", size=16.0, color=C_TEXT, bold=True)
    s1.text(9.00, 0.55, 3.63, 0.42, "2026 동계 AI 부트캠프", size=16.0, color=C_TEXT, bold=True, align="r")

    s1.text(
        0.80, 2.35, 11.73, 0.80,
        "Deep Learning을 활용한 심장초음파 정량화 기술개발",
        size=32.0, color=C_BLACK, bold=True, align="ctr",
    )
    s1.text(
        0.80, 3.22, 11.73, 0.58,
        "- CAMUS 데이터셋 기반 좌심실(LV) 분할 및 박출률(LVEF) 자동 분석 -",
        size=20.0, color=C_TEXT, bold=False, align="ctr",
    )
    s1.rect(4.67, 3.98, 4.00, 0.045, fill=C_BLUE_MID, line=None)
    s1.text(0.80, 4.18, 11.73, 0.40, "CardioVision  ·  LV Dice 94.58%  |  Biplane EF MAE 3.47%p", size=13.5, color=C_BLUE, bold=True, align="ctr")

    s1.text(
        0.95, 5.45, 7.5, 1.35,
        "[팀명]  CardioVision\n"
        "발표자 : ㅇㅇㅇ\n"
        "팀원 : ㅇㅇㅇ (데이터) · ㅇㅇㅇ (모델) · ㅇㅇㅇ (웹앱·발표)",
        size=14.5, color=C_TEXT, line_pct=145,
    )
    slides.append(s1)

    # =========================================================================
    # SLIDE 2: 1. 문제 정의 (Visual + Keywords Only)
    # =========================================================================
    s2 = Slide(2, total_main)
    s2.header("1. 문제 정의")

    # Left: Real Ultrasound + Red Callout Arrows
    s2.rect(0.65, 1.18, 6.25, 4.80, fill=C_GRAY_LIGHT, line=C_BORDER, rounded=True, radius_adj=3000)
    s2.text(0.85, 1.28, 5.85, 0.34, "심장초음파 좌심실(LV) 분할 → 박출률(LVEF) 산출", size=13.5, color=C_BLACK, bold=True)
    m_cnt = reg("contour", "s2_contour.jpg")
    if m_cnt:
        s2.image(m_cnt[0], m_cnt[1], 0.82, 1.72, 5.90, 2.75, border=C_BORDER)
    # Crisp flow pills below image
    p_flow = [("이완말기 (ED)", C_BLUE_MID), ("수축말기 (ES)", C_BLUE_SKY), ("EF = (EDV−ESV) / EDV", C_BANNER)]
    xs_f = [0.85, 2.65, 4.45]
    ws_f = [1.55, 1.55, 2.25]
    for i, (lbl, col) in enumerate(p_flow):
        s2.pill(xs_f[i], 4.82, ws_f[i], 0.44, lbl, fill=col, size=10.8)
        if i < 2:
            s2.text(xs_f[i] + ws_f[i], 4.82, 0.25, 0.44, "→", size=14.0, color=C_MUTED, bold=True, align="ctr", valign="ctr", pad_tb=0.0)
    s2.text(0.85, 5.42, 5.85, 0.36, "경계 1~2mm 오차 → 박출률 진단 등급 변동", size=12.0, color=C_RED, bold=True, align="ctr")

    # Right Top: 3 Visual Pain-Point Chips
    s2.text(7.20, 1.20, 5.45, 0.36, "기존 수동 판독의 한계", size=15.0, color=C_BLACK, bold=True)
    pains = [
        ("관찰자 편차 ±5~10%p", "판독자별 경계 기준 상이", C_RED_SOFT, C_RED),
        ("반복 수동 작도", "ED·ES 프레임 수작업 시간 소요", C_AMBER_SOFT, C_AMBER),
        ("초음파 잡음 · 음영", "저화질 · 수축말기 경계 모호", C_GRAY_LIGHT, C_TEXT),
    ]
    for i, (t_p, sub_p, bg_p, col_p) in enumerate(pains):
        py = 1.66 + i * 0.84
        s2.rect(7.20, py, 5.45, 0.72, fill=bg_p, line=col_p, line_pt=1.0, rounded=True, radius_adj=5000)
        s2.text(7.42, py + 0.08, 5.05, 0.30, t_p, size=13.5, color=col_p, bold=True, pad_tb=0.0)
        s2.text(7.42, py + 0.38, 5.05, 0.26, sub_p, size=11.0, color=C_MUTED, pad_tb=0.0)

    # Right Bottom: 2021 ESC Guideline Visual Gauge
    s2.text(7.20, 4.34, 5.45, 0.36, "2021 ESC 심부전 판정 기준 (LVEF)", size=15.0, color=C_BLACK, bold=True)
    segs = [
        ("저하 (HFrEF)\n≤ 40%", 1.95, C_RED),
        ("경도 저하\n41~49%", 1.45, C_AMBER),
        ("정상 범위\n≥ 50%", 2.05, C_GREEN),
    ]
    cx = 7.20
    for lbl, sw, col in segs:
        s2.rect(cx, 4.80, sw - 0.06, 0.92, fill=col, line=None, rounded=True, radius_adj=6000)
        s2.text(cx, 4.80, sw - 0.06, 0.92, lbl, size=12.0, color=C_WHITE, bold=True, align="ctr", valign="ctr", pad_tb=0.0)
        cx += sw

    s2.banner([
        ("심부전 진단 핵심 지표 ", False), ("박출률(LVEF)", True),
        (" — 수동 판독 편차(±5~10%p) 해소를 위한 ", False), ("AI 자동 분할·정량화 필요", True),
    ])
    slides.append(s2)

    # =========================================================================
    # SLIDE 3: 2. 최종 목표 (AS-IS → TO-BE Exact Professor Template)
    # =========================================================================
    s3 = Slide(3, total_main)
    s3.header("2. 최종 목표")

    s3.text(0.65, 1.14, 5.15, 0.40, "AS-IS", size=18.0, color=C_BLACK, bold=True, align="ctr")
    s3.text(6.65, 1.14, 5.00, 0.40, "TO-BE", size=18.0, color=C_BLACK, bold=True, align="ctr")

    # Left AS-IS Box
    s3.rect(0.65, 1.60, 5.15, 2.55, fill=C_GRAY_BOX, line=C_BORDER, line_pt=1.0)
    s3.rect(0.65, 4.15, 5.15, 1.85, fill=C_GRAY_BOX, line=C_BORDER, line_pt=1.0)
    asis_top = [
        "1. 수동 좌심실 작도 · 시간 소요",
        "2. 판독자 간 EF 편차 (±5~10%p)",
        "3. 저화질 · 수축말기(ES) 경계 혼동",
        "4. 반전 증강 시 LV / RV 뒤바뀜",
    ]
    for i, txt in enumerate(asis_top):
        s3.text(0.95, 1.78 + i * 0.56, 4.65, 0.44, txt, size=14.0, color=C_MUTED, bold=True)
    asis_bot = [
        "5. 단일 기관 · 단일 프레임 추론 한계",
        "6. 실시간 영상 분석 · 배포 속도 한계",
    ]
    for i, txt in enumerate(asis_bot):
        s3.text(0.95, 4.42 + i * 0.62, 4.65, 0.44, txt, size=14.0, color=C_MUTED, bold=True)

    # Center Big Blue Right Arrow
    s3.block_arrow(5.94, 3.30, 0.62, 0.90, direction="right", fill=C_BLUE_MID)

    # Right TO-BE Box (Two-tier: 이번 과제 vs 추후 과제)
    s3.rect(6.70, 1.60, 4.95, 2.55, fill=C_BLUE_MID, line="2F5D8A", line_pt=1.0)
    s3.rect(6.70, 4.15, 4.95, 1.85, fill=C_BLUE_SKY, line="0369A1", line_pt=1.0)

    tobe_top = [
        "1. LV 분할 Dice 94.58% 달성",
        "2. 양면 심슨법 EF 오차 3.47%p",
        "3. 2021 ESC 1줄 리포트 자동 생성",
        "4. Streamlit 업로드 · 영상 웹 시연",
    ]
    for i, txt in enumerate(tobe_top):
        s3.text(6.95, 1.78 + i * 0.56, 4.55, 0.44, txt, size=14.0, color=C_WHITE, bold=True)
    tobe_bot = [
        "5. 모델D (2-Stage ROI) 4모델 통합",
        "6. 5-Fold · 외부 병원 검증 · 시계열 확장",
    ]
    for i, txt in enumerate(tobe_bot):
        s3.text(6.95, 4.42 + i * 0.62, 4.55, 0.44, txt, size=14.0, color=C_WHITE, bold=True)

    # Side Scope Labels (Exact Professor Template)
    s3.text(11.74, 2.45, 1.25, 0.85, "이번 과제\n목표 범위", size=12.5, color=C_BLUE_MID, bold=True, align="ctr", valign="ctr")
    s3.text(11.74, 4.65, 1.25, 0.85, "추후 진행\n과제 범위", size=12.5, color=C_BLUE_SKY, bold=True, align="ctr", valign="ctr")

    s3.banner([
        ("최종 목표 : ", False), ("CAMUS 심장초음파 기반 이기종 AI 앙상블", True),
        ("로 ", False), ("좌심실 분할 및 박출률(LVEF) 자동 정량화", True),
    ])
    slides.append(s3)

    # =========================================================================
    # SLIDE 4: 3. 데이터 (Keywords + Safe-Aug Badges + Proportional Bars)
    # =========================================================================
    s4 = Slide(4, total_main)
    s4.header("3. 데이터")

    # Top-left: Clean Minimal Keywords (Professor Slide 4 Style)
    s4.text(0.70, 1.18, 6.20, 0.36, "CAMUS 공개 데이터셋 (IEEE TMI 2019)", size=16.5, color=C_BLACK, bold=True)
    data_kw = [
        ("규모", "환자 500명 × 4단면 (4CH·2CH / ED·ES) = 2,000장"),
        ("형태", "2D NIfTI (.nii.gz) + 연속 영상 (half_sequence)"),
        ("라벨", "3클래스 (LV · MYO · LA) 동시 학습"),
        ("제외", "half_sequence_gt (보간 오차) · 타 Split (76% 누수)"),
    ]
    for i, (k, v) in enumerate(data_kw):
        dy = 1.66 + i * 0.56
        s4.pill(0.70, dy, 0.95, 0.38, k, fill=C_BANNER if i < 3 else C_RED, size=11.0)
        s4.text(1.80, dy, 5.15, 0.38, v, size=13.0, color=C_TEXT, bold=(i == 0), valign="ctr", pad_tb=0.0)

    # Top-right: 3 Visual Cardiac-Safe Preprocessing & Augmentation Badges
    s4.text(7.25, 1.18, 5.40, 0.36, "심장 도메인 안전 전처리 · 증강", size=16.5, color=C_BLACK, bold=True)
    augs = [
        ("좌우 · 상하 반전 OFF", "4CH 85% 우측 편향 · LV/RV 혼동 원천 차단", C_RED_SOFT, C_RED),
        ("회전 ±25° · 비반전 감마", "실측 기울기 93.8% 반영 · 심근>혈액 극성 보존", C_BLUE_SOFT, C_BLUE),
        ("독립 Z-Score · 0.308mm", "이미지별 독립 정규화 · 검증 통계 누수 0%", C_GREEN_SOFT, C_GREEN),
    ]
    for i, (at, ad, abg, acol) in enumerate(augs):
        ay = 1.66 + i * 0.74
        s4.rect(7.25, ay, 5.40, 0.62, fill=abg, line=acol, line_pt=1.0, rounded=True, radius_adj=5000)
        s4.text(7.45, ay + 0.05, 5.05, 0.27, at, size=13.0, color=acol, bold=True, pad_tb=0.0)
        s4.text(7.45, ay + 0.33, 5.05, 0.24, ad, size=10.5, color=C_TEXT, pad_tb=0.0)

    # Middle-bottom: Proportional Horizontal Stacked Bars (Exact Professor Slide 4 Visual!)
    s4.text(0.70, 4.10, 6.00, 0.32, "환자 단위 5-Fold 분할 (Fold 0 · 누수 0건)", size=13.5, color=C_BLACK, bold=True)
    # Bar 1: Train 80% / Val 20%
    bar_w = 11.93
    s4.rect(0.70, 4.46, bar_w * 0.80, 0.56, fill=C_BLUE_MID, line=None)
    s4.text(0.70, 4.46, bar_w * 0.80, 0.56, "Train 80%  ·  400명 (1,600장)", size=13.5, color=C_WHITE, bold=True, align="ctr", valign="ctr", pad_tb=0.0)
    s4.rect(0.70 + bar_w * 0.80 + 0.04, 4.46, bar_w * 0.20 - 0.04, 0.56, fill=C_GREEN, line=None)
    s4.text(0.70 + bar_w * 0.80 + 0.04, 4.46, bar_w * 0.20 - 0.04, 0.56, "Val 20% · 100명", size=12.5, color=C_WHITE, bold=True, align="ctr", valign="ctr", pad_tb=0.0)

    # Bar 2: Quality Distribution (Good 54% / Med 33.5% / Poor 12.5%)
    s4.text(0.70, 5.18, 6.00, 0.30, "검증셋 화질 등급 분포 (n = 400)", size=12.5, color=C_MUTED, bold=True)
    q_segs = [
        ("Good 54.0% (216장)", 0.540, C_GREEN),
        ("Medium 33.5% (134장)", 0.335, C_AMBER),
        ("Poor 12.5%", 0.125, C_RED),
    ]
    qx = 0.70
    for lbl, frac, col in q_segs:
        sw = bar_w * frac - 0.04
        s4.rect(qx, 5.52, sw, 0.48, fill=col, line=None)
        s4.text(qx, 5.52, sw, 0.48, lbl, size=11.5, color=C_WHITE, bold=True, align="ctr", valign="ctr", pad_tb=0.0)
        qx += bar_w * frac

    s4.banner([
        ("CAMUS 500명 (2,000장)", True), (" 환자 단위 무누수 분할 ", False),
        ("(학습 1,600장 · 검증 400장)", True), (" + 심장 안전 증강 적용", False),
    ])
    slides.append(s4)

    # =========================================================================
    # SLIDE 5: 4. 모델 아키텍처 (Visual Diagram — Exact Professor Slide 5!)
    # =========================================================================
    s5 = Slide(5, total_main)
    s5.header("4. 모델 아키텍처")

    # Top-right Loss Formula Pill (Like A = pi*r^2 in Professor Slide 5)
    s5.pill(8.45, 0.38, 4.23, 0.44, "Loss = Dice + CE + MTL (KP · SDF)", fill=C_BLUE_SOFT, color=C_BLUE, size=11.5, border=C_BLUE_BDR)

    # Left Outer Frame containing 4 visual model blocks (A, B, C, D)
    s5.rect(0.65, 1.18, 8.65, 4.82, fill=C_WHITE, line=C_BLUE_MID, line_pt=1.4, rounded=True, radius_adj=2500)

    models = [
        ("모델 A", "nnU-Net v2\nResEnc-M", "448×512 패치\n7단계 잔차\n원본 해상도", C_BLUE_MID, "unet"),
        ("모델 B", "nnU-Net v2\nCardiacOpt", "심장 안전 증강\n반전 OFF · ±25°\n온도보정 T=1.8", C_BLUE_SKY, "unet"),
        ("모델 C", "ConvNeXt-S\nFull-FOV MTL", "448 전체시야\n3-KP + SDF\n5-View TTA", C_GREEN, "mtl"),
        ("모델 D (진행)", "CoAtNet-2\nUNet++ ROI", "2-Stage Crop\n심장 ~2.5× 줌\n40ep 학습중", C_AMBER, "roi"),
    ]
    for i, (m_name, m_arch, m_kw, col, diag) in enumerate(models):
        mx = 0.85 + i * 2.10
        s5.text(mx, 1.30, 1.92, 0.34, m_name, size=14.0, color=col, bold=True, align="ctr")
        # Visual Mini-Diagram Box
        s5.rect(mx, 1.72, 1.92, 2.22, fill=C_GRAY_LIGHT, line=col, line_pt=1.1, rounded=True, radius_adj=4500)
        if diag == "unet":
            # U-shape mini blocks
            for lvl, (bx, by, bw, bh) in enumerate([
                (mx + 0.14, 1.88, 0.32, 0.55),
                (mx + 0.42, 2.50, 0.32, 0.42),
                (mx + 0.78, 3.00, 0.36, 0.34),
                (mx + 1.18, 2.50, 0.32, 0.42),
                (mx + 1.46, 1.88, 0.32, 0.55),
            ]):
                s5.rect(bx, by, bw, bh, fill=col, line=None, rounded=True, radius_adj=15000)
            s5.text(mx + 0.08, 3.44, 1.76, 0.42, m_arch, size=10.5, color=C_BLACK, bold=True, align="ctr", valign="ctr")
        elif diag == "mtl":
            s5.rect(mx + 0.18, 1.88, 1.56, 0.48, fill=col, line=None, rounded=True, radius_adj=12000)
            s5.text(mx + 0.18, 1.88, 1.56, 0.48, "Full-FOV 448", size=9.5, color=C_WHITE, bold=True, align="ctr", valign="ctr", pad_tb=0.0)
            # 3 parallel MTL heads
            for hi, h_lbl in enumerate(["Mask", "3-KP", "SDF"]):
                s5.rect(mx + 0.14 + hi * 0.56, 2.54, 0.50, 0.52, fill=C_GREEN_SOFT, line=col, line_pt=0.9, rounded=True, radius_adj=12000)
                s5.text(mx + 0.14 + hi * 0.56, 2.54, 0.50, 0.52, h_lbl, size=8.8, color=col, bold=True, align="ctr", valign="ctr", pad_tb=0.0)
            s5.text(mx + 0.08, 3.30, 1.76, 0.52, m_arch, size=10.5, color=C_BLACK, bold=True, align="ctr", valign="ctr")
        else:
            s5.rect(mx + 0.22, 1.88, 1.48, 0.52, fill=C_AMBER_SOFT, line=col, line_pt=1.0, rounded=True, radius_adj=12000)
            s5.text(mx + 0.22, 1.88, 1.48, 0.52, "1단계 ROI Crop", size=9.2, color=col, bold=True, align="ctr", valign="ctr", pad_tb=0.0)
            s5.block_arrow(mx + 0.80, 2.46, 0.32, 0.24, direction="down", fill=col, line=None)
            s5.rect(mx + 0.18, 2.75, 1.56, 0.50, fill=col, line=None, rounded=True, radius_adj=12000)
            s5.text(mx + 0.18, 2.75, 1.56, 0.50, "2.5× 확대 재분할", size=9.2, color=C_WHITE, bold=True, align="ctr", valign="ctr", pad_tb=0.0)
            s5.text(mx + 0.08, 3.34, 1.76, 0.50, m_arch, size=10.5, color=C_BLACK, bold=True, align="ctr", valign="ctr")

        # Short 3-line keyword box under each diagram
        s5.text(mx + 0.02, 4.10, 1.88, 1.55, m_kw, size=11.0, color=C_TEXT, bold=False, align="ctr", line_pct=145)

    # Big Blue Arrow -> Integrated Ensemble
    s5.block_arrow(9.42, 3.12, 0.62, 0.88, direction="right", fill=C_BLUE_MID)

    # Right Integrated Ensemble Box
    s5.rect(10.18, 1.48, 2.50, 4.24, fill=C_BLUE_SOFT, line=C_BLUE, line_pt=1.4, rounded=True, radius_adj=4000)
    s5.pill(10.38, 1.72, 2.10, 0.48, "A + B + C 통합", fill=C_BLUE, size=13.5)
    ens_items = [
        ("가중치 35 : 25 : 40", C_BLACK),
        ("+ 5-View 안전 TTA", C_GREEN),
        ("+ 모델B 온도 보정", C_BLUE_MID),
        ("+ v2 해부학 후처리", C_BANNER),
    ]
    for i, (et, ecol) in enumerate(ens_items):
        ey = 2.42 + i * 0.72
        s5.rect(10.36, ey, 2.14, 0.54, fill=C_WHITE, line=C_BORDER, line_pt=0.8, rounded=True, radius_adj=5000)
        s5.text(10.36, ey, 2.14, 0.54, et, size=11.5, color=ecol, bold=True, align="ctr", valign="ctr", pad_tb=0.0)
    s5.text(10.30, 5.30, 2.26, 0.34, "※ 추론 반전 OFF", size=10.5, color=C_RED, bold=True, align="ctr")

    s5.banner([
        ("경계 정밀도 · 일반화 향상을 위한 ", False), ("패치 CNN(A·B) + Full-FOV MTL(C) 이기종 앙상블", True), (" 적용", False),
    ])
    slides.append(s5)

    # =========================================================================
    # SLIDE 6: 5. 결과 (1/3) — 전체 검증 & 정성 비교 (Professor Slide 6 Exact!)
    # =========================================================================
    s6 = Slide(6, total_main)
    s6.header("5. 결과 (1/3) — 전체 검증 성능")

    # Left Big Visual: Real Triptych + Crisp Red Callout Arrows
    s6.rect(0.65, 1.18, 7.15, 4.82, fill=C_GRAY_LIGHT, line=C_BORDER, rounded=True, radius_adj=2500)
    m_trip = reg("triptych", "s6_triptych.jpg")
    if m_trip:
        s6.image(m_trip[0], m_trip[1], 0.80, 1.50, 6.85, 3.98, border=C_BORDER)
    # Clean top labels over 3 columns
    for col_x, col_lbl in [(1.15, "원본 초음파"), (3.40, "AI 예측 (Pred)"), (5.58, "전문의 정답 (GT)")]:
        s6.text(col_x, 1.22, 1.75, 0.28, col_lbl, size=11.5, color=C_BLACK, bold=True, align="ctr", pad_tb=0.0)
    # Red callout arrows pointing to AI Prediction & GT LV contours (Professor Slide 6 signature!)
    s6.pill(2.90, 5.58, 2.05, 0.32, "LV 경계 정밀 일치", fill=C_RED, size=10.0)
    s6.callout_arrow(3.92, 5.58, 4.30, 4.66, color=C_RED, width_pt=1.8)
    s6.callout_arrow(4.78, 5.58, 6.45, 4.66, color=C_RED, width_pt=1.8)

    # Right Top: HUGE KPI Box (Professor Slide 6 Top-Right)
    s6.rect(8.05, 1.18, 4.63, 2.02, fill=C_BLUE_SOFT, line=C_BLUE, line_pt=1.3, rounded=True, radius_adj=4000)
    s6.text(8.25, 1.32, 4.25, 0.32, "LV 평균 Dice (Fold 0 · 400장)", size=12.5, color=C_BLUE, bold=True)
    s6.text(8.25, 1.66, 4.25, 0.72, "94.58% ± 3.18%", size=30.0, color=C_BLACK, bold=True)
    s6.text(8.25, 2.46, 4.25, 0.56, "중앙값 95.43%  ·  3클래스 91.64%\nLV / RV 혼동  0 / 400 건", size=12.0, color=C_TEXT, bold=True, line_pct=130)

    # Right Bottom: Visual Horizontal Bar Breakdown (View / Phase / Quality)
    s6.rect(8.05, 3.38, 4.63, 2.62, fill=C_WHITE, line=C_BORDER, line_pt=1.0, rounded=True, radius_adj=4000)
    s6.text(8.25, 3.48, 4.25, 0.30, "단면 · 위상 · 화질 등급별 LV Dice", size=12.5, color=C_BLACK, bold=True)
    bars_s6 = [
        ("4CH", 94.88, C_BLUE),
        ("2CH", 94.27, C_BLUE_MID),
        ("ED", 95.39, C_GREEN),
        ("ES", 93.77, C_BLUE_SKY),
        ("Good", 94.99, C_GREEN),
        ("Poor", 92.66, C_AMBER),
    ]
    for i, (blbl, val, bcol) in enumerate(bars_s6):
        by = 3.84 + i * 0.34
        s6.text(8.20, by, 0.68, 0.28, blbl, size=10.5, color=C_TEXT, bold=True, valign="ctr", pad_tb=0.0)
        # Scale 90% ~ 96% -> width 0.2 ~ 2.75 in
        bw = max(0.35, min(2.75, (val - 90.0) / 6.0 * 2.75))
        s6.rect(8.92, by + 0.04, 2.75, 0.20, fill=C_GRAY_LIGHT, line=None, rounded=True, radius_adj=30000)
        s6.rect(8.92, by + 0.04, bw, 0.20, fill=bcol, line=None, rounded=True, radius_adj=30000)
        s6.text(11.74, by, 0.85, 0.28, f"{val:.2f}%", size=10.5, color=bcol, bold=True, align="r", valign="ctr", pad_tb=0.0)

    s6.banner([
        ("A+B+C+TTA 적용 시 ", False), ("LV Dice 94.58% 달성", True),
        (" (U-Net 92.92% 대비 ", False), ("+1.66%p 상승", True), (" · 중앙값 95.43%)", False),
    ])
    slides.append(s6)

    # =========================================================================
    # SLIDE 7: 6. 결과 (2/3) — 개선 시도별 성능 진화 (Visual Step Chart!)
    # =========================================================================
    s7 = Slide(7, total_main)
    s7.header("6. 결과 (2/3) — 개선 시도별 성능 향상")

    # Left Big Visual: Native Vertical Step-Up Bar Chart (92.0% ~ 95.0% Zoomed Scale)
    s7.rect(0.65, 1.18, 7.65, 4.82, fill=C_WHITE, line=C_BORDER, line_pt=1.0, rounded=True, radius_adj=3000)
    s7.text(0.88, 1.30, 7.20, 0.34, "단계별 LV 평균 Dice 진화 (Fold 0 · 동일 400장)", size=14.0, color=C_BLACK, bold=True)

    # Y-axis baseline & subtle gridlines
    chart_base_y = 5.05
    chart_h = 3.05  # maps 92.0% -> 95.0%
    for tick in [92.0, 93.0, 94.0, 95.0]:
        ty = chart_base_y - (tick - 92.0) / 3.0 * chart_h
        s7.rect(1.38, ty, 6.65, 0.012, fill=C_LINE, line=None)
        s7.text(0.76, ty - 0.13, 0.56, 0.26, f"{tick:.0f}%", size=9.5, color=C_MUTED, align="r", valign="ctr", pad_tb=0.0)

    steps_chart = [
        ("1. U-Net\n기준선", 92.92, "", C_MUTED),
        ("2. 모델A\n해상도↑", 94.13, "+1.21", C_BLUE_MID),
        ("3. +v2후처리\n잡음제거", 94.44, "+0.31", C_BLUE_SKY),
        ("4. 모델C\nFull-FOV", 94.25, "PP 0%", C_GREEN),
        ("5. A+B+C\n이기종", 94.55, "+0.11", C_BLUE),
        ("6. +안전TTA\n최종 1위", 94.58, "최고점", C_BANNER),
    ]
    for i, (slbl, sval, delta, scol) in enumerate(steps_chart):
        bx = 1.56 + i * 1.07
        bh = (sval - 92.0) / 3.0 * chart_h
        by = chart_base_y - bh
        s7.rect(bx, by, 0.72, bh, fill=scol, line=None, rounded=True, radius_adj=6000)
        s7.text(bx - 0.10, by - 0.30, 0.92, 0.26, f"{sval:.2f}%", size=10.5, color=scol, bold=True, align="ctr", pad_tb=0.0)
        if delta:
            s7.pill(bx - 0.04, by - 0.60, 0.80, 0.25, delta, fill=C_GOLD if i == 5 else C_BLUE_SOFT, color=C_BLACK if i == 5 else scol, size=8.5)
        s7.text(bx - 0.14, chart_base_y + 0.08, 1.00, 0.58, slbl, size=9.5, color=C_TEXT, bold=(i >= 4), align="ctr", line_pct=115)

    # Right Top: Key Improvement Takeaways (Ultra-short visual cards)
    s7.rect(8.55, 1.18, 4.13, 2.72, fill=C_BLUE_SOFT, line=C_BLUE, line_pt=1.2, rounded=True, radius_adj=4000)
    s7.text(8.75, 1.32, 3.75, 0.34, "핵심 개선 근거 (Why?)", size=14.0, color=C_BLUE, bold=True)
    whys = [
        ("동종 A+B (94.42%) → 이기종 (94.58%)", "패치 CNN + Full-FOV MTL 시너지"),
        ("분리 잡음 (Multi-CC) 4건 → 0건", "v2 해부학 포위율 후처리"),
        ("경계 오차 HD95  3.56 → 3.41 mm", "모델C 3-KP · SDF 보조 손실"),
    ]
    for i, (w1, w2) in enumerate(whys):
        wy = 1.76 + i * 0.68
        s7.text(8.75, wy, 3.80, 0.28, f"▪  {w1}", size=11.0, color=C_BLACK, bold=True, pad_tb=0.0)
        s7.text(8.98, wy + 0.28, 3.55, 0.26, w2, size=10.0, color=C_MUTED, pad_tb=0.0)

    # Right Bottom: Model D Live Progress Box
    s7.rect(8.55, 4.08, 4.13, 1.92, fill=C_AMBER_SOFT, line=C_AMBER, line_pt=1.2, rounded=True, radius_adj=4000)
    s7.pill(8.75, 4.24, 1.65, 0.32, "모델 D · 학습 진행중", fill=C_AMBER, size=9.5)
    s7.text(8.75, 4.66, 3.75, 0.34, "2-Stage Heart-ROI (CoAtNet-2)", size=12.5, color=C_BLACK, bold=True)
    s7.text(8.75, 5.04, 3.75, 0.78, "심장 ~2.5× 확대 · 좁은 ES 정조준\n초반 Ep 1: 92.4% → 40ep 후 4모델 통합", size=11.0, color=C_TEXT, line_pct=130)

    s7.banner([
        ("해상도↑ → 후처리 → ", False), ("이기종 앙상블 + 안전 TTA", True),
        ("로 ", False), ("LV +1.66%p · 3클래스 +2.39%p 단계적 향상", True),
    ])
    slides.append(s7)

    # =========================================================================
    # SLIDE 8: 7. 결과 (3/3) — (도전) 박출률 LVEF & 2021 ESC 리포트
    # =========================================================================
    s8 = Slide(8, total_main)
    s8.header("7. 결과 (3/3) — 박출률(LVEF) & 자동 리포트")

    # Left Big Visual: 3-Class Contour + Apex + Mitral + Long Axis L
    s8.rect(0.65, 1.18, 7.15, 4.82, fill=C_GRAY_LIGHT, line=C_BORDER, rounded=True, radius_adj=2500)
    s8.text(0.85, 1.28, 6.75, 0.32, "3클래스 기반 심첨(Apex) · 승모판(LV∩LA 100%) · 장축(L) 자동 측정", size=12.5, color=C_BLACK, bold=True)
    m_c8 = reg("contour", "s8_contour.jpg")
    if m_c8:
        s8.image(m_c8[0], m_c8[1], 0.82, 1.68, 6.80, 3.16, border=C_BORDER)

    # Clean 3-pill Formula Strip underneath
    formulas = [
        ("단면 면적-길이법\nV = 8A² / (3πL)", C_WHITE, C_TEXT),
        ("양면 수정 심슨법 (병원 표준)\n20-Disk · 4CH + 2CH", C_BLUE_SOFT, C_BLUE),
        ("좌심실 박출률\nEF = (EDV−ESV) / EDV", C_GREEN_SOFT, C_GREEN),
    ]
    for i, (ftxt, fbg, fcol) in enumerate(formulas):
        fx = 0.82 + i * 2.30
        s8.rect(fx, 5.00, 2.20, 0.84, fill=fbg, line=fcol if i > 0 else C_BORDER, line_pt=1.0, rounded=True, radius_adj=5000)
        s8.text(fx, 5.00, 2.20, 0.84, ftxt, size=10.2, color=fcol, bold=True, align="ctr", valign="ctr", line_pct=125)

    # Right Top: HUGE EF KPI + Single vs Biplane Comparison Bar
    s8.rect(8.05, 1.18, 4.63, 2.34, fill=C_GREEN_SOFT, line=C_GREEN, line_pt=1.3, rounded=True, radius_adj=4000)
    s8.text(8.25, 1.30, 4.25, 0.30, "양면 심슨법 EF 오차 (vs 전문의 GT · 100명)", size=11.5, color=C_GREEN, bold=True)
    s8.text(8.25, 1.62, 4.25, 0.68, "MAE 3.47%p", size=32.0, color=C_BLACK, bold=True)
    s8.text(8.25, 2.34, 4.25, 0.32, "상관계수 r = 0.922  ·  2021 ESC 일치 84%", size=12.0, color=C_GREEN, bold=True)
    # Mini visual comparison: Single 5.10%p -> Biplane 3.47%p
    s8.rect(8.25, 2.74, 3.20, 0.28, fill=C_BORDER, line=None, rounded=True, radius_adj=20000)
    s8.text(8.36, 2.74, 3.00, 0.28, "단면 4CH : 5.10%p", size=9.5, color=C_TEXT, bold=True, valign="ctr", pad_tb=0.0)
    s8.rect(8.25, 3.10, 2.18, 0.28, fill=C_GREEN, line=None, rounded=True, radius_adj=20000)
    s8.text(8.36, 3.10, 2.02, 0.28, "양면 심슨 : 3.47%p", size=9.5, color=C_WHITE, bold=True, valign="ctr", pad_tb=0.0)
    s8.text(10.50, 3.10, 1.15, 0.28, "(-32% ↓)", size=10.5, color=C_GREEN, bold=True, valign="ctr", pad_tb=0.0)

    # Right Bottom: 2021 ESC 1-Line Auto Report + Extra Challenge Badges
    s8.rect(8.05, 3.70, 4.63, 2.30, fill=C_WHITE, line=C_BORDER, line_pt=1.0, rounded=True, radius_adj=4000)
    s8.text(8.25, 3.80, 4.25, 0.30, "2021 ESC 자동 리포트 & 추가 구현", size=12.5, color=C_BLACK, bold=True)
    reps = [
        ("좌심실 박출률 63% - 정상 범위", C_GREEN, C_GREEN_SOFT),
        ("좌심실 박출률 45% - 경도 저하", C_AMBER, C_AMBER_SOFT),
        ("좌심실 박출률 31% - 저하", C_RED, C_RED_SOFT),
    ]
    for i, (rtxt, rcol, rbg) in enumerate(reps):
        ry = 4.16 + i * 0.40
        s8.rect(8.25, ry, 4.23, 0.33, fill=rbg, line=rcol, line_pt=0.8, rounded=True, radius_adj=5000)
        s8.text(8.38, ry, 4.00, 0.33, rtxt, size=11.0, color=rcol, bold=True, valign="ctr", pad_tb=0.0)
    # 3 compact extra-feature chips at bottom
    extras = [("연속영상 자동 ED·ES", 1.56), ("시간축 스무딩", 1.16), ("누수 0% 감사", 1.25)]
    ex = 8.25
    for elbl, ew in extras:
        s8.pill(ex, 5.46, ew, 0.34, elbl, fill=C_BANNER, size=9.2)
        ex += ew + 0.12

    s8.banner([
        ("양면 심슨법 + 앙상블 적용 시 ", False), ("EF 오차 3.47%p 달성", True),
        (" (단면 5.10%p 대비 ", False), ("32% 오차 감소", True), (" · ESC 84%)", False),
    ])
    slides.append(s8)

    # =========================================================================
    # SLIDE 9: 8. 웹 앱 시연 (CardioVision Streamlit — Big Visual + 3 Steps)
    # =========================================================================
    s9 = Slide(9, total_main)
    s9.header("8. 웹 앱 시연 — CardioVision")

    # Left Huge Real Streamlit Screenshot
    s9.rect(0.65, 1.18, 7.95, 4.82, fill=C_GRAY_LIGHT, line=C_BORDER, rounded=True, radius_adj=2500)
    m_web = reg("webapp", "s9_webapp.jpg")
    if m_web:
        s9.image(m_web[0], m_web[1], 0.78, 1.30, 7.68, 4.58, border=C_BORDER)

    # Right 3-Step Visual Workflow (Upload -> Overlay -> EF Report)
    steps_web = [
        ("STEP 1 · 업로드 / 환자 선택", "단일 · ED·ES (.nii.gz) · 연속영상", C_BLUE_MID),
        ("STEP 2 · 즉시 AI 분할 · 오버레이", "예측 vs 정답 경계 · PNG/GIF 저장", C_BLUE_SKY),
        ("STEP 3 · EF 계산 · ESC 리포트", "양면 심슨법 · 자동 ED/ES 탐지", C_GREEN),
    ]
    for i, (st, sd, scol) in enumerate(steps_web):
        sy = 1.24 + i * 1.32
        s9.rect(8.85, sy, 3.83, 0.98, fill=C_WHITE, line=scol, line_pt=1.3, rounded=True, radius_adj=5000)
        s9.rect(8.85, sy, 3.83, 0.36, fill=scol, line=None)
        s9.text(8.85, sy, 3.83, 0.36, st, size=11.5, color=C_WHITE, bold=True, align="ctr", valign="ctr", pad_tb=0.0)
        s9.text(8.98, sy + 0.42, 3.58, 0.48, sd, size=11.0, color=C_TEXT, bold=True, align="ctr", valign="ctr", pad_tb=0.0)
        if i < 2:
            s9.block_arrow(10.60, sy + 1.02, 0.34, 0.24, direction="down", fill=C_MUTED, line=None)

    # Backup Demo Callout Pill
    s9.rect(8.85, 5.20, 3.83, 0.78, fill=C_AMBER_SOFT, line=C_AMBER, line_pt=1.1, rounded=True, radius_adj=5000)
    s9.text(8.95, 5.26, 3.63, 0.30, "실시간 시연 (localhost:8501)", size=11.5, color=C_AMBER, bold=True, align="ctr", pad_tb=0.0)
    s9.text(8.95, 5.56, 3.63, 0.32, "실패 대비 시연 녹화 영상 · GIF 준비", size=10.5, color=C_TEXT, align="ctr", pad_tb=0.0)

    s9.banner([
        ("Streamlit 웹 워크스테이션", True), ("으로 ", False),
        ("업로드 → 즉시 좌심실 오버레이 → 박출률 · 2021 ESC 리포트", True), (" 원클릭 시연", False),
    ])
    slides.append(s9)

    # =========================================================================
    # SLIDE 10: 9. 실패 사례와 한계 (Exact Professor Slide 9 Layout!)
    # =========================================================================
    s10 = Slide(10, total_main)
    s10.header("9. 실패 사례와 한계")

    s10.text(0.65, 1.12, 6.75, 0.36, "실패 사례 (Fold 0 최하위 3건 · 모두 ES)", size=15.0, color=C_BLACK, bold=True)
    s10.text(7.65, 1.12, 5.03, 0.36, "한계점", size=15.0, color=C_BLACK, bold=True)

    # Left: 3 Real Worst-Case Strips
    s10.rect(0.65, 1.54, 6.75, 4.48, fill=C_GRAY_LIGHT, line=C_BORDER, line_pt=1.0, rounded=True, radius_adj=2500)
    worsts = [
        ("worst1", "s10_w1.png", "0360 · 2CH_ES (0.752)", "극소 내강 · 심첨 음영"),
        ("worst2", "s10_w2.png", "0096 · 4CH_ES (0.761)", "Poor 화질 · 측벽 소실"),
        ("worst3", "s10_w3.png", "0291 · 4CH_ES (0.820)", "경계 흐림 · 각도 편차"),
    ]
    for i, (wk, wfn, wtitle, wwhy) in enumerate(worsts):
        wy = 1.66 + i * 1.44
        m_w = reg(wk, wfn)
        if m_w:
            s10.image(m_w[0], m_w[1], 0.80, wy, 3.85, 1.32, border=C_BORDER)
        s10.pill(4.78, wy + 0.14, 2.42, 0.36, wtitle, fill=C_RED_SOFT, color=C_RED, size=10.5, border=C_RED)
        s10.text(4.78, wy + 0.62, 2.42, 0.56, wwhy, size=12.0, color=C_BLACK, bold=True, align="ctr", valign="ctr")

    # Right: Clean Blue-Tinted Limit Panel (Professor Slide 9 Right Panel!)
    s10.rect(7.65, 1.54, 5.03, 4.48, fill=C_BLUE_SOFT, line=C_BLUE_MID, line_pt=1.2, rounded=True, radius_adj=2500)
    limits = [
        ("1. 수축말기(ES) 집중 오차", "Worst 10 중 9건 — 작은 내강 민감도"),
        ("2. Poor 화질 측벽 음영", "Acoustic Dropout으로 경계 소실"),
        ("3. 단일 병원 · Fold 0 검증", "타 병원 · 타 초음파 장비 일반화 미검증"),
        ("4. 2D 독립 추론 · 연산량", "시계열 미반영 · 앙상블 추론 시간 증가"),
    ]
    for i, (lt, ld) in enumerate(limits):
        ly = 1.80 + i * 1.04
        s10.text(7.95, ly, 4.48, 0.38, lt, size=15.0, color=C_BLACK, bold=True, pad_tb=0.0)
        s10.text(8.22, ly + 0.40, 4.20, 0.34, ld, size=11.5, color=C_MUTED, pad_tb=0.0)

    s10.banner([
        ("오분할 90%가 ", False), ("수축말기(ES) · 저화질 음영에 집중", True),
        (" — ", False), ("2-Stage ROI(모델D) · 시계열 모델", True), ("로 해결 예정", False),
    ])
    slides.append(s10)

    # =========================================================================
    # SLIDE 11: 10. 결론 및 다음 단계 (Hero KPIs + Short Keywords)
    # =========================================================================
    s11 = Slide(11, total_main)
    s11.header("10. 결론 및 다음 단계")

    # Top 3 Hero KPI Cards
    heroes = [
        ("LV 평균 Dice", "94.58%", "중앙값 95.43% · U-Net +1.66%p", C_BLUE),
        ("Biplane EF MAE", "3.47%p", "r = 0.922 · 2021 ESC 84%", C_GREEN),
        ("임상 안전성 · 웹 데모", "0 / 400", "LV/RV 혼동 0건 · Streamlit 시연", C_BANNER),
    ]
    for i, (hl, hv, hs, hcol) in enumerate(heroes):
        hx = 0.65 + i * 4.10
        s11.rect(hx, 1.24, 3.83, 1.72, fill=C_GRAY_LIGHT, line=hcol, line_pt=1.3, rounded=True, radius_adj=4500)
        s11.rect(hx, 1.24, 3.83, 0.10, fill=hcol, line=None)
        s11.text(hx + 0.18, 1.44, 3.48, 0.30, hl, size=12.0, color=C_MUTED, bold=True, align="ctr")
        s11.text(hx + 0.18, 1.78, 3.48, 0.64, hv, size=32.0, color=hcol, bold=True, align="ctr")
        s11.text(hx + 0.18, 2.48, 3.48, 0.32, hs, size=11.0, color=C_TEXT, bold=True, align="ctr")

    # Bottom 2 Clean Keyword Boxes: 배운 점 vs 다음 단계
    s11.rect(0.65, 3.24, 5.85, 2.76, fill=C_WHITE, line=C_BLUE_MID, line_pt=1.2, rounded=True, radius_adj=3500)
    s11.pill(0.90, 3.44, 2.15, 0.38, "핵심 배운 점", fill=C_BLUE_MID, size=12.0)
    learned = [
        "1. 도메인 실측 기반 안전 증강 (Data-Centric)",
        "2. 동종보다 강한 이기종 앙상블 시너지",
        "3. 3클래스 · 해부학 후처리 · 무누수 검증",
    ]
    for i, txt in enumerate(learned):
        s11.text(0.95, 4.02 + i * 0.60, 5.30, 0.44, txt, size=13.5, color=C_BLACK, bold=True)

    s11.rect(6.83, 3.24, 5.85, 2.76, fill=C_WHITE, line=C_GREEN, line_pt=1.2, rounded=True, radius_adj=3500)
    s11.pill(7.08, 3.44, 2.85, 0.38, "다음 단계 (시간이 더 있었다면)", fill=C_GREEN, size=11.5)
    nexts = [
        "1. 모델D (2-Stage ROI) 4모델 최종 통합",
        "2. 5-Fold 교차검증 · 외부 병원 일반화 검증",
        "3. 2.5D 시계열 영상 분할 · ONNX 경량 배포",
    ]
    for i, txt in enumerate(nexts):
        s11.text(7.13, 4.02 + i * 0.60, 5.30, 0.44, txt, size=13.5, color=C_BLACK, bold=True)

    s11.banner([
        ("도메인 안전 증강 + 이기종 앙상블 + 임상 웹 앱", True),
        ("으로 ", False), ("심장초음파 자동 정량화 파이프라인 완성", True),
    ])
    slides.append(s11)

    # =========================================================================
    # SLIDE 12: 11. 참고자료 및 사용 도구 (Exact Professor Slide 11 Style!)
    # =========================================================================
    s12 = Slide(12, total_main)
    s12.header("11. 참고자료 및 사용 도구")

    refs = [
        "1. Leclerc, S. et al. Deep Learning for Segmentation using an Open Large-Scale Dataset in 2D Echocardiography (CAMUS). IEEE TMI, 2019.",
        "2. Isensee, F. et al. nnU-Net: a self-configuring method for deep learning-based biomedical image segmentation. Nature Methods, 2021.",
        "3. Isensee, F. et al. nnU-Net Revisited: A Call for Rigorous Validation in 3D Medical Image Segmentation (ResEnc-M). MICCAI, 2024.",
        "4. Ronneberger, O. et al. U-Net (MICCAI 2015) · Liu, Z. et al. ConvNeXt (CVPR 2022) · Dai, Z. et al. CoAtNet (NeurIPS 2021).",
        "5. McDonagh, T. A. et al. 2021 ESC Guidelines for the diagnosis and treatment of acute and chronic heart failure. Eur. Heart J., 2021.",
        "6. Lang, R. M. et al. Recommendations for Cardiac Chamber Quantification by Echocardiography (Biplane Simpson). JASE, 2015.",
    ]
    for i, rtxt in enumerate(refs):
        s12.text(0.75, 1.24 + i * 0.64, 11.83, 0.56, rtxt, size=12.0, color=C_TEXT, line_pct=125)

    # Clean Tool Strip at Bottom
    s12.rect(0.75, 5.36, 11.83, 1.38, fill=C_GRAY_LIGHT, line=C_BORDER, line_pt=1.0, rounded=True, radius_adj=4000)
    s12.text(1.00, 5.50, 11.30, 0.34, "사용한 도구 · 라이브러리 · AI 코딩 도구", size=13.5, color=C_BLACK, bold=True)
    s12.text(
        1.00, 5.90, 11.30, 0.72,
        "• 프레임워크 / 라이브러리 : PyTorch 2.16 · nnU-Net v2 · timm · segmentation-models-pytorch · NiBabel · SciPy · Streamlit\n"
        "• AI 코딩 도구 / 환경 : Google Antigravity (코드 · 누수 감사 · 웹앱 · 발표자료 구현 보조)  |  WSL2 Ubuntu · RTX 4060 (8GB)",
        size=11.5, color=C_TEXT, line_pct=140,
    )
    slides.append(s12)

    # =========================================================================
    # SLIDE 13: 백업 슬라이드 1 (Q&A 대비 — 모델 상세 스펙)
    # =========================================================================
    s13 = Slide(13, total_main, is_backup=True)
    s13.header("백업 슬라이드 1 — 모델 A·B·C·D 상세 하이퍼파라미터")
    s13.table(
        0.65, 1.30, 12.03, 5.10,
        headers=["모델", "아키텍처 / 백본", "입력 크기", "손실 함수", "학습 설정", "Fold 0 결과"],
        rows=[
            ["모델 A\n(완료)", "nnU-Net v2 ResEnc-M\n(7단계, Scratch)", "448 × 512 패치\n슬라이딩 윈도우", "6단계 Deep Sup\nSoft Dice + CE", "250ep · bs=6\nSGD(0.01) · PolyLR", "LV 94.44% (v2)\nMean3 91.38%"],
            ["모델 B\n(완료)", "nnU-Net v2 ResEnc-M\n(심장 도메인 최적화)", "448 × 512 패치\n슬라이딩 윈도우", "6단계 Deep Sup\nSoft Dice + CE", "250ep · bs=6 · wd=5e-5\n반전 OFF · ±25°", "LV 94.26% (v2)\nT=1.8 보정 결합"],
            ["모델 C\n(완료)", "smp.Unet +\nConvNeXt-S (IN22K)", "448 × 448\nFull-FOV Letterbox", "BatchFgDiceCE +\n0.5 KP + 0.3 SDF", "65ep · bs=8 · AdamW\nCosine · 5-View TTA", "LV 94.29% (0% PP)\nHD95 3.41mm"],
            ["모델 D\n(학습중)", "UNet++ + scSE +\nCoAtNet-2 (Hybrid)", "384 × 384\n2-Stage Heart-ROI", "Dice + CE +\n3-KP + LV SDF", "40ep · bs=4×2 · FP16\nModel EMA · 5-TTA", "Ep 1: 92.37%\n(진행 중)"],
            ["최종 1위\nA+B+C+TTA", "35 : 25(T=1.8) : 40\n소프트 보팅 앙상블", "패치 + Full-FOV\n5-View 안전 TTA", "확률 앙상블 +\nv2 해부학 후처리", "추가 학습 0초\n추론 반전 OFF", "LV 94.58% (Med 95.43)\nEF MAE 3.47%p"],
        ],
        col_widths=[1.35, 2.25, 1.95, 2.15, 2.28, 2.05],
        font_size=9.5,
        highlight_rows={4},
        aligns=["ctr", "l", "ctr", "l", "l", "ctr"],
    )
    slides.append(s13)

    # =========================================================================
    # SLIDE 14: 백업 슬라이드 2 (Q&A 대비 — 누수 감사 & 증강 실측 근거)
    # =========================================================================
    s14 = Slide(14, total_main, is_backup=True)
    s14.header("백업 슬라이드 2 — 데이터 누수 감사 & 심장 증강 실측 근거")

    s14.rect(0.65, 1.30, 5.80, 5.20, fill=C_GRAY_LIGHT, line=C_BORDER, rounded=True, radius_adj=3000)
    s14.pill(0.90, 1.52, 2.95, 0.40, "데이터 누수 4중 전수 감사", fill=C_GREEN, size=11.5)
    audits = [
        "1. 5-Fold 환자 분할 겹침 : 0명 (splits_final.json)",
        "2. 2,000장 SHA-256 해시 : 코드 누수 0건\n   (CAMUS 원본 중복 1쌍 0033/0068 발견 · 영향 0.00004)",
        "3. 전문의 라벨 일치 한계선 : 95.82% 실증\n   (본 시스템 중앙값 95.43% — 인간 한계 근접)",
        "4. 타 Split 모델(팀원 2) 76% 환자 겹침 차단\n   → 공식 400장 검증에서 엄격히 제외",
    ]
    for i, a in enumerate(audits):
        s14.text(0.92, 2.15 + i * 1.05, 5.28, 0.90, a, size=11.5, color=C_TEXT, bold=False, line_pct=135)

    s14.rect(6.88, 1.30, 5.80, 5.20, fill=C_GRAY_LIGHT, line=C_BORDER, rounded=True, radius_adj=3000)
    s14.pill(7.13, 1.52, 2.95, 0.40, "CAMUS 2,000장 증강 실측", fill=C_BLUE, size=11.5)
    meas = [
        "1. 좌우 위치 편향 : 4CH 85.0%가 LV 우측 위치\n   → 좌우·상하 반전 100% 금지 (학습 + 추론)",
        "2. 좌심실 기울기 : 93.8%가 ±25° 이내 분포\n   → ±180° 낭비 제거, ±25°(B) / ±15°(C) 최적화",
        "3. 밝기 극성 : 200/200 (100%) 심근(103.6) > 혈액(69.3)\n   → 반전 감마(invert_image) 제거로 물리성 보존",
        "4. half_sequence_gt : 수동 GT와 0/40 일치 (평균 654px 차)\n   → 학습 제외, 순수 수동 GT 2,000장만 사용",
    ]
    for i, m in enumerate(meas):
        s14.text(7.15, 2.15 + i * 1.05, 5.28, 0.90, m, size=11.5, color=C_TEXT, bold=False, line_pct=135)
    slides.append(s14)

    return slides, media


def write_pptx(slides: List[Slide], media: Dict[str, bytes], out_path: Path) -> None:
    n = len(slides)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    slide_overrides = "".join(
        f'<Override PartName="/ppt/slides/slide{i}.xml" ContentType="application/vnd.openxmlformats-officedocument.presentationml.slide+xml"/>'
        for i in range(1, n + 1)
    )
    content_types = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">'
        '<Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>'
        '<Default Extension="xml" ContentType="application/xml"/>'
        '<Default Extension="png" ContentType="image/png"/>'
        '<Default Extension="jpg" ContentType="image/jpeg"/>'
        '<Default Extension="jpeg" ContentType="image/jpeg"/>'
        '<Override PartName="/docProps/core.xml" ContentType="application/vnd.openxmlformats-package.core-properties+xml"/>'
        '<Override PartName="/docProps/app.xml" ContentType="application/vnd.openxmlformats-officedocument.extended-properties+xml"/>'
        '<Override PartName="/ppt/presentation.xml" ContentType="application/vnd.openxmlformats-officedocument.presentationml.presentation.main+xml"/>'
        '<Override PartName="/ppt/presProps.xml" ContentType="application/vnd.openxmlformats-officedocument.presentationml.presProps+xml"/>'
        '<Override PartName="/ppt/viewProps.xml" ContentType="application/vnd.openxmlformats-officedocument.presentationml.viewProps+xml"/>'
        '<Override PartName="/ppt/tableStyles.xml" ContentType="application/vnd.openxmlformats-officedocument.presentationml.tableStyles+xml"/>'
        '<Override PartName="/ppt/slideMasters/slideMaster1.xml" ContentType="application/vnd.openxmlformats-officedocument.presentationml.slideMaster+xml"/>'
        '<Override PartName="/ppt/slideLayouts/slideLayout1.xml" ContentType="application/vnd.openxmlformats-officedocument.presentationml.slideLayout+xml"/>'
        '<Override PartName="/ppt/theme/theme1.xml" ContentType="application/vnd.openxmlformats-officedocument.theme+xml"/>'
        f"{slide_overrides}"
        "</Types>"
    )

    root_rels = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
        '<Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/officeDocument" Target="ppt/presentation.xml"/>'
        '<Relationship Id="rId2" Type="http://schemas.openxmlformats.org/package/2006/relationships/metadata/core-properties" Target="docProps/core.xml"/>'
        '<Relationship Id="rId3" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/extended-properties" Target="docProps/app.xml"/>'
        "</Relationships>"
    )

    core_props = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<cp:coreProperties xmlns:cp="http://schemas.openxmlformats.org/package/2006/metadata/core-properties" '
        'xmlns:dc="http://purl.org/dc/elements/1.1/">'
        "<dc:title>Deep Learning을 활용한 심장초음파 정량화 기술개발 (CardioVision)</dc:title>"
        "<dc:creator>CardioVision Team</dc:creator>"
        "</cp:coreProperties>"
    )

    app_props = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<Properties xmlns="http://schemas.openxmlformats.org/officeDocument/2006/extended-properties">'
        "<Application>Microsoft Office PowerPoint</Application>"
        f"<Slides>{n}</Slides>"
        "<PresentationFormat>Widescreen</PresentationFormat>"
        "</Properties>"
    )

    pres_props = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<p:presentationPr xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main" '
        'xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships" '
        'xmlns:p="http://schemas.openxmlformats.org/presentationml/2006/main"/>'
    )

    view_props = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<p:viewPr xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main" '
        'xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships" '
        'xmlns:p="http://schemas.openxmlformats.org/presentationml/2006/main">'
        '<p:normalViewPr><p:restoredLeft sz="15620"/><p:restoredTop sz="94660"/></p:normalViewPr>'
        '<p:slideViewPr><p:cSldViewPr><p:cViewPr varScale="1"><p:scale><a:sx n="100" d="100"/><a:sy n="100" d="100"/></p:scale><p:origin x="0" y="0"/></p:cViewPr></p:cSldViewPr></p:slideViewPr>'
        "</p:viewPr>"
    )

    table_styles = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<a:tblStyleLst xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main" def="{5C22544A-7EE6-4342-B048-85BDC9FD1C3A}"/>'
    )

    sld_ids = "".join(f'<p:sldId id="{255 + i}" r:id="rId{i + 1}"/>' for i in range(1, n + 1))
    presentation_xml = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<p:presentation xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main" '
        'xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships" '
        'xmlns:p="http://schemas.openxmlformats.org/presentationml/2006/main">'
        '<p:sldMasterIdLst><p:sldMasterId id="2147483648" r:id="rId1"/></p:sldMasterIdLst>'
        f"<p:sldIdLst>{sld_ids}</p:sldIdLst>"
        f'<p:sldSz cx="{SLIDE_W}" cy="{SLIDE_H}"/>'
        f'<p:notesSz cx="{SLIDE_H}" cy="{SLIDE_W}"/>'
        "</p:presentation>"
    )

    pres_rels = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
        '<Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/slideMaster" Target="slideMasters/slideMaster1.xml"/>'
        + "".join(
            f'<Relationship Id="rId{i + 1}" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/slide" Target="slides/slide{i}.xml"/>'
            for i in range(1, n + 1)
        )
        + f'<Relationship Id="rId{n + 2}" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/presProps" Target="presProps.xml"/>'
        + f'<Relationship Id="rId{n + 3}" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/viewProps" Target="viewProps.xml"/>'
        + f'<Relationship Id="rId{n + 4}" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/tableStyles" Target="tableStyles.xml"/>'
        + "</Relationships>"
    )

    slide_master_xml = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<p:sldMaster xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main" '
        'xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships" '
        'xmlns:p="http://schemas.openxmlformats.org/presentationml/2006/main">'
        "<p:cSld>"
        '<p:bg><p:bgPr><a:solidFill><a:srgbClr val="FFFFFF"/></a:solidFill><a:effectLst/></p:bgPr></p:bg>'
        "<p:spTree>"
        '<p:nvGrpSpPr><p:cNvPr id="1" name=""/><p:cNvGrpSpPr/><p:nvPr/></p:nvGrpSpPr>'
        '<p:grpSpPr><a:xfrm><a:off x="0" y="0"/><a:ext cx="0" cy="0"/><a:chOff x="0" y="0"/><a:chExt cx="0" cy="0"/></a:xfrm></p:grpSpPr>'
        "</p:spTree></p:cSld>"
        '<p:clrMap bg1="lt1" tx1="dk1" bg2="lt2" tx2="dk2" accent1="accent1" accent2="accent2" accent3="accent3" accent4="accent4" accent5="accent5" accent6="accent6" hlink="hlink" folHlink="folHlink"/>'
        '<p:sldLayoutIdLst><p:sldLayoutId id="2147483649" r:id="rId1"/></p:sldLayoutIdLst>'
        "<p:txStyles><p:titleStyle/><p:bodyStyle/><p:otherStyle/></p:txStyles>"
        "</p:sldMaster>"
    )

    slide_master_rels = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
        '<Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/slideLayout" Target="../slideLayouts/slideLayout1.xml"/>'
        '<Relationship Id="rId2" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/theme" Target="../theme/theme1.xml"/>'
        "</Relationships>"
    )

    slide_layout_xml = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<p:sldLayout xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main" '
        'xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships" '
        'xmlns:p="http://schemas.openxmlformats.org/presentationml/2006/main" type="blank" preserve="1">'
        '<p:cSld name="Blank"><p:spTree>'
        '<p:nvGrpSpPr><p:cNvPr id="1" name=""/><p:cNvGrpSpPr/><p:nvPr/></p:nvGrpSpPr>'
        '<p:grpSpPr><a:xfrm><a:off x="0" y="0"/><a:ext cx="0" cy="0"/><a:chOff x="0" y="0"/><a:chExt cx="0" cy="0"/></a:xfrm></p:grpSpPr>'
        "</p:spTree></p:cSld>"
        '<p:clrMapOvr><a:masterClrMapping/></p:clrMapOvr>'
        "</p:sldLayout>"
    )

    slide_layout_rels = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
        '<Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/slideMaster" Target="../slideMasters/slideMaster1.xml"/>'
        "</Relationships>"
    )

    theme_xml = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<a:theme xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main" name="CardioVision Clean">'
        "<a:themeElements>"
        '<a:clrScheme name="CardioVision">'
        '<a:dk1><a:srgbClr val="111827"/></a:dk1><a:lt1><a:srgbClr val="FFFFFF"/></a:lt1>'
        '<a:dk2><a:srgbClr val="3F5165"/></a:dk2><a:lt2><a:srgbClr val="F8FAFC"/></a:lt2>'
        '<a:accent1><a:srgbClr val="2563EB"/></a:accent1><a:accent2><a:srgbClr val="059669"/></a:accent2>'
        '<a:accent3><a:srgbClr val="FFC000"/></a:accent3><a:accent4><a:srgbClr val="DC2626"/></a:accent4>'
        '<a:accent5><a:srgbClr val="4E89C8"/></a:accent5><a:accent6><a:srgbClr val="0EA5E9"/></a:accent6>'
        '<a:hlink><a:srgbClr val="2563EB"/></a:hlink><a:folHlink><a:srgbClr val="64748B"/></a:folHlink>'
        "</a:clrScheme>"
        '<a:fontScheme name="CardioVision">'
        f'<a:majorFont><a:latin typeface="{FONT_MAIN}"/><a:ea typeface="{FONT_MAIN}"/><a:cs typeface="{FONT_MAIN}"/></a:majorFont>'
        f'<a:minorFont><a:latin typeface="{FONT_MAIN}"/><a:ea typeface="{FONT_MAIN}"/><a:cs typeface="{FONT_MAIN}"/></a:minorFont>'
        "</a:fontScheme>"
        '<a:fmtScheme name="CardioVision">'
        '<a:fillStyleLst><a:solidFill><a:schemeClr val="phClr"/></a:solidFill><a:solidFill><a:schemeClr val="phClr"/></a:solidFill><a:solidFill><a:schemeClr val="phClr"/></a:solidFill></a:fillStyleLst>'
        '<a:lnStyleLst><a:ln w="9525"><a:solidFill><a:schemeClr val="phClr"/></a:solidFill></a:ln><a:ln w="19050"><a:solidFill><a:schemeClr val="phClr"/></a:solidFill></a:ln><a:ln w="28575"><a:solidFill><a:schemeClr val="phClr"/></a:solidFill></a:ln></a:lnStyleLst>'
        '<a:effectStyleLst><a:effectStyle><a:effectLst/></a:effectStyle><a:effectStyle><a:effectLst/></a:effectStyle><a:effectStyle><a:effectLst/></a:effectStyle></a:effectStyleLst>'
        '<a:bgFillStyleLst><a:solidFill><a:schemeClr val="phClr"/></a:solidFill><a:solidFill><a:schemeClr val="phClr"/></a:solidFill><a:solidFill><a:schemeClr val="phClr"/></a:solidFill></a:bgFillStyleLst>'
        "</a:fmtScheme>"
        "</a:themeElements></a:theme>"
    )

    xml_files: Dict[str, str] = {
        "[Content_Types].xml": content_types,
        "_rels/.rels": root_rels,
        "docProps/core.xml": core_props,
        "docProps/app.xml": app_props,
        "ppt/presentation.xml": presentation_xml,
        "ppt/_rels/presentation.xml.rels": pres_rels,
        "ppt/presProps.xml": pres_props,
        "ppt/viewProps.xml": view_props,
        "ppt/tableStyles.xml": table_styles,
        "ppt/slideMasters/slideMaster1.xml": slide_master_xml,
        "ppt/slideMasters/_rels/slideMaster1.xml.rels": slide_master_rels,
        "ppt/slideLayouts/slideLayout1.xml": slide_layout_xml,
        "ppt/slideLayouts/_rels/slideLayout1.xml.rels": slide_layout_rels,
        "ppt/theme/theme1.xml": theme_xml,
    }
    for i, s in enumerate(slides, 1):
        xml_files[f"ppt/slides/slide{i}.xml"] = s.to_slide_xml()
        xml_files[f"ppt/slides/_rels/slide{i}.xml.rels"] = s.to_rels_xml()

    for name, content in xml_files.items():
        ET.fromstring(content.encode("utf-8"))

    with zipfile.ZipFile(out_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for name, content in xml_files.items():
            zf.writestr(name, content.encode("utf-8"))
        for mname, mbytes in media.items():
            zf.writestr(f"ppt/media/{mname}", mbytes)

    print(f"Built visual-first PPTX ({n} slides, {len(media)} media) -> {out_path} ({out_path.stat().st_size / 1024:.1f} KB)")


def main() -> None:
    imgs = load_real_images()
    slides, media = build_deck(imgs)
    write_pptx(slides, media, OUT_PPTX)


if __name__ == "__main__":
    main()
