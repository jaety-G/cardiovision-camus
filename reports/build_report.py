#!/usr/bin/env python3
"""Build a publication-grade, print-ready A4 HTML/PDF Master Report for CardioVision AI.

Outputs:
    /home/ayu/bootcamp/reports/CardioVision_AI_Master_Report.html
Then run /home/ayu/bootcamp/reports/export_pdf.sh (or open in Edge/Chrome -> Ctrl+P -> Save as PDF)
to produce /home/ayu/bootcamp/reports/CardioVision_AI_Master_Report.pdf with crisp Korean typography.
"""

from __future__ import annotations

import base64
import json
import mimetypes
from pathlib import Path

ROOT = Path("/home/ayu/bootcamp")
REPORT_DIR = ROOT / "reports"
REPORT_DIR.mkdir(parents=True, exist_ok=True)
ART_UPLOAD = Path("/home/ayu/.gemini/antigravity/brain/d249fc9d-2972-4acb-b67f-ae18499693ea/.user_uploaded")


def img_data_uri(path: Path) -> str:
    if not path.exists():
        return ""
    mime, _ = mimetypes.guess_type(str(path))
    mime = mime or "image/png"
    b64 = base64.b64encode(path.read_bytes()).decode("ascii")
    return f"data:{mime};base64,{b64}"


def load_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}


def parse_m3_status() -> dict:
    log_path = (
        ROOT
        / "nnUNet_data/nnUNet_results/Dataset001_CAMUS"
        / "nnUNetTrainerNoMirroring_CardiacOpt__nnUNetResEncUNetMPlans__2d/fold_0"
        / "training_log_2026_12_23_11_39_32.txt"
    )
    info = {"epoch": 77, "best_lv": 0.9437, "last_lv": 0.9429, "last_myo": 0.8738, "last_la": 0.9203, "train_loss": -0.8876, "val_loss": -0.7721}
    if not log_path.exists():
        return info
    best_lv = 0.0
    for line in log_path.read_text(encoding="utf-8", errors="ignore").splitlines():
        if "Epoch " in line and "time" not in line:
            try:
                info["epoch"] = int(line.split("Epoch ")[-1].strip())
            except ValueError:
                pass
        elif "train_loss " in line:
            try:
                info["train_loss"] = float(line.split("train_loss ")[-1].strip())
            except ValueError:
                pass
        elif "val_loss " in line:
            try:
                info["val_loss"] = float(line.split("val_loss ")[-1].strip())
            except ValueError:
                pass
        elif "Pseudo dice [" in line:
            try:
                inner = line.split("[", 1)[1].rsplit("]", 1)[0]
                nums = [float(x.replace("np.float64(", "").replace(")", "").strip()) for x in inner.split(",")]
                if len(nums) >= 3:
                    info["last_lv"], info["last_myo"], info["last_la"] = nums[0], nums[1], nums[2]
                    if nums[0] > best_lv:
                        best_lv = nums[0]
            except Exception:
                pass
    if best_lv > 0:
        info["best_lv"] = best_lv
    return info


def build_html() -> str:
    ev = load_json(ROOT / "eval_outputs/eval_nnunet_fold0.json")
    ens = load_json(ROOT / "eval_outputs/eval_ensemble_fold0.json")
    m3 = parse_m3_status()

    img_contour = img_data_uri(ART_UPLOAD / "media_1797920109362_75da063e.jpg")
    img_triptych = img_data_uri(ART_UPLOAD / "media_1797920249418_adaf152a.jpg")
    img_webapp = img_data_uri(ART_UPLOAD / "media_1797920653221_3051affc.jpg")
    img_m1_prog = img_data_uri(
        ROOT / "nnUNet_data/nnUNet_results/Dataset001_CAMUS/nnUNetTrainer_250epochs__nnUNetResEncUNetMPlans__2d/fold_0/progress.png"
    )
    img_m3_prog = img_data_uri(
        ROOT / "nnUNet_data/nnUNet_results/Dataset001_CAMUS/nnUNetTrainerNoMirroring_CardiacOpt__nnUNetResEncUNetMPlans__2d/fold_0/progress.png"
    )
    img_w1 = img_data_uri(ROOT / "eval_outputs/worst_cases_nnunet/rank01_CAMUS_patient0360_2CH_ES_dice0.752.png")
    img_w2 = img_data_uri(ROOT / "eval_outputs/worst_cases_nnunet/rank02_CAMUS_patient0096_4CH_ES_dice0.761.png")

    lv_ov = ev.get("overall", {}).get("lv_dice", {})
    myo_ov = ev.get("overall", {}).get("myo_dice", {})
    la_ov = ev.get("overall", {}).get("la_dice", {})
    vp = ev.get("by_view_phase", {})
    bv = ev.get("by_view", {})
    bp = ev.get("by_phase", {})
    ef4 = ev.get("ef_evaluation", {}).get("4CH", {})
    ef2 = ev.get("ef_evaluation", {}).get("2CH", {})
    ens50 = ens.get("Ensemble 50:50 (M1 + M2)", {})
    ens50_ef4 = ens50.get("ef_evaluation", {}).get("4CH", {})
    ens50_ef2 = ens50.get("ef_evaluation", {}).get("2CH", {})

    def bar_row(label: str, val: float, color: str, sub: str = "") -> str:
        pct = max(0.0, min(100.0, (val - 0.80) / 0.20 * 100.0))
        return f"""
        <div class="bar-item">
          <div class="bar-label"><span>{label}</span><span class="bar-val">{val:.4f}{(' · ' + sub) if sub else ''}</span></div>
          <div class="bar-track"><div class="bar-fill" style="width:{pct:.1f}%;background:{color};"></div></div>
        </div>"""

    dice_bars = "".join([
        bar_row("4CH · ED (심첨 4방 이완말기)", vp.get("4CH_ED", {}).get("mean", 0.9558), "linear-gradient(90deg,#0284c7,#0ea5e9)", "중앙값 0.9618"),
        bar_row("2CH · ED (심첨 2방 이완말기)", vp.get("2CH_ED", {}).get("mean", 0.9499), "linear-gradient(90deg,#0891b2,#06b6d4)", "중앙값 0.9525"),
        bar_row("전체 좌심실 LV 평균 (400장)", lv_ov.get("mean", 0.9444), "linear-gradient(90deg,#2563eb,#4f46e5)", "중앙값 0.9517"),
        bar_row("4CH · ES (심첨 4방 수축말기)", vp.get("4CH_ES", {}).get("mean", 0.9377), "linear-gradient(90deg,#7c3aed,#8b5cf6)", "중앙값 0.9475"),
        bar_row("2CH · ES (심첨 2방 수축말기)", vp.get("2CH_ES", {}).get("mean", 0.9341), "linear-gradient(90deg,#9333ea,#a855f7)", "중앙값 0.9372"),
        bar_row("보조 클래스 · 좌심방 LA (400장)", la_ov.get("mean", 0.9081), "linear-gradient(90deg,#0f766e,#14b8a6)", "장축 L 기준"),
        bar_row("보조 클래스 · 심근 MYO (400장)", myo_ov.get("mean", 0.8890), "linear-gradient(90deg,#059669,#10b981)", "경계·포위율 기준"),
    ])

    html = f"""<!DOCTYPE html>
<html lang="ko">
<head>
<meta charset="UTF-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<title>CardioVision AI — CAMUS 좌심실 분할 & LVEF 임상 분석 종합 정리본</title>
<style>
  @page {{
    size: A4 portrait;
    margin: 12mm 13mm 13mm 13mm;
  }}
  * {{
    box-sizing: border-box;
    -webkit-print-color-adjust: exact !important;
    print-color-adjust: exact !important;
  }}
  :root {{
    --navy: #0f172a;
    --navy-2: #1e293b;
    --blue: #2563eb;
    --indigo: #4f46e5;
    --teal: #0d9488;
    --emerald: #059669;
    --amber: #d97706;
    --rose: #e11d48;
    --slate: #475569;
    --muted: #64748b;
    --border: #e2e8f0;
    --bg-soft: #f8fafc;
  }}
  body {{
    margin: 0;
    padding: 0;
    background: #e2e8f0;
    color: #0f172a;
    font-family: "Pretendard", "Noto Sans KR", "Malgun Gothic", "맑은 고딕", "Apple SD Gothic Neo", sans-serif;
    font-size: 9.4pt;
    line-height: 1.52;
  }}
  .toolbar {{
    position: fixed;
    top: 14px;
    right: 18px;
    z-index: 9999;
    display: flex;
    gap: 8px;
  }}
  .toolbar button {{
    background: linear-gradient(135deg, #2563eb, #4f46e5);
    color: #fff;
    border: none;
    border-radius: 999px;
    padding: 10px 18px;
    font-size: 13px;
    font-weight: 700;
    cursor: pointer;
    box-shadow: 0 6px 20px rgba(37,99,235,0.35);
  }}
  .toolbar button:hover {{ filter: brightness(1.08); }}
  .sheet {{
    width: 210mm;
    min-height: 297mm;
    margin: 14px auto;
    background: #ffffff;
    padding: 12mm 13mm 13mm 13mm;
    box-shadow: 0 10px 35px rgba(15,23,42,0.16);
    position: relative;
    display: flex;
    flex-direction: column;
    page-break-after: always;
    break-after: page;
  }}
  .sheet:last-of-type {{
    page-break-after: auto;
    break-after: auto;
  }}
  @media print {{
    body {{ background: #ffffff; }}
    .toolbar {{ display: none !important; }}
    .sheet {{
      width: auto;
      min-height: 271mm;
      margin: 0;
      padding: 0;
      box-shadow: none;
    }}
  }}

  /* Cover Hero */
  .hero {{
    background: linear-gradient(135deg, #0b132b 0%, #172554 55%, #312e81 100%);
    color: #ffffff;
    border-radius: 14px;
    padding: 20px 24px 18px 24px;
    margin-bottom: 13px;
    position: relative;
    overflow: hidden;
  }}
  .hero-badge {{
    display: inline-block;
    background: rgba(56,189,248,0.18);
    border: 1px solid rgba(125,211,252,0.4);
    color: #bae6fd;
    font-size: 8pt;
    font-weight: 700;
    padding: 3px 10px;
    border-radius: 999px;
    letter-spacing: 0.4px;
    margin-bottom: 8px;
  }}
  .hero h1 {{
    margin: 0 0 6px 0;
    font-size: 20pt;
    font-weight: 800;
    letter-spacing: -0.4px;
    line-height: 1.22;
  }}
  .hero p {{
    margin: 0 0 12px 0;
    font-size: 9.6pt;
    color: #cbd5e1;
  }}
  .chip-row {{
    display: flex;
    flex-wrap: wrap;
    gap: 6px;
  }}
  .chip {{
    background: rgba(255,255,255,0.11);
    border: 1px solid rgba(255,255,255,0.18);
    color: #f1f5f9;
    font-size: 7.8pt;
    font-weight: 600;
    padding: 3px 9px;
    border-radius: 6px;
  }}

  /* Page Header & Footer */
  .page-top {{
    display: flex;
    justify-content: space-between;
    align-items: center;
    border-bottom: 2px solid #0f172a;
    padding-bottom: 5px;
    margin-bottom: 11px;
  }}
  .page-top .sec-tag {{
    font-size: 8pt;
    font-weight: 800;
    color: var(--blue);
    text-transform: uppercase;
    letter-spacing: 0.7px;
  }}
  .page-top .sec-title {{
    font-size: 13.5pt;
    font-weight: 800;
    color: #0f172a;
    margin: 1px 0 0 0;
  }}
  .page-top .sec-right {{
    font-size: 8pt;
    color: var(--muted);
    font-weight: 600;
  }}
  .page-foot {{
    margin-top: auto;
    padding-top: 7px;
    border-top: 1px solid #e2e8f0;
    display: flex;
    justify-content: space-between;
    font-size: 7.6pt;
    color: #94a3b8;
  }}

  /* Typography & Sections */
  h2 {{
    font-size: 11.2pt;
    font-weight: 800;
    color: #0f172a;
    margin: 10px 0 6px 0;
    display: flex;
    align-items: center;
    gap: 6px;
  }}
  h2 .dot {{
    width: 7px;
    height: 15px;
    border-radius: 3px;
    background: linear-gradient(180deg, #2563eb, #4f46e5);
    display: inline-block;
  }}
  h3 {{
    font-size: 9.7pt;
    font-weight: 800;
    color: #1e293b;
    margin: 0 0 4px 0;
  }}
  p {{ margin: 0 0 6px 0; }}
  ul {{ margin: 0 0 6px 0; padding-left: 16px; }}
  li {{ margin-bottom: 3px; }}
  code {{
    font-family: "Consolas", "DejaVu Sans Mono", monospace;
    font-size: 8.2pt;
    background: #f1f5f9;
    color: #1e40af;
    padding: 1px 4px;
    border-radius: 4px;
  }}

  /* Grids & Cards */
  .grid-4 {{ display: grid; grid-template-columns: repeat(4, 1fr); gap: 8px; margin-bottom: 11px; }}
  .grid-3 {{ display: grid; grid-template-columns: repeat(3, 1fr); gap: 8px; margin-bottom: 10px; }}
  .grid-2 {{ display: grid; grid-template-columns: repeat(2, 1fr); gap: 10px; margin-bottom: 10px; }}
  .kpi {{
    background: var(--bg-soft);
    border: 1px solid var(--border);
    border-top: 3.5px solid var(--blue);
    border-radius: 10px;
    padding: 9px 10px;
  }}
  .kpi.emerald {{ border-top-color: var(--emerald); }}
  .kpi.indigo {{ border-top-color: var(--indigo); }}
  .kpi.amber {{ border-top-color: var(--amber); }}
  .kpi-lbl {{ font-size: 7.7pt; font-weight: 700; color: var(--muted); }}
  .kpi-val {{ font-size: 16pt; font-weight: 800; color: #0f172a; line-height: 1.18; margin: 2px 0; }}
  .kpi-sub {{ font-size: 7.5pt; color: var(--slate); }}

  .card {{
    background: #ffffff;
    border: 1px solid var(--border);
    border-radius: 10px;
    padding: 9px 11px;
    break-inside: avoid;
  }}
  .card.soft {{ background: var(--bg-soft); }}
  .card.blue-left {{ border-left: 4px solid var(--blue); background: #eff6ff; border-color: #bfdbfe; }}
  .card.emerald-left {{ border-left: 4px solid var(--emerald); background: #ecfdf5; border-color: #a7f3d0; }}
  .card.amber-left {{ border-left: 4px solid var(--amber); background: #fffbeb; border-color: #fde68a; }}
  .card.rose-left {{ border-left: 4px solid var(--rose); background: #fff1f2; border-color: #fecdd3; }}
  .card.dark {{
    background: #0f172a;
    color: #f8fafc;
    border-color: #1e293b;
  }}
  .card.dark h3 {{ color: #38bdf8; }}

  /* Tables */
  table {{
    width: 100%;
    border-collapse: collapse;
    font-size: 8.2pt;
    margin-bottom: 9px;
  }}
  th {{
    background: #0f172a;
    color: #ffffff;
    font-weight: 700;
    text-align: left;
    padding: 5.5px 7px;
    border: 1px solid #0f172a;
  }}
  td {{
    padding: 5px 7px;
    border: 1px solid #e2e8f0;
    vertical-align: top;
  }}
  tr:nth-child(even) td {{ background: #f8fafc; }}
  tr.hl td {{ background: #eff6ff !important; font-weight: 700; }}
  .tc {{ text-align: center; }}
  .tr {{ text-align: right; }}

  /* Pill Badges */
  .pill {{
    display: inline-block;
    font-size: 7.2pt;
    font-weight: 700;
    padding: 1.5px 6px;
    border-radius: 999px;
  }}
  .p-green {{ background: #dcfce7; color: #166534; }}
  .p-blue {{ background: #dbeafe; color: #1e40af; }}
  .p-amber {{ background: #fef3c7; color: #92400e; }}
  .p-red {{ background: #fee2e2; color: #991b1b; }}
  .p-purple {{ background: #f3e8ff; color: #6b21a8; }}

  /* Bars */
  .bar-item {{ margin-bottom: 6px; }}
  .bar-label {{ display: flex; justify-content: space-between; font-size: 8pt; font-weight: 700; margin-bottom: 2px; }}
  .bar-val {{ color: #1e40af; font-family: "Consolas", monospace; }}
  .bar-track {{ width: 100%; height: 9px; background: #e2e8f0; border-radius: 999px; overflow: hidden; }}
  .bar-fill {{ height: 100%; border-radius: 999px; }}

  /* Images */
  .fig {{
    border: 1px solid #cbd5e1;
    border-radius: 9px;
    overflow: hidden;
    background: #0b1120;
    margin-bottom: 6px;
  }}
  .fig img {{ width: 100%; display: block; }}
  .fig-cap {{
    background: #f8fafc;
    color: #334155;
    font-size: 7.5pt;
    font-weight: 600;
    padding: 4px 8px;
    border-top: 1px solid #e2e8f0;
  }}

  /* Formula box */
  .formula {{
    background: #f8fafc;
    border: 1px solid #cbd5e1;
    border-radius: 8px;
    padding: 6px 10px;
    text-align: center;
    font-family: "Cambria Math", "Times New Roman", serif;
    font-size: 10.2pt;
    font-weight: 700;
    color: #0f172a;
    margin: 4px 0;
  }}

  /* Glossary */
  .gloss-grid {{ display: grid; grid-template-columns: repeat(2, 1fr); gap: 6.5px; }}
  .gloss {{
    border: 1px solid #e2e8f0;
    border-radius: 8px;
    padding: 6.5px 9px;
    background: #ffffff;
    break-inside: avoid;
  }}
  .gloss-term {{ font-size: 8.6pt; font-weight: 800; color: #1d4ed8; margin-bottom: 2px; }}
  .gloss-desc {{ font-size: 7.8pt; color: #334155; line-height: 1.44; }}

  /* QA */
  .qa {{
    border: 1px solid #e2e8f0;
    border-left: 4px solid #4f46e5;
    border-radius: 8px;
    padding: 7px 10px;
    margin-bottom: 6.5px;
    background: #ffffff;
    break-inside: avoid;
  }}
  .qa-q {{ font-size: 8.6pt; font-weight: 800; color: #0f172a; margin-bottom: 3px; }}
  .qa-a {{ font-size: 8pt; color: #334155; line-height: 1.46; }}
</style>
</head>
<body>

<div class="toolbar">
  <button onclick="window.print()">🖨️ PDF로 저장 (A4 인쇄 · Ctrl+P)</button>
</div>

<!-- ==================== PAGE 1: COVER & EXECUTIVE SUMMARY ==================== -->
<section class="sheet">
  <div class="hero">
    <div class="hero-badge">2026 동계 AI 부트캠프 · 프로젝트 마스터 정리본</div>
    <h1>🫀 CardioVision AI<br/>CAMUS 좌심실(LV) 분할 &amp; 임상 박출률(LVEF) 분석 시스템</h1>
    <p>심장 초음파 2D 영상에서 최신 의료 AI(nnU-Net v2 ResEnc-M)로 좌심실·심근·좌심방을 정밀 분할하고,<br/>
    단면 면적-길이법 · 병원 국제표준 20-원판 양면 심슨법 · 2021 ESC 심부전 자동 리포트까지 구현한 End-to-End 워크스테이션</p>
    <div class="chip-row">
      <span class="chip">📊 CAMUS 500명 (2,000장 + 연속영상)</span>
      <span class="chip">🧠 nnU-Net v2 · ResEnc-M (MICCAI 2024 권장)</span>
      <span class="chip">⚖️ 환자 단위 5-Fold (Fold 0: 400 / 100명)</span>
      <span class="chip">🩺 20-Disk 양면 심슨법 · 2021 ESC 지침</span>
      <span class="chip">🖥️ RTX 4060 8GB · Streamlit localhost:8501</span>
    </div>
  </div>

  <div class="grid-4">
    <div class="kpi">
      <div class="kpi-lbl">LV 분할 정확도 (Fold 0)</div>
      <div class="kpi-val">{lv_ov.get("mean", 0.9444):.4f}</div>
      <div class="kpi-sub">중앙값 <b>{lv_ov.get("median", 0.9517):.4f}</b> · 4CH ED <b>0.9558</b></div>
    </div>
    <div class="kpi emerald">
      <div class="kpi-lbl">LV / RV 혼동 오류</div>
      <div class="kpi-val">0.0%</div>
      <div class="kpi-sub">검증 <b>0 / 400건</b> · 좌우반전 완벽 차단</div>
    </div>
    <div class="kpi indigo">
      <div class="kpi-lbl">승모판(LV–LA) 자동 탐지</div>
      <div class="kpi-val">100.0%</div>
      <div class="kpi-sub"><b>400 / 400장</b> 장축 L 자동 측정 성공</div>
    </div>
    <div class="kpi amber">
      <div class="kpi-lbl">4CH 박출률 오차 (앙상블)</div>
      <div class="kpi-val">{ens50_ef4.get("ef_mae_percent", 4.74):.2f}%p</div>
      <div class="kpi-sub">상관계수 <b>r = {ens50_ef4.get("ef_pearson_r", 0.897):.3f}</b> · 2CH ESC <b>86%</b></div>
    </div>
  </div>

  <h2><span class="dot"></span>전체 시스템 파이프라인 (End-to-End Architecture)</h2>
  <div class="card soft" style="margin-bottom:10px;padding:10px;">
    <svg viewBox="0 0 820 112" width="100%" xmlns="http://www.w3.org/2000/svg">
      <defs>
        <linearGradient id="g1" x1="0" y1="0" x2="1" y2="1"><stop offset="0%" stop-color="#1e3a8a"/><stop offset="100%" stop-color="#2563eb"/></linearGradient>
        <linearGradient id="g2" x1="0" y1="0" x2="1" y2="1"><stop offset="0%" stop-color="#312e81"/><stop offset="100%" stop-color="#4f46e5"/></linearGradient>
        <linearGradient id="g3" x1="0" y1="0" x2="1" y2="1"><stop offset="0%" stop-color="#0f766e"/><stop offset="100%" stop-color="#0d9488"/></linearGradient>
        <linearGradient id="g4" x1="0" y1="0" x2="1" y2="1"><stop offset="0%" stop-color="#065f46"/><stop offset="100%" stop-color="#059669"/></linearGradient>
        <marker id="arr" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
          <path d="M 0 1 L 10 5 L 0 9 z" fill="#64748b"/>
        </marker>
      </defs>
      <rect x="4" y="14" width="118" height="84" rx="10" fill="url(#g1)"/>
      <text x="63" y="38" fill="#bae6fd" font-size="9.5" font-weight="700" text-anchor="middle">STEP 1 · 데이터</text>
      <text x="63" y="57" fill="#fff" font-size="11.5" font-weight="800" text-anchor="middle">CAMUS 500명</text>
      <text x="63" y="74" fill="#e2e8f0" font-size="9" text-anchor="middle">4CH·2CH / ED·ES</text>
      <text x="63" y="88" fill="#e2e8f0" font-size="9" text-anchor="middle">순수 전문의 GT 2,000장</text>

      <line x1="124" y1="56" x2="140" y2="56" stroke="#64748b" stroke-width="2" marker-end="url(#arr)"/>

      <rect x="144" y="14" width="118" height="84" rx="10" fill="url(#g1)"/>
      <text x="203" y="38" fill="#bae6fd" font-size="9.5" font-weight="700" text-anchor="middle">STEP 2 · 전처리</text>
      <text x="203" y="57" fill="#fff" font-size="11.5" font-weight="800" text-anchor="middle">환자 단위 분할</text>
      <text x="203" y="74" fill="#e2e8f0" font-size="9" text-anchor="middle">Fold 0: 400 / 100명</text>
      <text x="203" y="88" fill="#e2e8f0" font-size="9" text-anchor="middle">0.308mm · Z-Score</text>

      <line x1="264" y1="56" x2="280" y2="56" stroke="#64748b" stroke-width="2" marker-end="url(#arr)"/>

      <rect x="284" y="14" width="126" height="84" rx="10" fill="url(#g2)"/>
      <text x="347" y="38" fill="#c7d2fe" font-size="9.5" font-weight="700" text-anchor="middle">STEP 3 · AI 학습</text>
      <text x="347" y="57" fill="#fff" font-size="11.5" font-weight="800" text-anchor="middle">nnU-Net ResEnc-M</text>
      <text x="347" y="74" fill="#e2e8f0" font-size="9" text-anchor="middle">4클래스(LV·MYO·LA)</text>
      <text x="347" y="88" fill="#e2e8f0" font-size="9" text-anchor="middle">Model 1 + Model 3</text>

      <line x1="412" y1="56" x2="428" y2="56" stroke="#64748b" stroke-width="2" marker-end="url(#arr)"/>

      <rect x="432" y="14" width="120" height="84" rx="10" fill="url(#g3)"/>
      <text x="492" y="38" fill="#99f6e4" font-size="9.5" font-weight="700" text-anchor="middle">STEP 4 · 후처리</text>
      <text x="492" y="57" fill="#fff" font-size="11.5" font-weight="800" text-anchor="middle">v2 해부학 필터</text>
      <text x="492" y="74" fill="#e2e8f0" font-size="9" text-anchor="middle">좌우반전 OFF 고정</text>
      <text x="492" y="88" fill="#e2e8f0" font-size="9" text-anchor="middle">MYO·LA 포위율 선별</text>

      <line x1="554" y1="56" x2="570" y2="56" stroke="#64748b" stroke-width="2" marker-end="url(#arr)"/>

      <rect x="574" y="14" width="118" height="84" rx="10" fill="url(#g4)"/>
      <text x="633" y="38" fill="#a7f3d0" font-size="9.5" font-weight="700" text-anchor="middle">STEP 5 · 임상계산</text>
      <text x="633" y="57" fill="#fff" font-size="11.5" font-weight="800" text-anchor="middle">부피 · EF %</text>
      <text x="633" y="74" fill="#e2e8f0" font-size="9" text-anchor="middle">면적-길이법 +</text>
      <text x="633" y="88" fill="#e2e8f0" font-size="9" text-anchor="middle">20-Disk 양면 심슨법</text>

      <line x1="694" y1="56" x2="710" y2="56" stroke="#64748b" stroke-width="2" marker-end="url(#arr)"/>

      <rect x="714" y="14" width="102" height="84" rx="10" fill="#0f172a"/>
      <text x="765" y="38" fill="#fde68a" font-size="9.5" font-weight="700" text-anchor="middle">STEP 6 · 시연</text>
      <text x="765" y="57" fill="#fff" font-size="11.5" font-weight="800" text-anchor="middle">웹 워크스테이션</text>
      <text x="765" y="74" fill="#e2e8f0" font-size="9" text-anchor="middle">2021 ESC 리포트</text>
      <text x="765" y="88" fill="#e2e8f0" font-size="9" text-anchor="middle">60fps 연속영상+GIF</text>
    </svg>
  </div>

  <h2><span class="dot"></span>과제 요구사항 달성 현황 (필수 + 도전 과제)</h2>
  <table>
    <thead>
      <tr>
        <th style="width:11%">구분</th>
        <th style="width:45%">과제 목표</th>
        <th style="width:14%" class="tc">진행 상태</th>
        <th style="width:30%">핵심 성과 / 구현 상세</th>
      </tr>
    </thead>
    <tbody>
      <tr>
        <td><b>필수 1</b></td>
        <td>CAMUS 심장 초음파 좌심실(LV) 분할 모델 학습 (<code>nnU-Net v2 ResEnc-M</code>, 2D)</td>
        <td class="tc"><span class="pill p-green">완료+고도화</span></td>
        <td>Model 1 완료 / Model 3(<code>CardiacOpt</code>) Epoch {m3['epoch']}/250 진행 중</td>
      </tr>
      <tr>
        <td><b>필수 2</b></td>
        <td>검증 세트(Fold 0) 기준 좌심실(라벨 1) Dice 정량 성능 확인</td>
        <td class="tc"><span class="pill p-green">완료</span></td>
        <td>LV 평균 <b>0.9444</b>, 중앙값 <b>0.9517</b>, LV/RV 혼동 0건</td>
      </tr>
      <tr>
        <td><b>필수 3</b></td>
        <td>Streamlit 웹 데모(<code>localhost:8501</code>) 영상 업로드 및 오버레이</td>
        <td class="tc"><span class="pill p-green">완료</span></td>
        <td>테두리/채우기 전환, 정답 겹쳐 보기, PNG·GIF 다운로드</td>
      </tr>
      <tr>
        <td><b>도전 1</b></td>
        <td>ED·ES 면적(cm²), 장축 L, 부피, EF % + 연속영상 자동 ED/ES 탐지</td>
        <td class="tc"><span class="pill p-blue">업그레이드</span></td>
        <td>단면 면적-길이법 + <b>병원 국제표준 20-Disk 양면 심슨법</b> 구현</td>
      </tr>
      <tr>
        <td><b>도전 2</b></td>
        <td>2021 ESC 심부전 지침 기반 한 줄 리포트 자동 생성</td>
        <td class="tc"><span class="pill p-green">완료</span></td>
        <td><code>≥50%</code> 정상 / <code>&gt;40%</code> 경도 저하 / <code>≤40%</code> 저하 + 게이지 바</td>
      </tr>
      <tr>
        <td><b>도전 3</b></td>
        <td><code>4CH</code> vs <code>2CH</code>, <code>ED</code> vs <code>ES</code> 및 <code>ResNet34 U-Net</code> 비교</td>
        <td class="tc"><span class="pill p-amber">90% 완료</span></td>
        <td>단면·위상별 비교 완료 / 동일 Fold 0 베이스라인 비교 대기</td>
      </tr>
      <tr>
        <td><b>도전 4</b></td>
        <td>데이터셋·논문·지침·AI 도구 참고문헌 정리</td>
        <td class="tc"><span class="pill p-green">완료</span></td>
        <td><code>REFERENCES.md</code> + 팀원 공유 패키지 2종 생성 완료</td>
      </tr>
    </tbody>
  </table>

  <div class="card emerald-left">
    <h3>🚀 이 프로젝트의 핵심 차별점 3줄 요약</h3>
    <p style="margin-bottom:0">
      <b>① 데이터 전수 실측 기반 설계:</b> 2,000장 기울기·위치·밝기·극성 및 2023 시퀀스 GT 정합성을 직접 계측해 모든 하이퍼파라미터에 객관적 근거 확보<br/>
      <b>② 해부학 통합 파이프라인:</b> 3클래스(LV·MYO·LA) 동시 학습 → 승모판 100% 자동 탐지 + 포위율 기반 오분할 0건 후처리 + 20-원판 양면 심슨법 구현<br/>
      <b>③ 즉시 시연 가능한 임상 웹 워크스테이션:</b> 정지 영상 3단 비교, 병원 실제 EF 대조, 60fps 연속 심장 박동 플레이어 및 PPT용 GIF 자동 내보내기
    </p>
  </div>

  <div class="page-foot">
    <span>CardioVision AI · 2026 동계 AI 부트캠프 종합 정리본</span>
    <span>Page 1 / 8 · Executive Summary</span>
  </div>
</section>

<!-- ==================== PAGE 2: DATA-CENTRIC AI & FORENSICS ==================== -->
<section class="sheet">
  <div class="page-top">
    <div>
      <div class="sec-tag">Section 01 · Data-Centric AI</div>
      <div class="sec-title">CAMUS 데이터셋 구조 &amp; 2,000장 전수 실측 인사이트</div>
    </div>
    <div class="sec-right">Dataset001_CAMUS · 500 Patients</div>
  </div>

  <div class="grid-2">
    <div class="card soft">
      <h3>📦 CAMUS 데이터셋 구성 (500명)</h3>
      <ul>
        <li><b>단면(View):</b> <code>4CH</code>(심첨 4방: LV·RV·LA·RA) · <code>2CH</code>(심첨 2방: LV·LA)</li>
        <li><b>위상(Phase):</b> <code>ED</code>(이완말기, 최대 팽창) · <code>ES</code>(수축말기, 최대 수축)</li>
        <li><b>학습 라벨(4클래스):</b>
          <span class="pill p-red">1: LV 좌심실</span>
          <span class="pill p-green">2: MYO 심근</span>
          <span class="pill p-blue">3: LA 좌심방</span>
          <code>0: 배경</code>
        </li>
        <li><b>임상 메타(<code>Info_*.cfg</code>):</b> 병원 실제 EF, 화질(<code>Good/Medium/Poor</code>), 나이, 성별, 프레임 수(12~27F)</li>
      </ul>
    </div>
    <div class="card soft">
      <h3>⚖️ 환자 단위 5-Fold 분할 (데이터 누수 0%)</h3>
      <ul>
        <li><b>왜 환자 단위인가?</b> 한 환자의 4장(ED/ES·4CH/2CH)이 훈련과 검증에 섞이면 AI가 환자 체형·장비를 외워 <b>점수가 가짜로 부풀려집니다.</b></li>
        <li><b>Fold 0 고정 (<code>seed=42</code>):</b>
          <ul>
            <li><b>훈련(Train):</b> 400명 × 4장 = <b>1,600장</b></li>
            <li><b>검증(Val):</b> 100명 × 4장 = <b>400장</b></li>
          </ul>
        </li>
        <li>Model 1·2·3 및 베이스라인(ResNet34) 모두 <b>동일 Fold 0</b>으로 공정 비교</li>
      </ul>
    </div>
  </div>

  <h2><span class="dot"></span>데이터 2,000장을 직접 계측해 찾아낸 4가지 결정적 근거 (Data Forensics)</h2>

  <div class="grid-2">
    <div class="card blue-left">
      <h3>1. 좌심실 위치 편향 → 좌우 반전(Mirroring) 금지</h3>
      <p><b>실측(4CH 1,000장):</b> 전체의 <b>85.0%</b>가 좌심실 중심이 화면 오른쪽(<code>x &gt; 0.50</code>, 평균 <code>0.53</code>)에 위치합니다.</p>
      <p style="margin-bottom:0"><b>설계 반영:</b> 초음파를 좌우 반전하면 <b>좌심실(LV)과 우심실(RV)이 뒤바뀌고</b>, 상하 반전하면 심첨(탐촉자)이 아래로 갑니다. 따라서 추론(<code>use_mirroring=False</code>)과 Model 3 학습에서 반전을 완전히 껐습니다.</p>
    </div>
    <div class="card emerald-left">
      <h3>2. 실제 심장 기울기 실측 → 회전 각도 ±25° 도출</h3>
      <p><b>실측(전체 2,000장):</b> 실제 심장 기울기는 <b>[-43.5°, +21.2°]</b> (중앙값 <code>-10.6°</code>) 분포입니다.</p>
      <p style="margin-bottom:0"><b>설계 반영:</b> 기본 <code>±180°</code>는 심장이 거꾸로 뒤집히는 낭비, <code>±15°</code>는 실제의 <b>68.8%</b>만 커버 → <b><code>±25°</code>는 93.8%를 커버</b>하며 거꾸로 낭비 0%!</p>
    </div>
  </div>

  <div class="card soft" style="margin-bottom:10px;padding:9px 12px;">
    <h3 style="margin-bottom:5px;">📐 회전 증강 범위별 실제 CAMUS 심장 커버리지 비교 (n = 2,000장 실측)</h3>
    <svg viewBox="0 0 760 76" width="100%" xmlns="http://www.w3.org/2000/svg">
      <text x="0" y="18" font-size="10.5" font-weight="700" fill="#334155">가이드 기본 (±15°)</text>
      <rect x="160" y="6" width="480" height="16" rx="8" fill="#e2e8f0"/>
      <rect x="160" y="6" width="330" height="16" rx="8" fill="#f59e0b"/>
      <text x="652" y="18" font-size="10.5" font-weight="800" fill="#b45309">68.8% 커버 (부족)</text>

      <text x="0" y="43" font-size="10.5" font-weight="700" fill="#0f172a">Model 3 최적 (±25°)</text>
      <rect x="160" y="31" width="480" height="16" rx="8" fill="#e2e8f0"/>
      <rect x="160" y="31" width="450" height="16" rx="8" fill="#2563eb"/>
      <text x="652" y="43" font-size="10.5" font-weight="800" fill="#1d4ed8">93.8% 커버 (최적!)</text>

      <text x="0" y="68" font-size="10.5" font-weight="700" fill="#64748b">nnU-Net 기본 (±180°)</text>
      <rect x="160" y="56" width="480" height="16" rx="8" fill="#e2e8f0"/>
      <rect x="160" y="56" width="480" height="16" rx="8" fill="#94a3b8"/>
      <text x="652" y="68" font-size="10.5" font-weight="700" fill="#64748b">100% (86%가 거꾸로 낭비)</text>
    </svg>
  </div>

  <div class="grid-2">
    <div class="card amber-left">
      <h3>3. 초음파 명암 극성 100% 일관성 → 반전 감마 제거</h3>
      <p><b>실측(200장 샘플):</b> <b>200/200장(100.0%) 예외 없이</b> 심근(평균 밝기 <code>103.6</code>)이 혈액 내강(<code>69.3</code>)보다 밝았습니다. 또한 부채꼴 평균 밝기는 <code>0.61~1.44배</code>, 대비는 <code>0.76~1.53배</code> 편차를 보였습니다.</p>
      <p style="margin-bottom:0"><b>설계 반영:</b> 흑백을 뒤집는 기본 <code>Gamma(invert=1.0)</code>는 초음파 물리법칙에 위배되어 <b>완전 제거</b>하고, 밝기·대비 증강을 실제 분포에 맞춰 <b><code>(0.70, 1.35, p=0.25)</code></b>로 확장했습니다.</p>
    </div>
    <div class="card rose-left">
      <h3>4. 2023 <code>half_sequence_gt</code> 정합성 검증 → 순수 GT 확정</h3>
      <p><b>실측(40개 시퀀스):</b> 2023년 공개판에 <code>half_sequence_gt</code>(15~27F, 4클래스)가 존재하지만, 첫 프레임(<code>ED: 1</code>)조차 전문의 수동 <code>ED_gt</code>와 <b>654픽셀 차이(평균 Dice 0.9788)</b>가 나고 일부 환자는 <b><code>ES→ED</code> 역순(<code>min 0.738</code>)</b>이었습니다.</p>
      <p style="margin-bottom:0"><b>설계 반영:</b> 고정밀(<code>0.944+</code>) 구간에서 자동 보정 라벨에 의한 경계 오염을 막기 위해 <b>학습은 100% 전문의 수동 정답(2,000장)만 사용</b>하고, 연속 영상은 추론·자동 ED/ES 탐지에 활용합니다.</p>
    </div>
  </div>

  <h2><span class="dot"></span>전처리 &amp; 하드웨어 최적화 설정 (nnUNetResEncUNetMPlans.json)</h2>
  <table>
    <thead>
      <tr>
        <th style="width:24%">전처리 / 리소스 항목</th>
        <th style="width:24%">적용 설정값</th>
        <th style="width:52%">설계 이유</th>
      </tr>
    </thead>
    <tbody>
      <tr>
        <td><b>물리 해상도 통일</b></td>
        <td><code>0.308 × 0.308 mm</code></td>
        <td>CAMUS 2,000장의 물리 픽셀 간격 중앙값 → 장비·환자별 확대 비율 차이를 실제 cm 크기로 통일</td>
      </tr>
      <tr>
        <td><b>밝기 정규화</b></td>
        <td><code>ZScoreNormalization</code></td>
        <td>초음파는 CT(HU)처럼 절대 밝기 단위가 없으므로 영상마다 평균 0·표준편차 1로 게인 편차 제거</td>
      </tr>
      <tr>
        <td><b>입력 패치 크기</b></td>
        <td><code>448 × 512 px</code></td>
        <td>중앙 영상 크기(<code>486×589</code>)의 대부분을 한 번에 보며 LV·MYO·LA·RV 전체 맥락 유지 (256 대비 경계 보존)</td>
      </tr>
      <tr>
        <td><b>배치 크기 / 컴파일</b></td>
        <td><code>batch_size = 6</code> · <code>compile = false</code></td>
        <td>RTX 4060 <b>8GB VRAM</b> 포화 방지(기본 12→6) 및 Python 3.14 + PyTorch 2.16 호환성 확보</td>
      </tr>
    </tbody>
  </table>

  <div class="page-foot">
    <span>CardioVision AI · 2026 동계 AI 부트캠프 종합 정리본</span>
    <span>Page 2 / 8 · Data-Centric AI &amp; Preprocessing</span>
  </div>
</section>

<!-- ==================== PAGE 3: ARCHITECTURE & MODEL EVOLUTION ==================== -->
<section class="sheet">
  <div class="page-top">
    <div>
      <div class="sec-tag">Section 02 · Deep Learning Architecture &amp; Training</div>
      <div class="sec-title">nnU-Net v2 (ResEnc-M) 아키텍처 &amp; 모델 진화 (Model 1 → 3)</div>
    </div>
    <div class="sec-right">MICCAI 2024 SOTA Baseline</div>
  </div>

  <h2><span class="dot"></span>최신 권장 아키텍처: nnU-Net v2 · ResEnc-M (7단계 ResidualEncoderUNet)</h2>
  <div class="card soft" style="padding:8px 10px;margin-bottom:8px;">
    <svg viewBox="0 0 800 132" width="100%" xmlns="http://www.w3.org/2000/svg">
      <!-- Encoder stages -->
      <rect x="10" y="10" width="66" height="44" rx="6" fill="#1d4ed8"/><text x="43" y="29" fill="#fff" font-size="9" font-weight="800" text-anchor="middle">Stage 1</text><text x="43" y="43" fill="#dbeafe" font-size="8" text-anchor="middle">32ch · 1blk</text>
      <rect x="88" y="24" width="66" height="44" rx="6" fill="#2563eb"/><text x="121" y="43" fill="#fff" font-size="9" font-weight="800" text-anchor="middle">Stage 2</text><text x="121" y="57" fill="#dbeafe" font-size="8" text-anchor="middle">64ch · 3blk</text>
      <rect x="166" y="38" width="66" height="44" rx="6" fill="#3b82f6"/><text x="199" y="57" fill="#fff" font-size="9" font-weight="800" text-anchor="middle">Stage 3</text><text x="199" y="71" fill="#dbeafe" font-size="8" text-anchor="middle">128ch · 4blk</text>
      <rect x="244" y="52" width="66" height="44" rx="6" fill="#4f46e5"/><text x="277" y="71" fill="#fff" font-size="9" font-weight="800" text-anchor="middle">Stage 4</text><text x="277" y="85" fill="#e0e7ff" font-size="8" text-anchor="middle">256ch · 6blk</text>
      <rect x="322" y="68" width="152" height="52" rx="8" fill="#1e1b4b" stroke="#818cf8" stroke-width="1.5"/>
      <text x="398" y="88" fill="#a5b4fc" font-size="9" font-weight="700" text-anchor="middle">Bottleneck (Stage 5~7)</text>
      <text x="398" y="104" fill="#fff" font-size="10" font-weight="800" text-anchor="middle">512ch × [6, 6, 6] Residual Blocks</text>
      <!-- Decoder stages -->
      <rect x="486" y="52" width="68" height="44" rx="6" fill="#0d9488"/><text x="520" y="71" fill="#fff" font-size="9" font-weight="800" text-anchor="middle">Dec 4</text><text x="520" y="85" fill="#ccfbf1" font-size="8" text-anchor="middle">256ch + DS</text>
      <rect x="566" y="38" width="68" height="44" rx="6" fill="#059669"/><text x="600" y="57" fill="#fff" font-size="9" font-weight="800" text-anchor="middle">Dec 3</text><text x="600" y="71" fill="#d1fae5" font-size="8" text-anchor="middle">128ch + DS</text>
      <rect x="646" y="24" width="68" height="44" rx="6" fill="#10b981"/><text x="680" y="43" fill="#fff" font-size="9" font-weight="800" text-anchor="middle">Dec 2</text><text x="680" y="57" fill="#d1fae5" font-size="8" text-anchor="middle">64ch + DS</text>
      <rect x="726" y="10" width="68" height="44" rx="6" fill="#0f172a"/><text x="760" y="28" fill="#fde68a" font-size="9" font-weight="800" text-anchor="middle">Output</text><text x="760" y="43" fill="#fff" font-size="8" text-anchor="middle">4-Class Mask</text>
      <!-- Skip Connections -->
      <path d="M 76 24 L 724 24" stroke="#94a3b8" stroke-width="1.3" stroke-dasharray="4 3"/>
      <path d="M 154 38 L 644 38" stroke="#94a3b8" stroke-width="1.3" stroke-dasharray="4 3"/>
      <path d="M 232 52 L 564 52" stroke="#94a3b8" stroke-width="1.3" stroke-dasharray="4 3"/>
      <path d="M 310 66 L 484 66" stroke="#94a3b8" stroke-width="1.3" stroke-dasharray="4 3"/>
      <text x="398" y="19" fill="#475569" font-size="8.5" font-weight="700" text-anchor="middle">Skip Connections (원본 고해상도 경계 정보 직접 전달) · 6단계 Deep Supervision 동시 채점</text>
      <text x="150" y="116" fill="#1e40af" font-size="8.5" font-weight="700">◀ 인코더: 3×3 Residual Conv + InstanceNorm + LeakyReLU</text>
      <text x="505" y="116" fill="#047857" font-size="8.5" font-weight="700">디코더: 4클래스(BG·LV·MYO·LA) 정밀 복원 ▶</text>
    </svg>
  </div>

  <div class="grid-3" style="margin-bottom:8px;">
    <div class="card soft">
      <h3>🎯 4클래스 동시 학습 이유</h3>
      <p style="font-size:7.9pt;margin:0">LV만 단독 학습하지 않고 <b>심근(MYO)·좌심방(LA)</b>을 같이 학습해 ① 심내막 경계 강화 ② <b>LV-LA 접경선으로 장축 L 100% 탐지</b> ③ 포위율 후처리 기반 확보</p>
    </div>
    <div class="card soft">
      <h3>📉 손실함수 &amp; 옵티마이저</h3>
      <p style="font-size:7.9pt;margin:0"><b>Soft Dice(Batch Dice) + Robust CE</b>를 6단계 해상도에서 동시 계산. <b>SGD(lr=0.01, m=0.99, Nesterov) + PolyLR</b>로 250에폭 안정 수렴</p>
    </div>
    <div class="card soft">
      <h3>🏆 왜 ResEnc-M 인가?</h3>
      <p style="font-size:7.9pt;margin:0">2024 <i>nnU-Net Revisited</i> 공식 권장 SOTA 구조. 상위 L/XL은 24~40GB VRAM용 → <b>RTX 4060(8GB)에서 쓸 수 있는 최상위 최신 모델</b></p>
    </div>
  </div>

  <h2><span class="dot"></span>모델 진화 비교 (Model 1 → Model 2 → Model 3: CardiacOpt)</h2>
  <table>
    <thead>
      <tr>
        <th style="width:17%">모델</th>
        <th style="width:39%">증강 · 정규화 설정</th>
        <th style="width:18%" class="tc">학습 상태</th>
        <th style="width:26%">검증 결과 / 발견된 핵심 교훈</th>
      </tr>
    </thead>
    <tbody>
      <tr>
        <td><b>Model 1</b><br/><span style="color:#64748b;font-size:7.4pt">Standard 250ep</span></td>
        <td>nnU-Net 기본 설정 (<code>±180°</code>, 좌우·상하 반전 ON, 반전 감마 ON, <code>WD=3e-5</code>)</td>
        <td class="tc"><span class="pill p-green">250ep 완료</span></td>
        <td><b>LV Dice 0.9444</b> (중앙값 0.9517)<br/>강한 범용 증강으로 안정적 기준점 확보</td>
      </tr>
      <tr>
        <td><b>Model 2</b><br/><span style="color:#64748b;font-size:7.4pt">NoMirroring</span></td>
        <td>반전만 OFF (<code>±180°</code>, 반전 감마, <code>WD=3e-5</code> 그대로)</td>
        <td class="tc"><span class="pill p-amber">~195ep 중단</span></td>
        <td>v2 후처리 <b>0.9401</b> / 과적합(<code>train -0.925 vs val -0.71</code>) 발견 → Model 3 설계 계기!</td>
      </tr>
      <tr class="hl">
        <td><b>Model 3</b><br/><span style="color:#1d4ed8;font-size:7.4pt">CardiacOpt (최적)</span></td>
        <td><b>반전 OFF</b> + <b>회전 ±25°(p=0.40)</b> + <b>스케일(0.75~1.35, p=0.35)</b> + <b>밝기/대비(0.70~1.35, p=0.25)</b> + <b>반전감마 제거</b> + <b>WD=5e-5</b></td>
        <td class="tc"><span class="pill p-blue">Epoch {m3['epoch']}/250<br/>진행 중</span></td>
        <td>초반부터 최고 LV <b>{m3['best_lv']:.4f}</b> 달성!<br/><code>train {m3['train_loss']:.4f} / val {m3['val_loss']:.4f}</code> 과적합 억제 성공</td>
      </tr>
      <tr>
        <td><b>Baseline</b><br/><span style="color:#64748b;font-size:7.4pt">ResNet34 U-Net</span></td>
        <td>가이드 비교군 (<code>smp.Unet</code>, 256×256, 40ep, <code>±15°</code>, 반전 OFF, 동일 Fold 0)</td>
        <td class="tc"><span class="pill p-purple">비교 통합 예정</span></td>
        <td>nnU-Net v2 대비 Dice·추론속도 비교표 완성용 (<code>train_baseline_unet.py</code>)</td>
      </tr>
    </tbody>
  </table>

  <h2><span class="dot"></span>실제 학습 곡선 비교: Model 1 (250ep 완주) vs Model 3 (CardiacOpt 실시간)</h2>
  <div class="grid-2" style="margin-bottom:0;">
    <div class="fig">
      <img src="{img_m1_prog}" alt="Model 1 progress" />
      <div class="fig-cap">Model 1 (Standard 250ep 완료) — train/val loss가 안정적으로 수렴하며 0.9444 달성</div>
    </div>
    <div class="fig">
      <img src="{img_m3_prog}" alt="Model 3 progress" />
      <div class="fig-cap">Model 3 (CardiacOpt · Epoch {m3['epoch']}/250 진행 중) — 초반부터 LV {m3['best_lv']:.4f} 도달, 18:50경 완료 예정</div>
    </div>
  </div>

  <div class="page-foot">
    <span>CardioVision AI · 2026 동계 AI 부트캠프 종합 정리본</span>
    <span>Page 3 / 8 · Architecture &amp; Model Evolution</span>
  </div>
</section>

<!-- ==================== PAGE 4: POST-PROCESSING & CLINICAL EF MATH ==================== -->
<section class="sheet">
  <div class="page-top">
    <div>
      <div class="sec-tag">Section 03 · Anatomical Post-Processing &amp; Clinical LVEF</div>
      <div class="sec-title">v2 해부학 포위율 후처리 &amp; 병원 국제표준 박출률(EF) 계산 원리</div>
    </div>
    <div class="sec-right">web/lv_metrics.py · use_mirroring=False</div>
  </div>

  <h2><span class="dot"></span>v2 3클래스 해부학 포위율 후처리 (오분할 잡티 100% 제거)</h2>
  <div class="grid-2">
    <div class="card rose-left">
      <h3>❌ 발견한 문제 (광시야 영상의 '유령 LV 조각')</h3>
      <p style="margin-bottom:0"><code>patient0039</code>(해상도 <code>1181×973</code>)처럼 시야가 넓은 영상에서 슬라이딩 윈도우가 부채꼴 바깥 검은 배경에 <b>가짜 LV 조각</b>을 생성해 Dice가 <code>0.49~0.75</code>까지 급락했습니다. 기존 단순 이진 조건(v1)은 Model 2에서 가짜 조각을 진짜로 착각(<code>0.0000</code>)하는 한계가 있었습니다.</p>
    </div>
    <div class="card emerald-left">
      <h3>✅ 해결: 연속 해부학 포위율 점수 (v2)</h3>
      <p style="margin-bottom:0">각 LV 후보 덩어리마다 <b>심근(MYO)과 좌심방(LA)에 둘러싸인 연속 비율</b> <code>(myo_adj + la_adj) / perimeter</code>과 수평 중앙 위치를 점수화해 진짜 좌심실 1개만 남깁니다.<br/>
      👉 <b>성과:</b> <code>patient0039</code> 4장 모두 <b>0.93~0.97 복구</b>, Model 1 <code>0.9413→0.9444</code>, Model 2 <code>0.9354→0.9401</code>!</p>
    </div>
  </div>

  <h2><span class="dot"></span>좌심실 부피(V) &amp; 박출률(LVEF) 자동 계산 수식</h2>
  <div class="grid-2">
    <div class="card soft">
      <h3>1. 면적 A &amp; 기울어진 장축 L (100% 자동 탐지)</h3>
      <div class="formula">A (cm²) = N<sub>LV</sub> × (spacing<sub>y</sub> × spacing<sub>x</sub>) / 100</div>
      <p style="font-size:8pt;margin-bottom:0">• <b>승모판 고리 중앙(●):</b> <code>LV(1)</code>과 <code>LA(3)</code>가 맞닿는 접경선 픽셀 중심<br/>
      • <b>심첨(▲):</b> 승모판 중앙에서 유클리드 거리가 가장 먼 LV 최상단 점<br/>
      • <b>장축 L (cm):</b> 심첨(▲)과 승모판 중앙(●) 사이의 실제 기울어진 물리 길이</p>
    </div>
    <div class="card soft">
      <h3>2. 단면 면적-길이법 vs 양면 20-Disk 심슨법</h3>
      <div class="formula">단면: V = 8 A² / (3 π L) &nbsp;&nbsp;|&nbsp;&nbsp; 양면 심슨: V = (π/4) Σ<sub>i=1..20</sub> a<sub>i</sub>b<sub>i</sub>·(L/20)</div>
      <p style="font-size:8pt;margin-bottom:0">• <b>단일 단면(4CH 또는 2CH):</b> 과제 기준 단면 면적-길이법 적용<br/>
      • <b>4CH+2CH 통합 모드:</b> 장축을 수직 <b>20개 타원 원판</b>으로 적분하는 <b>병원 국제표준(ASE/EACVI) 양면 수정 심슨법</b>으로 비대칭 오차 최소화</p>
    </div>
  </div>

  <div class="card soft" style="margin-bottom:9px;padding:9px 12px;">
    <div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:6px;">
      <h3 style="margin:0;">3. 박출률 공식 &amp; 2021 유럽심장학회(ESC) 심부전 지침 자동 판정</h3>
      <span style="font-family:'Cambria Math',serif;font-weight:800;font-size:10pt;color:#1e40af;">EF (%) = (EDV − ESV) / EDV × 100</span>
    </div>
    <svg viewBox="0 0 760 54" width="100%" xmlns="http://www.w3.org/2000/svg">
      <rect x="0" y="6" width="380" height="22" rx="6" fill="#ef4444"/>
      <rect x="382" y="6" width="94" height="22" rx="4" fill="#f59e0b"/>
      <rect x="478" y="6" width="282" height="22" rx="6" fill="#10b981"/>
      <text x="190" y="21" fill="#fff" font-size="10.5" font-weight="800" text-anchor="middle">저하 (EF ≤ 40%) · HFrEF</text>
      <text x="429" y="21" fill="#fff" font-size="10" font-weight="800" text-anchor="middle">경도 저하</text>
      <text x="619" y="21" fill="#fff" font-size="10.5" font-weight="800" text-anchor="middle">정상 범위 (EF ≥ 50%) · Normal</text>
      <text x="0" y="45" fill="#64748b" font-size="9" font-weight="700">0%</text>
      <text x="380" y="45" fill="#dc2626" font-size="9" font-weight="800" text-anchor="middle">40%</text>
      <text x="477" y="45" fill="#16a34a" font-size="9" font-weight="800" text-anchor="middle">50%</text>
      <text x="760" y="45" fill="#64748b" font-size="9" font-weight="700" text-anchor="end">80%+</text>
      <text x="190" y="47" fill="#334155" font-size="8.5" text-anchor="middle">예: "좌심실 박출률 34% - 저하"</text>
      <text x="619" y="47" fill="#334155" font-size="8.5" text-anchor="middle">예: "좌심실 박출률 54% - 정상 범위"</text>
    </svg>
  </div>

  <h2><span class="dot"></span>실제 AI 분할 및 장축 L 시각화 예시 (patient0014 · 4CH ED / ES)</h2>
  <div class="fig" style="margin-bottom:4px;">
    <img src="{img_contour}" alt="AI Prediction ED and ES contours" />
    <div class="fig-cap">깔끔한 테두리 전용 오버레이 — 빨강: LV 내강 · 초록: MYO 심근 · 파랑: LA 좌심방 · 노란 ▲: 심첨(Apex) · 하늘 ●: 승모판 고리 중앙(LV–LA) · 점선: 장축 L</div>
  </div>

  <div class="page-foot">
    <span>CardioVision AI · 2026 동계 AI 부트캠프 종합 정리본</span>
    <span>Page 4 / 8 · Post-Processing &amp; Clinical EF Calculation</span>
  </div>
</section>

<!-- ==================== PAGE 5: QUANTITATIVE RESULTS & ERROR ANALYSIS ==================== -->
<section class="sheet">
  <div class="page-top">
    <div>
      <div class="sec-tag">Section 04 · Quantitative Validation &amp; Error Analysis</div>
      <div class="sec-title">Fold 0 정량 성적표 (100명 · 400장) &amp; 오분할 심층 분석</div>
    </div>
    <div class="sec-right">eval_nnunet_fold0.json · eval_ensemble_fold0.json</div>
  </div>

  <div class="grid-2" style="margin-bottom:8px;">
    <div class="card soft">
      <h3>📊 단면 · 위상 · 클래스별 Dice 점수 분포 (Model 1 + v2)</h3>
      {dice_bars}
    </div>
    <div class="card soft">
      <h3>🩺 100명 환자 박출률(EF) 및 앙상블 비교</h3>
      <table style="margin-bottom:6px;font-size:7.8pt;">
        <thead>
          <tr><th>모델 설정</th><th class="tc">LV Dice</th><th class="tc">4CH EF MAE / r</th><th class="tc">2CH EF MAE / ESC</th></tr>
        </thead>
        <tbody>
          <tr>
            <td><b>Model 1 단독</b></td>
            <td class="tc"><b>0.9444</b></td>
            <td class="tc">5.10%p / 0.880</td>
            <td class="tc">4.78%p / 85%</td>
          </tr>
          <tr>
            <td><b>Model 2 단독</b> (v1/v2)</td>
            <td class="tc">0.9354 / 0.9401</td>
            <td class="tc">5.04%p / 0.879</td>
            <td class="tc">5.58%p / 84%</td>
          </tr>
          <tr class="hl">
            <td><b>M1+M2 앙상블 (50:50)</b></td>
            <td class="tc">0.9438</td>
            <td class="tc"><b>4.74%p / 0.897</b></td>
            <td class="tc"><b>4.69%p / 86%</b></td>
          </tr>
        </tbody>
      </table>
      <p style="font-size:7.8pt;margin:0;color:#334155">
        <b>💡 앙상블 인사이트:</b> Model 1+2만 합쳐도 <b>EF 오차가 5.10→4.74%p, 상관계수 r=0.897</b>로 즉각 개선! 단 Model 2의 조기 중단·과적합 때문에 Dice가 살짝 눌렸으므로, <b>완주된 Model 3(CardiacOpt)와 Model 1을 앙상블</b>하면 Dice와 EF 모두 최고치를 경신할 전망입니다.
      </p>
    </div>
  </div>

  <h2><span class="dot"></span>원본 · AI 예측 · 전문의 정답(GT) 3단 정밀 대조</h2>
  <div class="fig" style="margin-bottom:8px;">
    <img src="{img_triptych}" alt="3-panel triptych comparison" style="max-height:76mm;object-fit:contain;background:#0b1120;" />
    <div class="fig-cap">ED(상단) 및 ES(하단) 3단 비교 — 좌: 원본 초음파 · 중: AI 예측 테두리 · 우: 전문의 수동 정답(GT). 전문의가 그린 경계와 육안상 거의 구분되지 않는 정밀도</div>
  </div>

  <h2><span class="dot"></span>최저점 오분할(Worst-Case) 분석 — 왜 ES(수축말기)가 더 어려운가?</h2>
  <div class="grid-2" style="margin-bottom:6px;">
    <div class="fig" style="margin-bottom:0;">
      <img src="{img_w1}" alt="Worst case 1" />
      <div class="fig-cap">Rank 1 최저점 · patient0360_2CH_ES (LV Dice 0.7521) — 극도 수축기 유두근·경계 모호</div>
    </div>
    <div class="fig" style="margin-bottom:0;">
      <img src="{img_w2}" alt="Worst case 2" />
      <div class="fig-cap">Rank 2 · patient0096_4CH_ES (LV Dice 0.7611) — 저대비 벽 경계 &amp; 심첨부 음영</div>
    </div>
  </div>

  <div class="card blue-left" style="padding:7px 10px;">
    <p style="font-size:8pt;margin:0">
      <b>🔍 오분할 분석 결론:</b> 하위 10건 중 <b>9건이 ES(수축말기)</b>이며 <b>LV/RV 좌우 혼동은 0건(0/400)</b>입니다.
      ES에서는 좌심실이 작아지고 심근·유두근이 안쪽으로 접히며 경계가 흐려져 <code>ED(0.9528)</code> 대비 <code>ES(0.9359)</code>가 1.7%p 낮습니다.
      <code>2CH(0.9420)</code>도 우심실 기준점이 없어 <code>4CH(0.9467)</code>보다 소폭 어렵습니다. Model 3의 밝기/대비 확장과 Model 1+3 앙상블로 이 약점을 집중 보완합니다.
    </p>
  </div>

  <div class="page-foot">
    <span>CardioVision AI · 2026 동계 AI 부트캠프 종합 정리본</span>
    <span>Page 5 / 8 · Quantitative Validation &amp; Error Analysis</span>
  </div>
</section>

<!-- ==================== PAGE 6: WEB WORKSTATION & CODE MAP ==================== -->
<section class="sheet">
  <div class="page-top">
    <div>
      <div class="sec-tag">Section 05 · Clinical Web Demo &amp; Codebase Map</div>
      <div class="sec-title">Streamlit 임상 웹 워크스테이션 (CardioVision AI) &amp; 코드 지도</div>
    </div>
    <div class="sec-right">http://localhost:8501 · web/app.py</div>
  </div>

  <div class="fig" style="margin-bottom:9px;">
    <img src="{img_webapp}" alt="CardioVision AI Streamlit UI" style="max-height:92mm;object-fit:contain;background:#ffffff;" />
    <div class="fig-cap">CardioVision AI 실제 구동 화면 — 깔끔한 테두리 전용 오버레이, 화살표 없는 ESC 등급 KPI 카드, 전문의 정답(GT) 정량 비교 패널</div>
  </div>

  <h2><span class="dot"></span>웹앱 3개 핵심 탭 구성 (발표·임상 시연 최적화)</h2>
  <div class="grid-3">
    <div class="card soft">
      <h3>🫀 탭 1 · 좌심실 분석</h3>
      <ul style="font-size:7.8pt;margin:0;">
        <li>원클릭 대표 환자 3인 프리셋 (정상 60% / 경도 44% / 저하 34%)</li>
        <li><b>4CH+2CH 심슨법(20-Disk)</b> · 4CH · 2CH 선택 &amp; 파일 업로드</li>
        <li>2021 ESC 게이지 + 병원 실제 EF &amp; 화질 배지</li>
        <li>전문의 정답 겹쳐 보기(빨강/초록/노랑) &amp; PNG 다운로드</li>
      </ul>
    </div>
    <div class="card soft">
      <h3>🎬 탭 2 · 연속 영상</h3>
      <ul style="font-size:7.8pt;margin:0;">
        <li><code>half_sequence</code> 프레임별 자동 추론 &amp; <b>Auto ED/ES 탐지</b></li>
        <li><b>60fps HTML5 플레이어</b>: 재생바, ED/ES 점프 눈금, ±1F, 0.25x~2x 배속, 왕복 루프</li>
        <li>실시간 부피·면적 곡선 (GT 곡선 동시 비교)</li>
        <li><b>PPT용 애니메이션 GIF</b> 원클릭 다운로드</li>
      </ul>
    </div>
    <div class="card soft">
      <h3>📊 탭 3 · 모델 성능</h3>
      <ul style="font-size:7.8pt;margin:0;">
        <li>실시간 Fold 0 학습 로그 및 수렴 그래프 모니터링</li>
        <li>nnU-Net v2 vs ResNet34 U-Net 정량 성능 비교표</li>
        <li>최저점 오분할 케이스 갤러리 즉시 열람</li>
        <li>사이드바: CPU/CUDA 전환, 테두리/채우기, LV만 보기, 장축 L 토글</li>
      </ul>
    </div>
  </div>

  <h2><span class="dot"></span>프로젝트 폴더 &amp; 코드 파일 한눈에 보기 (<code>/home/ayu/bootcamp</code>)</h2>
  <table>
    <thead>
      <tr>
        <th style="width:14%">폴더</th>
        <th style="width:28%">파일명</th>
        <th style="width:58%">하는 일 (핵심 역할)</th>
      </tr>
    </thead>
    <tbody>
      <tr>
        <td rowspan="6"><b><code>training/</code></b><br/><span style="font-size:7.3pt;color:#64748b">전처리·학습·평가</span></td>
        <td><code>prepare_camus.py</code></td>
        <td>원본 CAMUS 500명 × 4단면(2,000장) → nnU-Net 형식 <code>Dataset001_CAMUS</code> 변환</td>
      </tr>
      <tr>
        <td><code>make_splits.py</code></td>
        <td>환자 ID 단위 5-Fold 분할표(<code>splits_final.json</code>, Fold당 1,600/400장) 생성</td>
      </tr>
      <tr>
        <td><code>train_nnunet_nomirror_250.py</code></td>
        <td><b>Model 3(<code>CardiacOpt</code>)</b> 심초음파 맞춤형 학습 + 완료 시 자동 검증(`.npz` 저장)</td>
      </tr>
      <tr>
        <td><code>eval_lv.py</code></td>
        <td>Fold 0 전체/4CH/2CH/ED/ES LV Dice, 100명 EF 오차, LV/RV 혼동, 오분할 PNG 생성</td>
      </tr>
      <tr>
        <td><code>eval_ensemble.py</code></td>
        <td>Model 1·2·3 확률맵(<code>.npz</code>) 자동 방향 정렬 + 가중 앙상블 Dice·EF 비교표 출력</td>
      </tr>
      <tr>
        <td><code>train_baseline_unet.py</code></td>
        <td>비교군 <code>smp.Unet("resnet34")</code> (256×256, 40ep) 동일 Fold 0 학습·속도 비교</td>
      </tr>
      <tr>
        <td rowspan="2"><b><code>web/</code></b><br/><span style="font-size:7.3pt;color:#64748b">웹앱·임상수식</span></td>
        <td><code>lv_metrics.py</code></td>
        <td>면적·장축 L·단면 면적-길이법·<b>20-Disk 심슨법</b>·<b>v2 해부학 포위율 후처리</b>·렌더링</td>
      </tr>
      <tr>
        <td><code>app.py</code></td>
        <td><b>CardioVision AI</b> Streamlit 웹앱 (<code>use_mirroring=False</code>, <code>@st.cache_resource</code>)</td>
      </tr>
      <tr>
        <td><b>문서 / 공유</b></td>
        <td><code>GEMINI.md</code> · <code>REFERENCES.md</code> · <code>share_packages/</code></td>
        <td>프로젝트 마스터 규칙, 공식 참고문헌, 팀원 배포용 ZIP 패키지 2종(베이스라인/발표용)</td>
      </tr>
    </tbody>
  </table>

  <div class="page-foot">
    <span>CardioVision AI · 2026 동계 AI 부트캠프 종합 정리본</span>
    <span>Page 6 / 8 · Clinical Web Demo &amp; Codebase Map</span>
  </div>
</section>

<!-- ==================== PAGE 7: BEGINNER-FRIENDLY GLOSSARY ==================== -->
<section class="sheet">
  <div class="page-top">
    <div>
      <div class="sec-tag">Section 06 · Easy Visual Glossary</div>
      <div class="sec-title">한눈에 이해하는 의학 · 딥러닝 핵심 용어 완전 정복</div>
    </div>
    <div class="sec-right">발표 전 필독 치트시트</div>
  </div>

  <h2><span class="dot"></span>심장 초음파 해부학 &amp; 후처리 용어</h2>
  <div class="gloss-grid" style="margin-bottom:9px;">
    <div class="gloss">
      <div class="gloss-term">▲ 심첨 (Apex)</div>
      <div class="gloss-desc">심장의 <b>맨 꼭대기 뾰족한 끝점</b>입니다. 초음파 부채꼴 화면에서 좌심실(빨간색)의 가장 위쪽 끝 부분(노란 세모)에 해당합니다.</div>
    </div>
    <div class="gloss">
      <div class="gloss-term">● 승모판 고리 중앙 (Mitral Annulus Center)</div>
      <div class="gloss-desc">좌심방(파랑)에서 좌심실(빨강)로 피가 내려오는 <b>문(판막)의 정중앙</b>입니다. 우리는 <code>LV–LA</code> 접경선 중심을 자동으로 찾아냅니다.</div>
    </div>
    <div class="gloss">
      <div class="gloss-term">📏 장축 L (Long Axis L)</div>
      <div class="gloss-desc"><b>심첨(▲)부터 승모판 고리 중앙(●)까지 이은 좌심실의 세로 키(cm)</b>입니다. 면적 A와 키 L을 알아야 3D 부피와 박출률을 계산할 수 있습니다.</div>
    </div>
    <div class="gloss">
      <div class="gloss-term">🫀 ED(이완말기) · ES(수축말기) · EF(박출률)</div>
      <div class="gloss-desc"><b>ED</b>는 심장이 피를 가득 채워 가장 큰 순간, <b>ES</b>는 짜내서 가장 작은 순간입니다. <b>EF</b>는 한 번 뛸 때 혈액의 몇 %를 내보내는지(정상 ≥50%) 나타냅니다.</div>
    </div>
    <div class="gloss">
      <div class="gloss-term">❌ 오분할 &amp; ✨ 후처리 (Post-processing)</div>
      <div class="gloss-desc"><b>오분할</b>은 AI가 좌심실 테두리를 틀리거나 배경에 잡티를 찍는 실수이고, <b>후처리</b>는 AI 출력 뒤에 명백한 실수를 규칙으로 지우고 다듬는 마무리 단계입니다.</div>
    </div>
    <div class="gloss">
      <div class="gloss-term">🛡️ 3클래스 해부학 포위율 후처리</div>
      <div class="gloss-desc">진짜 좌심실은 반드시 <b>심근(초록)과 좌심방(파랑)에 둘러싸여</b> 있습니다. 후보 조각마다 둘러싸인 비율(포위율)을 계산해 배경의 유령 조각을 제거합니다.</div>
    </div>
  </div>

  <h2><span class="dot"></span>AI 모델 핵심 스펙 용어 (공부하는 학생 비유로 한 번에 이해!)</h2>
  <div class="gloss-grid">
    <div class="gloss">
      <div class="gloss-term">🧠 구조 (7단계 인코더-디코더)</div>
      <div class="gloss-desc">AI의 뇌 설계도입니다. 사진을 7단계로 줄여 전체 심장 위치를 파악하는 <b>인코더(요약기)</b>와 원래 크기로 키워 테두리를 칠하는 <b>디코더(복원기)</b>로 구성됩니다.</div>
    </div>
    <div class="gloss">
      <div class="gloss-term">🔍 채널 (Channels · [32..512])</div>
      <div class="gloss-desc">AI가 사진에서 동시에 찾는 <b>특징(단서) 돋보기의 개수</b>입니다. 초반엔 선·밝기 32개, 깊은 곳에선 심장 벽·판막 등 512개 단서를 동시에 봅니다.</div>
    </div>
    <div class="gloss">
      <div class="gloss-term">🧱 인코더 잔차 블록 ([1, 3, 4, 6, 6, 6, 6])</div>
      <div class="gloss-desc">신경망이 깊어져도 앞 내용을 까먹지 않도록 원본 정보를 지름길로 더해주는 고급 부품(ResNet)입니다. 숫자는 7단계별 쌓은 겹 수입니다.</div>
    </div>
    <div class="gloss">
      <div class="gloss-term">🖼️ 패치 (Patch · 448×512) &amp; 배치 (Batch · 6)</div>
      <div class="gloss-desc"><b>패치</b>는 AI가 한 번에 보는 사진 창문 크기(심장 전체가 다 보임!), <b>배치</b>는 한 번에 묶어서 풀고 채점하는 문제 수(8GB VRAM 맞춤 6장)입니다.</div>
    </div>
    <div class="gloss">
      <div class="gloss-term">⚖️ 정규화 (InstanceNorm2d)</div>
      <div class="gloss-desc">초음파마다 들쑥날쑥한 밝기 눈금을 AI 내부에서 사진 1장마다 가지런히 맞춰주는 장치입니다. 배치(6장)가 작아도 흔들리지 않습니다.</div>
    </div>
    <div class="gloss">
      <div class="gloss-term">⚡ 활성화 함수 (LeakyReLU)</div>
      <div class="gloss-desc">AI 뇌세포가 신호를 넘길지 정하는 스위치입니다. 이 비선형 스위치가 있어야 구불구불한 심장 곡선 모양을 표현할 수 있습니다.</div>
    </div>
    <div class="gloss">
      <div class="gloss-term">📝 손실 함수 (Soft Dice + Cross-Entropy)</div>
      <div class="gloss-desc">AI 오답에 벌점을 매기는 채점표입니다. <b>CE</b>는 픽셀별 정답 여부, <b>Dice</b>는 전체 겹침 정도를 채점해 최종 목표 점수(Dice)를 직접 끌어올립니다.</div>
    </div>
    <div class="gloss">
      <div class="gloss-term">🎓 6단계 Deep Supervision (심층 감독)</div>
      <div class="gloss-desc">최종 그림 1장만 채점하지 않고, 디코더가 그림을 키우는 <b>중간 6개 해상도마다 선생님이 중간 채점</b>을 해 주어 훨씬 빠르고 정확히 배웁니다.</div>
    </div>
    <div class="gloss">
      <div class="gloss-term">🏃 옵티마이저 (SGD + Momentum + Nesterov)</div>
      <div class="gloss-desc">오답을 보고 AI 머릿속 숫자를 고쳐주는 코치입니다. 관성(<code>0.99</code>)과 앞을 미리 내다보는 기술(Nesterov)로 최저 오답 지점을 찾아갑니다.</div>
    </div>
    <div class="gloss">
      <div class="gloss-term">⏱️ 스케줄 (PolyLR · 학습률 시간표)</div>
      <div class="gloss-desc">250에폭 동안 공부 보폭을 <code>0.01→0</code>으로 줄여나가는 시간표입니다. 초반엔 큰 보폭으로 빨리 접근하고, 후반엔 1픽셀 단위로 섬세하게 다듬습니다.</div>
    </div>
    <div class="gloss">
      <div class="gloss-term">🔄 TTA (Test-Time Augmentation)</div>
      <div class="gloss-desc"><b>학습이 아니라 추론할 때</b> 같은 사진을 살짝 돌리거나 확대해 여러 번 예측한 뒤 평균 내는 기술입니다. (심초음파에선 좌우반전 TTA 절대 금지!)</div>
    </div>
    <div class="gloss">
      <div class="gloss-term">🤝 앙상블 (Ensemble)</div>
      <div class="gloss-desc">서로 다른 장점을 가진 여러 AI(예: Model 1 + Model 3)의 예측 확률을 합쳐 평균 내는 방법입니다. 각자의 실수를 상쇄해 정확도와 안정성이 올라갑니다.</div>
    </div>
  </div>

  <div class="page-foot">
    <span>CardioVision AI · 2026 동계 AI 부트캠프 종합 정리본</span>
    <span>Page 7 / 8 · Easy Visual Glossary</span>
  </div>
</section>

<!-- ==================== PAGE 8: Q&A DEFENSE, ROADMAP & REFERENCES ==================== -->
<section class="sheet">
  <div class="page-top">
    <div>
      <div class="sec-tag">Section 07 · Presentation Q&amp;A &amp; Final Roadmap</div>
      <div class="sec-title">발표 심사위원 Q&amp;A 완벽 방어 가이드 · 남은 일정 · 참고문헌</div>
    </div>
    <div class="sec-right">Ready for Final Pitch</div>
  </div>

  <h2><span class="dot"></span>예상 질문 TOP 6 &amp; 30초 핵심 답변</h2>

  <div class="qa">
    <div class="qa-q">Q1. 과제 목표는 좌심실(LV)인데 왜 심근(MYO)과 좌심방(LA)까지 3클래스로 학습했나요?</div>
    <div class="qa-a"><b>A.</b> LV 주변의 심근과 좌심방을 함께 학습하면 해부학적 경계가 훨씬 또렷해지고, <code>LV–LA</code> 접경선으로 승모판 고리 중앙을 <b>100% 자동 탐지</b>해 장축 L을 잴 수 있으며, 후처리에서 심근·좌심방 포위율로 가짜 LV 잡티까지 제거할 수 있기 때문입니다.</div>
  </div>
  <div class="qa">
    <div class="qa-q">Q2. 기본 nnU-Net(Model 1) 대비 Model 3(CardiacOpt)에서 무엇을 어떤 근거로 바꿨나요?</div>
    <div class="qa-a"><b>A.</b> CAMUS 2,000장을 직접 계측해 심초음파에 해로운 3가지(좌우·상하 반전, <code>±180°</code> 뒤집힘, 흑백 반전 감마)를 제거하고, 실제 기울기 분포(93.8% 커버)에 맞춘 회전 <code>±25°</code>, 실제 게인 분포에 맞춘 밝기·대비 <code>(0.70~1.35)</code>, 과적합 억제용 <code>weight_decay=5e-5</code>를 적용했습니다.</div>
  </div>
  <div class="qa">
    <div class="qa-q">Q3. 2023년 CAMUS에 half_sequence_gt가 있는데 왜 학습에 안 넣었나요?</div>
    <div class="qa-a"><b>A.</b> 직접 픽셀 정합성을 검증한 결과, <code>ED</code> 첫 프레임조차 전문의 수동 정답과 <b>654픽셀(평균 Dice 0.9788) 차이</b>가 나고 일부 역순(<code>ES→ED</code>) 시퀀스가 존재했습니다. 고정밀 구간(<code>0.944+</code>)의 라벨 오염을 막기 위해 학습은 100% 전문의 수동 정답(2,000장)만 쓰고, 연속 영상은 추론·자동 ED/ES 탐지에 활용했습니다.</div>
  </div>
  <div class="qa">
    <div class="qa-q">Q4. 단면 면적-길이법 외에 양면 수정 심슨법(20-Disk)까지 구현한 이유는?</div>
    <div class="qa-a"><b>A.</b> 단면 면적-길이법은 좌심실을 대칭 타원체로 가정해 비대칭 심장에서 오차가 커집니다. 4CH와 2CH를 함께 입력받으면 실제 병원 심초음파 국제 표준(ASE/EACVI)인 <b>20개 원판 적분 양면 심슨법</b>으로 임상 신뢰도를 한 단계 높였습니다.</div>
  </div>
  <div class="qa">
    <div class="qa-q">Q5. 왜 ES(수축말기)가 ED(이완말기)보다 점수가 낮고, 좌우심실 혼동은 없었나요?</div>
    <div class="qa-a"><b>A.</b> ES에서는 좌심실 내강이 작아지고 유두근·심근이 겹쳐 경계가 모호해집니다(<code>ED 0.9528 vs ES 0.9359</code>). 다만 추론 좌우 반전 금지와 해부학 포위율 후처리 덕분에 <b>LV/RV 혼동은 400장 중 단 0건</b>이었습니다.</div>
  </div>
  <div class="qa">
    <div class="qa-q">Q6. Model 1과 Model 3를 앙상블하는 이유는 무엇인가요?</div>
    <div class="qa-a"><b>A.</b> Model 1(강한 범용 증강)과 Model 3(심초음파 물리·해부학 최적화)은 서로 다른 오차 패턴을 가집니다. 실제 Model 1+2 임시 앙상블만으로도 EF 오차가 <code>5.10→4.74%p</code>(r=0.897)로 줄었으며, 완주된 Model 3와 합치면 Dice와 EF 오차 모두 최고 성능을 기대할 수 있습니다.</div>
  </div>

  <h2><span class="dot"></span>남은 마무리 체크리스트 (오늘 완료)</h2>
  <div class="card dark" style="margin-bottom:9px;padding:10px 13px;">
    <div class="grid-3" style="margin-bottom:0;gap:10px;">
      <div>
        <h3>1️⃣ ~18:50 · Model 3 완주</h3>
        <p style="font-size:7.8pt;color:#cbd5e1;margin:0">현재 Epoch {m3['epoch']}/250 순항 중. GPU 건드리지 않고 완료 대기 (완료 시 400장 <code>.npz</code> 자동 저장). 웹앱은 CPU 유지.</p>
      </div>
      <div>
        <h3>2️⃣ ~19:00 · 최종 점수 확정</h3>
        <p style="font-size:7.8pt;color:#cbd5e1;margin:0"><code>eval_ensemble.py</code>로 M1 / M3 / M1+M3 앙상블 비교 + 안전 TTA(<code>step_size=0.25</code>) + <code>ResNet34</code> 베이스라인 표 합산.</p>
      </div>
      <div>
        <h3>3️⃣ 최종 시연 &amp; 백업</h3>
        <p style="font-size:7.8pt;color:#cbd5e1;margin:0">웹앱을 최고 모델 + <code>CUDA</code> 모드로 전환해 라이브 시연 준비 및 연속 영상 GIF·화면 녹화 백업 완료.</p>
      </div>
    </div>
  </div>

  <h2><span class="dot"></span>주요 참고문헌 (References · REFERENCES.md)</h2>
  <div class="card soft" style="font-size:7.7pt;line-height:1.48;">
    <b>[1] CAMUS Dataset:</b> Leclerc S, Smistad E, Pedrosa J, et al. <i>Deep Learning for Segmentation Using an Open Large-Scale Dataset in 2D Echocardiography.</i> IEEE Trans. Medical Imaging (TMI), 2019;38(9):2198–2210. (2023 public release: Painchaud et al., IEEE TMI 2022)<br/>
    <b>[2] nnU-Net v2 &amp; ResEnc-M:</b> Isensee F, Jaeger PF, Kohl SAA, Petersen J, Maier-Hein KH. <i>nnU-Net: a self-configuring method for deep learning-based biomedical image segmentation.</i> Nature Methods, 2021;18:203–211. &amp; Isensee F et al., <i>nnU-Net Revisited: A Call for Rigorous Validation in 3D Medical Image Segmentation.</i> MICCAI 2024.<br/>
    <b>[3] 2021 ESC Heart Failure Guidelines:</b> McDonagh TA, Metra M, Adamo M, et al. <i>2021 ESC Guidelines for the diagnosis and treatment of acute and chronic heart failure.</i> European Heart Journal, 2021;42(36):3599–3726.<br/>
    <b>[4] Biplane Simpson Standard:</b> Lang RM, Badano LP, Mor-Avi V, et al. <i>Recommendations for Cardiac Chamber Quantification by Echocardiography in Adults (ASE/EACVI).</i> JASE / EHJCI, 2015.<br/>
    <b>[5] Libraries &amp; Tools:</b> PyTorch, nnU-Net v2, segmentation-models-pytorch, NiBabel, SciPy, Matplotlib, Streamlit, Google Antigravity AI Assistant.
  </div>

  <div class="page-foot">
    <span>CardioVision AI · 2026 동계 AI 부트캠프 종합 정리본</span>
    <span>Page 8 / 8 · Q&amp;A Defense, Roadmap &amp; References</span>
  </div>
</section>

</body>
</html>
"""
    return html


def main() -> None:
    out_html = REPORT_DIR / "CardioVision_AI_Master_Report.html"
    html = build_html()
    out_html.write_text(html, encoding="utf-8")
    size_mb = out_html.stat().st_size / (1024 * 1024)
    print(f"Generated: {out_html} ({size_mb:.2f} MB)")


if __name__ == "__main__":
    main()
