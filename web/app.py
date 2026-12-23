"""CardioVision AI — Clean, Minimal CAMUS LV Segmentation & LVEF Demo Workstation.

Run inside WSL with ~/venv_camus activated:
    streamlit run /home/ayu/bootcamp/web/app.py --server.port 8501 --server.address 0.0.0.0
"""

from __future__ import annotations

import base64
import hashlib
import io
import json
import os
import re
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

_WEB_DIR = Path(__file__).resolve().parent
if str(_WEB_DIR) not in sys.path:
    sys.path.insert(0, str(_WEB_DIR))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import nibabel as nib
import numpy as np
import streamlit as st
import streamlit.components.v1 as components
import torch

try:
    from PIL import Image, ImageDraw
except ImportError:  # pragma: no cover
    Image = None
    ImageDraw = None

from lv_metrics import (
    BiplaneEFResult,
    EFResult,
    LVFrameMetrics,
    compute_biplane_ef,
    compute_dice,
    compute_ef,
    compute_lv_frame_metrics,
    nifti_slice_to_display,
    postprocess_lv_segmentation,
    render_overlay_rgb,
    render_pred_vs_gt_contour_rgb,
    spacing_xy_to_yx,
)
from ensemble_engine import (
    CHAMPION_4M_WEIGHTS,
    TRIO_2D_WEIGHTS,
    ensemble_checkpoints_status,
    fuse_ensemble_probs,
    load_c25d_cine,
    load_s2_maxvit,
    load_tm_convnext,
    match_frame_in_sequence,
    predict_c25d_probs,
    predict_s2_probs,
    predict_tm_probs,
    prepare_sequence_context,
)

# ---------------------------------------------------------------------------
# Paths & Constants (portable across local WSL and Hugging Face Spaces)
# ---------------------------------------------------------------------------
REPO_ROOT = _WEB_DIR.parent
from hf_bootstrap import ensure_models_from_hf, CACHE_ROOT as HF_CACHE_ROOT

_LOCAL_NN_RESULTS = Path(
    os.environ.get("nnUNet_results", str(REPO_ROOT / "nnUNet_data" / "nnUNet_results"))
)
_DEFAULT_NN_SUB = Path("Dataset001_CAMUS") / "nnUNetTrainer_250epochs__nnUNetResEncUNetMPlans__2d"
_BOOTSTRAPPED_PATHS = ensure_models_from_hf(
    nnunet_default_dir=_LOCAL_NN_RESULTS / _DEFAULT_NN_SUB,
    tm_path=REPO_ROOT / "teammate_handoff" / "best_fullfov_mtl_fold0.pth",
    s2_path=REPO_ROOT / "stage2_roi_fold0" / "best_stage2_roi_fold0.pth",
    c25d_path=REPO_ROOT / "cine25d_roi_fold0" / "best_cine25d_roi_fold0.pth",
)

RESULTS_ROOT = (
    (_LOCAL_NN_RESULTS if (_LOCAL_NN_RESULTS / _DEFAULT_NN_SUB / "fold_0").exists() else (HF_CACHE_ROOT / "nnUNet_results"))
    / "Dataset001_CAMUS"
)
DEFAULT_MODEL_DIR = _BOOTSTRAPPED_PATHS["nnunet_dir"]
RAW_CAMUS_DIR = Path(os.environ.get("CAMUS_DATA_DIR", "/home/ayu/data/camus/database_nifti"))
NNUNET_RAW_DIR = (
    Path(os.environ.get("nnUNet_raw", str(REPO_ROOT / "nnUNet_data" / "nnUNet_raw")))
    / "Dataset001_CAMUS"
)
SPLITS_PATH = (
    Path(
        os.environ.get(
            "nnUNet_preprocessed", str(REPO_ROOT / "nnUNet_data" / "nnUNet_preprocessed")
        )
    )
    / "Dataset001_CAMUS"
    / "splits_final.json"
)
EVAL_OUTPUT_DIR = REPO_ROOT / "eval_outputs"

CHECKPOINT_PRIORITY = [
    "checkpoint_final.safetensors",
    "checkpoint_best.safetensors",
    "checkpoint_latest.safetensors",
    "checkpoint_final.pth",
    "checkpoint_best.pth",
    "checkpoint_latest.pth",
]


# ---------------------------------------------------------------------------
# Clean CSS & UI Building Blocks
# ---------------------------------------------------------------------------
def inject_css() -> None:
    st.markdown(
        """
        <style>
        #MainMenu { visibility: hidden; }
        footer { visibility: hidden; }
        .block-container {
            padding-top: 1.5rem;
            padding-bottom: 2.5rem;
            max-width: 1200px;
            font-family: "Pretendard", "Apple SD Gothic Neo", "Malgun Gothic", -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
        }
        .stButton > button[kind="primary"] {
            background-color: #0f172a;
            border-color: #0f172a;
            color: #ffffff;
            border-radius: 7px;
            font-weight: 600;
            height: 2.55rem;
        }
        .stButton > button[kind="primary"]:hover {
            background-color: #1e293b;
            border-color: #1e293b;
            color: #ffffff;
        }
        .stDownloadButton > button {
            border-radius: 7px;
            font-size: 0.84rem;
            font-weight: 600;
        }
        .cv-empty {
            margin-top: 14px;
            padding: 44px 20px;
            border-radius: 10px;
            border: 1px dashed rgba(148,163,184,0.38);
            text-align: center;
            opacity: 0.70;
            font-size: 0.90rem;
            line-height: 1.6;
        }
        .cv-header {
            display: flex;
            flex-wrap: wrap;
            justify-content: space-between;
            align-items: flex-end;
            gap: 14px;
            padding: 6px 0 18px 0;
            margin-bottom: 18px;
            border-bottom: 1px solid rgba(148,163,184,0.28);
        }
        .cv-brand h1 {
            font-size: 1.55rem;
            font-weight: 700;
            letter-spacing: -0.025em;
            margin: 0 0 4px 0;
            line-height: 1.2;
        }
        .cv-brand p {
            font-size: 0.86rem;
            opacity: 0.68;
            margin: 0;
            letter-spacing: -0.01em;
        }
        .cv-meta {
            display: flex;
            flex-wrap: wrap;
            align-items: center;
            gap: 8px;
        }
        .cv-chip {
            display: inline-flex;
            align-items: center;
            gap: 6px;
            padding: 5px 10px;
            border-radius: 6px;
            font-size: 0.78rem;
            font-weight: 500;
            border: 1px solid rgba(148,163,184,0.28);
            background: rgba(148,163,184,0.06);
            font-variant-numeric: tabular-nums;
        }
        .cv-chip strong {
            font-weight: 700;
        }
        .cv-dot {
            display: inline-block;
            width: 7px;
            height: 7px;
            border-radius: 50%;
            flex-shrink: 0;
        }
        .cv-card {
            padding: 15px 16px;
            border-radius: 10px;
            border: 1px solid rgba(148,163,184,0.26);
            background: rgba(148,163,184,0.04);
            margin-bottom: 10px;
        }
        .cv-card-label {
            font-size: 0.78rem;
            font-weight: 500;
            opacity: 0.68;
            margin-bottom: 5px;
            letter-spacing: -0.01em;
        }
        .cv-card-val {
            font-size: 1.62rem;
            font-weight: 700;
            letter-spacing: -0.025em;
            line-height: 1.15;
            font-variant-numeric: tabular-nums;
        }
        .cv-pill {
            display: inline-block;
            margin-top: 7px;
            padding: 2px 8px;
            border-radius: 5px;
            font-size: 0.74rem;
            font-weight: 600;
            font-variant-numeric: tabular-nums;
        }
        .cv-side-legend {
            display: flex;
            flex-direction: column;
            gap: 5px;
            font-size: 0.80rem;
            opacity: 0.82;
        }
        .cv-side-legend-row {
            display: flex;
            align-items: center;
            gap: 7px;
        }
        .cv-side-note {
            margin-top: 10px;
            font-size: 0.74rem;
            opacity: 0.58;
            line-height: 1.45;
        }
        .stTabs [data-baseweb="tab-list"] {
            gap: 6px;
            border-bottom: 1px solid rgba(148,163,184,0.22);
            margin-bottom: 12px;
        }
        .stTabs [data-baseweb="tab"] {
            font-size: 0.90rem;
            font-weight: 600;
            padding: 8px 14px;
            letter-spacing: -0.01em;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def _grade_colors(ef: float) -> Tuple[str, str]:
    if ef >= 50.0:
        return "#15803d", "rgba(21,128,61,0.10)"
    if ef > 40.0:
        return "#b45309", "rgba(180,83,9,0.11)"
    return "#b91c1c", "rgba(185,28,28,0.10)"


def card(
    col: Any,
    label: str,
    value: str,
    sub: str = "",
    color: Optional[str] = None,
    bg: str = "rgba(148,163,184,0.12)",
    accent: Optional[str] = None,
) -> None:
    a_css = f"border-left:3px solid {accent};" if accent else ""
    c_css = f"color:{color};" if color else "opacity:0.78;"
    sub_html = f'<div><span class="cv-pill" style="{c_css}background:{bg};">{sub}</span></div>' if sub else ""
    col.markdown(
        f'<div class="cv-card" style="{a_css}">'
        f'<div class="cv-card-label">{label}</div>'
        f'<div class="cv-card-val">{value}</div>'
        f"{sub_html}</div>",
        unsafe_allow_html=True,
    )


def render_ef_gauge(
    ef: float,
    report: str,
    gt_ef: Optional[float] = None,
    quality: Optional[str] = None,
    subtitle: str = "2021 ESC 심부전 지침 기준",
) -> None:
    g_col, g_bg = _grade_colors(ef)
    pos = max(1.5, min(98.5, (ef / 80.0) * 100.0))

    gt_pin = ""
    right_tags = [
        f'<span style="display:inline-flex;align-items:center;gap:5px;">'
        f'<span class="cv-dot" style="background:{g_col};"></span>예측 <b>{ef:.1f}%</b></span>'
    ]
    if gt_ef is not None:
        gt_pos = max(1.5, min(98.5, (gt_ef / 80.0) * 100.0))
        gt_pin = (
            f'<div title="정답(GT) EF {gt_ef:.1f}%" '
            f'style="position:absolute;left:{gt_pos:.2f}%;top:-4px;transform:translateX(-50%);'
            f'width:15px;height:15px;border-radius:50%;background:#ffffff;border:2.5px solid #0f766e;z-index:4;"></div>'
        )
        right_tags.append(
            f'<span style="display:inline-flex;align-items:center;gap:5px;">'
            f'<span class="cv-dot" style="background:#0f766e;"></span>정답(GT) <b>{gt_ef:.1f}%</b> ({ef - gt_ef:+.1f}%p)</span>'
        )
    if quality:
        q_col = "#15803d" if quality == "Good" else ("#b45309" if quality == "Medium" else "#b91c1c")
        right_tags.append(
            f'<span style="display:inline-flex;align-items:center;gap:5px;">'
            f'<span class="cv-dot" style="background:{q_col};"></span>화질 <b>{quality}</b></span>'
        )

    st.markdown(
        f"""
        <div style="padding:18px 20px;border-radius:10px;border:1px solid rgba(148,163,184,0.28);
                    border-left:3px solid {g_col};background:{g_bg};margin-bottom:14px;">
            <div style="display:flex;flex-wrap:wrap;justify-content:space-between;align-items:flex-end;gap:10px;margin-bottom:14px;">
                <div>
                    <div style="font-size:0.76rem;font-weight:600;color:{g_col};letter-spacing:-0.01em;">{subtitle}</div>
                    <div style="font-size:1.34rem;font-weight:700;letter-spacing:-0.02em;margin-top:3px;">{report}</div>
                </div>
                <div style="font-size:0.82rem;display:flex;flex-wrap:wrap;gap:14px;font-variant-numeric:tabular-nums;">
                    {"".join(right_tags)}
                </div>
            </div>
            <div style="position:relative;height:7px;border-radius:999px;
                        background:linear-gradient(90deg,#dc2626 0%,#dc2626 50%,#d97706 50%,#d97706 62.5%,#16a34a 62.5%,#16a34a 100%);">
                {gt_pin}
                <div style="position:absolute;left:{pos:.2f}%;top:-5.5px;transform:translateX(-50%);
                            width:18px;height:18px;border-radius:50%;background:{g_col};border:2.5px solid #ffffff;
                            box-shadow:0 1px 4px rgba(15,23,42,0.35);z-index:5;"></div>
            </div>
            <div style="display:flex;justify-content:space-between;font-size:0.72rem;opacity:0.68;margin-top:8px;font-variant-numeric:tabular-nums;">
                <span>0%</span><span>저하 (≤40%)</span><span>40%</span><span>경도</span><span>50%</span><span>정상 범위 (≥50%)</span><span>80%</span>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


# ---------------------------------------------------------------------------
# Data & Model Helpers
# ---------------------------------------------------------------------------
def list_available_checkpoints(model_dir: Path, fold: int = 0) -> List[str]:
    fold_dir = model_dir / f"fold_{fold}"
    if not fold_dir.exists():
        return []
    found = [n for n in CHECKPOINT_PRIORITY if (fold_dir / n).exists()]
    for p in sorted(fold_dir.glob("checkpoint_*")):
        if p.name not in found and p.suffix in {".safetensors", ".pth"}:
            found.append(p.name)
    return found


def has_final_checkpoint(model_dir: Path, fold: int = 0) -> bool:
    fold_dir = model_dir / f"fold_{fold}"
    return (fold_dir / "checkpoint_final.safetensors").exists() or (fold_dir / "checkpoint_final.pth").exists()


def read_camus_cfg(pid: str, view: str = "4CH") -> Dict[str, Any]:
    """Read Info_4CH.cfg / Info_2CH.cfg from original CAMUS directory if available."""
    cfg_path = RAW_CAMUS_DIR / pid / f"Info_{view}.cfg"
    if not cfg_path.exists():
        return {}
    out: Dict[str, Any] = {}
    for line in cfg_path.read_text(encoding="utf-8", errors="ignore").splitlines():
        if ":" not in line:
            continue
        k, v = [x.strip() for x in line.split(":", 1)]
        out[k] = v
    if "EF" in out:
        try:
            out["EF_float"] = float(out["EF"])
        except ValueError:
            pass
    return out


@st.cache_resource(show_spinner="nnU-Net v2 모델 로드 중...")
def load_nnunet_predictor(model_dir_str: str, checkpoint_name: str, device_str: str):
    from nnunetv2.inference.predict_from_raw_data import nnUNetPredictor

    device = torch.device(device_str)
    predictor = nnUNetPredictor(
        tile_step_size=0.5,
        use_gaussian=True,
        use_mirroring=False,  # 심장 초음파 좌우 반전 금지
        perform_everything_on_device=(device.type == "cuda"),
        device=device,
        verbose=False,
        verbose_preprocessing=False,
        allow_tqdm=False,
    )
    predictor.initialize_from_trained_model_folder(model_dir_str, use_folds=(0,), checkpoint_name=checkpoint_name)
    return predictor


@st.cache_resource(show_spinner="최종 앙상블 모델(ConvNeXt · MaxViT · 2.5D Cine) 로드 중...")
def load_ensemble_bundle(device_str: str) -> Dict[str, Any]:
    """Load cached heterogeneous auxiliary models (TM, S2 MaxViT ROI, C25D 7-ch Cine ROI)."""
    status = ensemble_checkpoints_status()
    bundle: Dict[str, Any] = {"status": status}
    if status.get("TM"):
        bundle["TM"] = load_tm_convnext(device_str)
    if status.get("S2"):
        bundle["S2"] = load_s2_maxvit(device_str)
    if status.get("C25D"):
        bundle["C25D"] = load_c25d_cine(device_str)
    return bundle


def load_final_ensemble_json() -> Optional[Dict[str, Any]]:
    p = EVAL_OUTPUT_DIR / "eval_final_5model_analysis.json"
    if not p.exists():
        return None
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except Exception:
        return None


def predict_2d_frame_ensemble(
    predictor: Any,
    bundle: Dict[str, Any],
    arr_xy: np.ndarray,
    affine: np.ndarray,
    seq_ctx: Optional[Tuple[np.ndarray, Tuple[float, float, float, float], np.ndarray]] = None,
    union_fg_override: Optional[np.ndarray] = None,
    use_tta: bool = True,
) -> Tuple[np.ndarray, np.ndarray, float, str]:
    """Run live 4-Model Champion GeoMean (when sequence available) or 3-Model 2D Trio."""
    t0 = time.perf_counter()
    img_disp = nifti_slice_to_display(arr_xy)
    seg_m1, prob_m1_fp16, _ = predict_single_2d_frame(predictor, arr_xy, affine, return_probs=True)
    prob_dict: Dict[str, np.ndarray] = {"M1": prob_m1_fp16.astype(np.float32)}

    if "TM" in bundle:
        tm_model, tm_dev = bundle["TM"]
        prob_dict["TM"] = predict_tm_probs(tm_model, tm_dev, img_disp, use_tta=use_tta)

    # Stage-1 foreground mask for Heart-ROI crop (100% leak-free predicted foreground)
    if union_fg_override is not None:
        s1_fg = union_fg_override.astype(bool)
    elif "TM" in prob_dict:
        p_s1 = 0.5 * prob_dict["M1"] + 0.5 * prob_dict["TM"]
        s1_fg = postprocess_lv_segmentation(np.argmax(p_s1, axis=0).astype(np.uint8)) > 0
    else:
        s1_fg = seg_m1 > 0

    roi_valid_mask: Optional[np.ndarray] = None
    if "S2" in bundle:
        s2_model, s2_dev, s2_sz = bundle["S2"]
        p_s2, v_s2 = predict_s2_probs(s2_model, s2_dev, img_disp, s1_fg, img_size=s2_sz, use_tta=use_tta)
        prob_dict["S2"] = p_s2
        roi_valid_mask = v_s2

    used_mode = "3종 2D 트리오"
    if seq_ctx is not None and "C25D" in bundle:
        seq_thw, stats, summary_2ch = seq_ctx
        t_idx = match_frame_in_sequence(seq_thw, img_disp)
        if t_idx is not None:
            c_model, c_dev, c_sz = bundle["C25D"]
            p_c25d, v_c25d = predict_c25d_probs(
                c_model, c_dev, seq_thw, t_idx, s1_fg, stats, summary_2ch, img_size=c_sz, use_tta=use_tta
            )
            prob_dict["C25D"] = p_c25d
            roi_valid_mask = v_c25d if roi_valid_mask is None else (roi_valid_mask | v_c25d)
            used_mode = "4종 2.5D 기하평균"

    if "C25D" in prob_dict:
        seg_pp, probs_fp16 = fuse_ensemble_probs(
            prob_dict, CHAMPION_4M_WEIGHTS, fusion_mode="geomean", roi_valid_mask=roi_valid_mask
        )
    else:
        seg_pp, probs_fp16 = fuse_ensemble_probs(
            prob_dict, TRIO_2D_WEIGHTS, fusion_mode="arithmetic", roi_valid_mask=roi_valid_mask
        )

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return seg_pp, probs_fp16, elapsed_ms, used_mode


def discover_model_dirs() -> List[Tuple[str, Path]]:
    """Discover active nnU-Net model folders under Dataset001_CAMUS with clean labels."""
    friendly = {
        "nnUNetTrainer_250epochs__nnUNetResEncUNetMPlans__2d": "Model 1 · Standard 250ep",
        "nnUNetTrainerNoMirroring_CardiacOpt__nnUNetResEncUNetMPlans__2d": "Model 3 · CardiacOpt",
    }
    hidden = {
        "nnUNetTrainerNoMirroring__nnUNetResEncUNetMPlans__2d",
    }
    order = [
        "nnUNetTrainer_250epochs__nnUNetResEncUNetMPlans__2d",
        "nnUNetTrainerNoMirroring_CardiacOpt__nnUNetResEncUNetMPlans__2d",
    ]
    found: List[Tuple[str, Path]] = []
    if RESULTS_ROOT.exists():
        dirs = [
            p for p in RESULTS_ROOT.iterdir()
            if p.is_dir() and (p / "fold_0").exists() and p.name not in hidden
        ]
        dirs.sort(key=lambda p: (order.index(p.name) if p.name in order else 99, p.name))
        for p in dirs:
            base = friendly.get(p.name, p.name.split("__")[0])
            tag = "완료" if has_final_checkpoint(p, fold=0) else "진행 중"
            found.append((f"{base} ({tag})", p))
    if not found:
        found.append(("Model 1 · Standard 250ep", DEFAULT_MODEL_DIR))
    return found


def load_nifti_from_bytes(file_bytes: bytes, filename: str = "upload.nii.gz") -> Tuple[np.ndarray, np.ndarray, Tuple[float, ...]]:
    suffix = ".nii.gz" if filename.lower().endswith(".gz") else ".nii"
    with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tf:
        tf.write(file_bytes)
        tmp_path = Path(tf.name)
    try:
        nii = nib.load(str(tmp_path))
        return nii.get_fdata(dtype=np.float32), nii.affine.copy(), tuple(float(z) for z in nii.header.get_zooms())
    finally:
        tmp_path.unlink(missing_ok=True)


def load_nifti_from_path(path: Path) -> Tuple[np.ndarray, np.ndarray, Tuple[float, ...]]:
    nii = nib.load(str(path))
    return nii.get_fdata(dtype=np.float32), nii.affine.copy(), tuple(float(z) for z in nii.header.get_zooms())


def load_model_dice_summary(model_dir: Path, fold: int = 0) -> Optional[Dict[str, Any]]:
    """Load model LV Dice and overall foreground mean Dice (LV/MYO/LA) for display."""
    out: Dict[str, Any] = {}

    # 1. Raw nnU-Net validation summary.json (works for any model_dir)
    summary_path = model_dir / f"fold_{fold}" / "validation" / "summary.json"
    if summary_path.exists():
        try:
            sd = json.loads(summary_path.read_text(encoding="utf-8"))
            mean_d = sd.get("mean", {})
            raw_lv = float(mean_d.get("1", {}).get("Dice", float("nan")))
            raw_myo = float(mean_d.get("2", {}).get("Dice", float("nan")))
            raw_la = float(mean_d.get("3", {}).get("Dice", float("nan")))
            raw_fg = float(sd.get("foreground_mean", {}).get("Dice", float("nan")))
            out.update({
                "raw_lv": raw_lv,
                "raw_myo": raw_myo,
                "raw_la": raw_la,
                "raw_mean": raw_fg,
            })
        except Exception:
            pass

    # 2. Post-processed evaluation JSON (if matching default Model 1 directory)
    eval_json = EVAL_OUTPUT_DIR / "eval_nnunet_fold0.json"
    if eval_json.exists() and model_dir.resolve() == DEFAULT_MODEL_DIR.resolve():
        try:
            ed = json.loads(eval_json.read_text(encoding="utf-8"))
            ov = ed.get("overall", {})
            lv = float(ov["lv_dice"]["mean"])
            myo = float(ov["myo_dice"]["mean"])
            la = float(ov["la_dice"]["mean"])
            out.update({
                "lv": lv,
                "myo": myo,
                "la": la,
                "mean": (lv + myo + la) / 3.0,
                "source_label": "후처리 적용",
            })
        except Exception:
            pass

    # Fallback to raw summary values if no post-processed JSON matched
    if "lv" not in out and "raw_lv" in out and not np.isnan(out["raw_lv"]):
        out.update({
            "lv": out["raw_lv"],
            "myo": out["raw_myo"],
            "la": out["raw_la"],
            "mean": out["raw_mean"],
            "source_label": "원본 예측",
        })

    return out if ("lv" in out and not np.isnan(out["lv"])) else None


def _align_probs_to_display(probs_npy: np.ndarray, seg_disp_raw: np.ndarray) -> np.ndarray:
    """Align nnU-Net probability map (C, [1,] H, W) to display-oriented (C, H, W) matching seg_disp_raw."""
    p = np.asarray(probs_npy, dtype=np.float32)
    if p.ndim == 4:
        p = p[:, 0, :, :]  # (C, H, W)
    c_argmax = np.argmax(p, axis=0)
    candidates = [
        (c_argmax, p),
        (c_argmax[::-1, :], p[:, ::-1, :]),
        (c_argmax[:, ::-1], p[:, :, ::-1]),
        (c_argmax[::-1, ::-1], p[:, ::-1, ::-1]),
        (c_argmax.T, np.transpose(p, (0, 2, 1))),
    ]
    best_p = p
    best_match = -1.0
    for seg_cand, p_cand in candidates:
        if seg_cand.shape == seg_disp_raw.shape:
            match = float(np.mean(seg_cand == seg_disp_raw))
            if match > best_match:
                best_match = match
                best_p = p_cand
    return np.ascontiguousarray(best_p, dtype=np.float16)


def predict_single_2d_frame(
    predictor: Any,
    arr_xy: np.ndarray,
    affine: np.ndarray,
    return_probs: bool = False,
):
    arr_3d = arr_xy.astype(np.float32)[..., np.newaxis]
    aff_3d = affine.copy()
    aff_3d[:3, 2] = np.array([0.0, 0.0, 1.0], dtype=np.float64)

    rw_cls = predictor.plans_manager.image_reader_writer_class
    rw = rw_cls() if callable(rw_cls) else rw_cls

    t0 = time.perf_counter()
    probs_disp = None
    with tempfile.TemporaryDirectory() as tmpdir:
        in_path = Path(tmpdir) / "frame_0000.nii.gz"
        out_path = Path(tmpdir) / "frame_seg.nii.gz"
        out_img = nib.Nifti1Image(arr_3d, aff_3d)
        out_img.set_data_dtype(np.float32)
        nib.save(out_img, str(in_path))

        img_npy, props = rw.read_images([str(in_path)])
        pred_out = predictor.predict_single_npy_array(
            img_npy,
            props,
            segmentation_previous_stage=None,
            output_file_truncated=None,
            save_or_return_probabilities=return_probs,
        )
        if return_probs and isinstance(pred_out, tuple):
            seg_npy, probs_npy = pred_out
        else:
            seg_npy, probs_npy = pred_out, None
        if seg_npy.ndim == 2:
            seg_npy = seg_npy[np.newaxis, ...]
        rw.write_seg(seg_npy.astype(np.uint8), str(out_path), props)

        seg_arr = np.rint(nib.load(str(out_path)).get_fdata()).astype(np.uint8)
        seg_xy = seg_arr[..., 0] if seg_arr.ndim == 3 else seg_arr

    seg_disp_raw = nifti_slice_to_display(seg_xy)
    if return_probs and probs_npy is not None:
        probs_disp = _align_probs_to_display(probs_npy, seg_disp_raw)

    seg_disp = postprocess_lv_segmentation(seg_disp_raw)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    if return_probs:
        return seg_disp, probs_disp, elapsed_ms
    return seg_disp, elapsed_ms


def apply_temporal_probability_smoothing(
    probs_list: List[np.ndarray],
    neighbor_weight: float = 0.18,
) -> List[np.ndarray]:
    """Smooth per-frame 3-class softmax probabilities across adjacent frames (t-1, t, t+1).

    Uses [w, 1-2w, w] for interior frames and half-weight [1-0.5w, 0.5w] at sequence endpoints
    so peak ED/ES amplitudes are preserved while frame-to-frame boundary jitter is reduced.
    """
    n_f = len(probs_list)
    if n_f <= 1 or neighbor_weight <= 0.0:
        return [postprocess_lv_segmentation(np.argmax(p, axis=0).astype(np.uint8)) for p in probs_list]

    w = float(max(0.0, min(0.35, neighbor_weight)))
    w_end = 0.5 * w
    smoothed_segs: List[np.ndarray] = []
    for t in range(n_f):
        p_cur = probs_list[t].astype(np.float32)
        if t == 0:
            p_blend = (1.0 - w_end) * p_cur + w_end * probs_list[1].astype(np.float32)
        elif t == n_f - 1:
            p_blend = (1.0 - w_end) * p_cur + w_end * probs_list[n_f - 2].astype(np.float32)
        else:
            p_blend = (
                w * probs_list[t - 1].astype(np.float32)
                + (1.0 - 2.0 * w) * p_cur
                + w * probs_list[t + 1].astype(np.float32)
            )
        seg_raw = np.argmax(p_blend, axis=0).astype(np.uint8)
        smoothed_segs.append(postprocess_lv_segmentation(seg_raw))
    return smoothed_segs


def get_fold0_val_patients() -> List[str]:
    if not SPLITS_PATH.exists():
        return []
    try:
        splits = json.loads(SPLITS_PATH.read_text(encoding="utf-8"))
        return sorted({cid.split("_")[1] for cid in splits[0]["val"] if len(cid.split("_")) >= 2})
    except Exception:
        return []


def parse_live_training_log(model_dir: Path, fold: int = 0) -> Optional[Dict[str, Any]]:
    fold_dir = model_dir / f"fold_{fold}"
    logs = sorted(fold_dir.glob("training_log_*.txt"))
    if not logs:
        return None
    text = logs[-1].read_text(encoding="utf-8", errors="ignore")
    epochs = [int(m) for m in re.findall(r"Epoch\s+(\d+)", text)]
    dices = re.findall(
        r"Pseudo dice \[np\.float64\(([0-9.]+)\),\s*np\.float64\(([0-9.]+)\),\s*np\.float64\(([0-9.]+)\)\]",
        text,
    ) or re.findall(r"Pseudo dice \[([0-9.]+),\s*([0-9.]+),\s*([0-9.]+)\]", text)
    best_emas = [float(m) for m in re.findall(r"New best EMA pseudo Dice:\s*([0-9.]+)", text)]
    ep_times = [float(m) for m in re.findall(r"Epoch time:\s*([0-9.]+)\s*s", text)]
    if not epochs:
        return None
    # Find epoch index of the final best EMA update
    best_ep = None
    cur_scan_ep = 0
    for line in text.splitlines():
        m_ep = re.search(r"Epoch\s+(\d+)", line)
        if m_ep:
            cur_scan_ep = int(m_ep.group(1))
        if "New best EMA pseudo Dice:" in line:
            best_ep = cur_scan_ep + 1
    # Parse per-epoch history for polished training curve
    blocks = re.split(r"Epoch\s+(\d+)\s*\n", text)
    h_eps: List[int] = []
    h_tr: List[float] = []
    h_va: List[float] = []
    h_lv: List[float] = []
    h_mean: List[float] = []
    for i in range(1, len(blocks) - 1, 2):
        ep_num = int(blocks[i])
        body = blocks[i + 1]
        tl = re.search(r"train_loss\s+(-?[0-9.]+)", body)
        vl = re.search(r"val_loss\s+(-?[0-9.]+)", body)
        pd = re.search(
            r"Pseudo dice \[np\.float64\(([0-9.]+)\),\s*np\.float64\(([0-9.]+)\),\s*np\.float64\(([0-9.]+)\)\]",
            body,
        ) or re.search(r"Pseudo dice \[([0-9.]+),\s*([0-9.]+),\s*([0-9.]+)\]", body)
        if tl and vl and pd:
            lv_v, myo_v, la_v = map(float, pd.groups())
            h_eps.append(ep_num + 1)
            h_tr.append(float(tl.group(1)))
            h_va.append(float(vl.group(1)))
            h_lv.append(lv_v)
            h_mean.append((lv_v + myo_v + la_v) / 3.0)

    h_mean_ema: List[float] = []
    h_lv_ema: List[float] = []
    for m_v, lv_v in zip(h_mean, h_lv):
        h_mean_ema.append(m_v if not h_mean_ema else 0.9 * h_mean_ema[-1] + 0.1 * m_v)
        h_lv_ema.append(lv_v if not h_lv_ema else 0.9 * h_lv_ema[-1] + 0.1 * lv_v)

    # nnU-Net epochs are 0-indexed (Epoch 0 .. Epoch 249 = 250 epochs total)
    last_ep_idx = epochs[-1]
    last_ep_finished = len(ep_times) >= len(epochs) or ("Training done." in text)
    completed_ep = min(250, last_ep_idx + 1 if last_ep_finished else last_ep_idx)
    is_done = completed_ep >= 250 or ("Training done." in text)
    lv, myo, la = (float(dices[-1][0]), float(dices[-1][1]), float(dices[-1][2])) if dices else (0.0, 0.0, 0.0)
    avg_sec = float(np.mean(ep_times[-10:])) if ep_times else 98.0
    total_hr = float(np.sum(ep_times)) / 3600.0 if ep_times else 0.0
    return {
        "current_epoch": completed_ep,
        "total_epochs": 250,
        "is_done": is_done,
        "best_epoch": best_ep,
        "total_hr": total_hr,
        "latest_lv": lv,
        "latest_myo": myo,
        "latest_la": la,
        "best_ema": best_emas[-1] if best_emas else 0.0,
        "avg_sec": avg_sec,
        "eta_hr": 0.0 if is_done else max(0.0, (250 - completed_ep) * avg_sec / 3600.0),
        "progress_png": fold_dir / "progress.png",
        "history": {
            "epochs": h_eps,
            "train_loss": h_tr,
            "val_loss": h_va,
            "lv_dice": h_lv,
            "mean_dice": h_mean,
            "lv_ema": h_lv_ema,
            "mean_ema": h_mean_ema,
        },
    }


# ---------------------------------------------------------------------------
# Plotting & Export Helpers
# ---------------------------------------------------------------------------
def plot_overlay(
    img_2d: np.ndarray,
    seg_2d: np.ndarray,
    metrics: LVFrameMetrics,
    title: str,
    contour_only: bool,
    contour_width: int,
    lv_only: bool,
    show_long_axis: bool,
    alpha: float,
    show_simpson_disks: bool = False,
):
    ov = render_overlay_rgb(
        img_2d, seg_2d, alpha=alpha, lv_only=lv_only, show_contour=True,
        contour_only=contour_only, contour_width=contour_width,
    )
    fig, ax = plt.subplots(figsize=(6.0, 4.7), facecolor="#0b1120")
    ax.set_facecolor("#0b1120")
    ax.imshow(ov)

    anat_h = [Line2D([0], [0], color="#ff4747", lw=2.3, label="LV")]
    if not lv_only:
        anat_h.extend([Line2D([0], [0], color="#33d173", lw=2.3, label="MYO"), Line2D([0], [0], color="#409eff", lw=2.3, label="LA")])
    leg1 = ax.legend(handles=anat_h, loc="upper left", fontsize=7.6, facecolor="#0f172a", edgecolor="#334155", labelcolor="#f8fafc", framealpha=0.88)
    ax.add_artist(leg1)

    if show_long_axis and metrics.apex_yx is not None and metrics.base_yx is not None:
        if show_simpson_disks and metrics.disk_chords_yx:
            for (y1, x1), (y2, x2) in metrics.disk_chords_yx:
                ax.plot([x1, x2], [y1, y2], color="#38bdf8", lw=1.0, alpha=0.58)
        ay, ax_x = metrics.apex_yx
        by, bx = metrics.base_yx
        h_l = ax.plot([ax_x, bx], [ay, by], color="#00f5ff", lw=2.0, ls="--", label=f"L = {metrics.length_cm:.2f} cm")[0]
        h_a = ax.scatter([ax_x], [ay], color="#ffe600", edgecolors="black", s=80, marker="^", zorder=5, label="Apex")
        h_b = ax.scatter([bx], [by], color="#00f5ff", edgecolors="black", s=70, marker="o", zorder=5, label="Mitral")
        meas_handles = [h_l, h_a, h_b]
        if show_simpson_disks and metrics.disk_chords_yx:
            meas_handles.append(Line2D([0], [0], color="#38bdf8", lw=1.2, alpha=0.8, label="Simpson 20-Disks"))
        ax.legend(handles=meas_handles, loc="upper right", fontsize=7.6, facecolor="#0f172a", edgecolor="#334155", labelcolor="#f8fafc", framealpha=0.88)

    ax.set_title(
        f"{title}\nArea {metrics.area_cm2:.2f} cm²  ·  L {metrics.length_cm:.2f} cm",
        color="#f1f5f9", fontsize=9.8, fontweight="bold", pad=8,
    )
    ax.axis("off")
    fig.tight_layout()
    return fig


def plot_overlap(img_2d: np.ndarray, pred_seg: np.ndarray, gt_seg: np.ndarray, title: str, contour_width: int):
    ov = render_pred_vs_gt_contour_rgb(img_2d, pred_seg, gt_seg, contour_width=contour_width, highlight_diff=True)
    fig, ax = plt.subplots(figsize=(6.0, 4.7), facecolor="#0b1120")
    ax.set_facecolor("#0b1120")
    ax.imshow(ov)
    handles = [
        Line2D([0], [0], color="#ff4747", lw=2.4, label="AI Pred (LV)"),
        Line2D([0], [0], color="#26f273", lw=2.4, label="Doctor GT (LV)"),
        Line2D([0], [0], color="#ffeb40", lw=2.4, label="Exact Overlap"),
    ]
    ax.legend(handles=handles, loc="upper left", fontsize=7.6, facecolor="#0f172a", edgecolor="#334155", labelcolor="#f8fafc", framealpha=0.88)
    ax.set_title(title, color="#f8fafc", fontsize=10.0, fontweight="bold", pad=7)
    ax.axis("off")
    fig.tight_layout()
    return fig


def plot_training_curve(live: Dict[str, Any]):
    """Render clean, high-contrast side-by-side Validation Dice & Loss curves (light clinical style)."""
    hist = live.get("history") or {}
    eps = hist.get("epochs", [])
    tr = hist.get("train_loss", [])
    va = hist.get("val_loss", [])
    lv_ema = hist.get("lv_ema", [])
    m_raw = hist.get("mean_dice", [])
    m_ema = hist.get("mean_ema", [])

    fig, (ax_d, ax_l) = plt.subplots(1, 2, figsize=(12.2, 4.1), dpi=160, facecolor="#ffffff")
    max_ep = max(eps)
    skip = min(8, max(0, len(eps) // 10))

    # --- Panel 1: Validation Dice ---
    ax_d.set_facecolor("#ffffff")
    ax_d.plot(eps, m_raw, color="#93c5fd", lw=0.9, alpha=0.35)
    ax_d.plot(eps, lv_ema, color="#059669", lw=2.3, label="LV Dice (EMA)")
    ax_d.plot(eps, m_ema, color="#2563eb", lw=2.1, label="3-Class Mean (EMA)")

    for ref_y in (0.90, 0.95):
        ax_d.axhline(ref_y, color="#cbd5e1", ls="--", lw=0.9, zorder=1)

    if lv_ema:
        ax_d.scatter([eps[-1]], [lv_ema[-1]], color="#059669", s=36, zorder=5)
        ax_d.annotate(
            f"LV {lv_ema[-1]:.4f}",
            xy=(eps[-1], lv_ema[-1]),
            xytext=(-78, 8),
            textcoords="offset points",
            color="#065f46",
            fontsize=8.6,
            fontweight="bold",
        )
    if m_ema:
        best_i = int(np.argmax(m_ema))
        bx, by = eps[best_i], m_ema[best_i]
        ax_d.scatter([bx], [by], color="#2563eb", s=40, zorder=5)
        ax_d.annotate(
            f"Best {by:.4f} (Ep {bx})",
            xy=(bx, by),
            xytext=(-112 if bx > 0.65 * max_ep else 8, -17),
            textcoords="offset points",
            color="#1e40af",
            fontsize=8.4,
            fontweight="bold",
        )

    d_tail = m_ema[skip:] if len(m_ema) > skip else m_ema
    d_lo = max(0.50, min(0.84, (min(d_tail) - 0.04) if d_tail else 0.75))
    d_hi = min(1.00, (max(lv_ema) + 0.03) if lv_ema else 0.98)
    ax_d.set_ylim(d_lo, d_hi)
    ax_d.set_xlim(1, max_ep)
    ax_d.set_title("Validation Dice (Higher is Better)", loc="left", color="#0f172a", fontsize=10.5, fontweight="bold", pad=10)
    ax_d.set_xlabel("Epoch", color="#475569", fontsize=9.2, labelpad=6)
    ax_d.set_ylabel("Pseudo Dice", color="#475569", fontsize=9.2, labelpad=6)
    ax_d.legend(loc="lower right", frameon=True, facecolor="#ffffff", edgecolor="#e2e8f0", fontsize=8.6)

    # --- Panel 2: Loss ---
    ax_l.set_facecolor("#ffffff")
    ax_l.plot(eps, tr, color="#1d4ed8", lw=2.1, label="Train Loss")
    ax_l.plot(eps, va, color="#dc2626", lw=1.7, alpha=0.88, label="Val Loss")

    l_tail = (tr[skip:] + va[skip:]) if len(tr) > skip else (tr + va)
    l_lo = min(l_tail) - 0.05 if l_tail else -1.0
    l_hi = max(l_tail) + 0.08 if l_tail else 0.0
    ax_l.set_ylim(l_lo, l_hi)
    ax_l.set_xlim(1, max_ep)
    ax_l.set_title("Loss Curve (Lower is Better)", loc="left", color="#0f172a", fontsize=10.5, fontweight="bold", pad=10)
    ax_l.set_xlabel("Epoch", color="#475569", fontsize=9.2, labelpad=6)
    ax_l.set_ylabel("Loss (Dice + CE)", color="#475569", fontsize=9.2, labelpad=6)
    ax_l.legend(loc="upper right", frameon=True, facecolor="#ffffff", edgecolor="#e2e8f0", fontsize=8.6)

    for ax in (ax_d, ax_l):
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.spines["left"].set_color("#cbd5e1")
        ax.spines["bottom"].set_color("#cbd5e1")
        ax.grid(True, axis="y", color="#e2e8f0", lw=0.8)
        ax.grid(False, axis="x")
        ax.tick_params(colors="#475569", labelsize=8.8)

    fig.tight_layout(w_pad=3.0)
    return fig


def plot_triptych(img_2d: np.ndarray, pred_seg: np.ndarray, gt_seg: np.ndarray, label: str, dice_val: float, contour_only: bool, contour_width: int, lv_only: bool, alpha: float):
    pred_ov = render_overlay_rgb(img_2d, pred_seg, alpha=alpha, lv_only=lv_only, show_contour=True, contour_only=contour_only, contour_width=contour_width)
    gt_ov = render_overlay_rgb(img_2d, gt_seg, alpha=alpha, lv_only=lv_only, show_contour=True, contour_only=contour_only, contour_width=contour_width)
    fig, axes = plt.subplots(1, 3, figsize=(13.0, 4.0), facecolor="#0b1120")
    for ax, arr, t, cmap in [
        (axes[0], img_2d, f"{label} — Original", "gray"),
        (axes[1], pred_ov, f"{label} — AI Pred (Dice={dice_val:.4f})", None),
        (axes[2], gt_ov, f"{label} — Doctor GT", None),
    ]:
        ax.set_facecolor("#0b1120")
        ax.imshow(arr, cmap=cmap)
        ax.set_title(t, color="#f8fafc", fontsize=9.6, fontweight="bold")
        ax.axis("off")
    fig.tight_layout()
    return fig


def render_interactive_echo_player(
    imgs: List[np.ndarray],
    segs: List[np.ndarray],
    metrics_list: List[LVFrameMetrics],
    ed_idx: int,
    es_idx: int,
    contour_only: bool,
    contour_width: int,
    lv_only: bool,
    alpha: float,
    show_long_axis: bool,
    gt_segs: Optional[List[np.ndarray]] = None,
    show_gt_overlap: bool = False,
) -> None:
    """Embed a 60fps HTML5 interactive cardiac echo video player with seek bar, play/pause, speed, and ED/ES jump."""
    if Image is None or ImageDraw is None or not imgs:
        st.warning("Pillow가 설치되어 있지 않아 인터랙티브 플레이어를 표시할 수 없습니다.")
        return

    n_f = len(imgs)
    frames_b64: List[str] = []
    meta_list: List[Dict[str, Any]] = []
    use_overlap = bool(show_gt_overlap and gt_segs is not None)

    for idx in range(n_f):
        if use_overlap:
            ov = render_pred_vs_gt_contour_rgb(
                imgs[idx], segs[idx], gt_segs[idx],
                contour_width=contour_width, highlight_diff=True,
            )
        else:
            ov = render_overlay_rgb(
                imgs[idx], segs[idx], alpha=alpha, lv_only=lv_only, show_contour=True,
                contour_only=contour_only, contour_width=contour_width,
            )
        im = Image.fromarray(ov)
        draw = ImageDraw.Draw(im)
        m = metrics_list[idx]
        if show_long_axis and not use_overlap and m.apex_yx is not None and m.base_yx is not None:
            ay, ax_x = int(round(m.apex_yx[0])), int(round(m.apex_yx[1]))
            by, bx = int(round(m.base_yx[0])), int(round(m.base_yx[1]))
            steps = max(8, int(np.hypot(ax_x - bx, ay - by) / 10))
            for s in range(0, steps, 2):
                t0, t1 = s / steps, min(1.0, (s + 1) / steps)
                draw.line(
                    [(ax_x + (bx - ax_x) * t0, ay + (by - ay) * t0), (ax_x + (bx - ax_x) * t1, ay + (by - ay) * t1)],
                    fill=(0, 245, 255),
                    width=2,
                )
            r = 5
            draw.polygon([(ax_x, ay - r - 1), (ax_x - r, ay + r), (ax_x + r, ay + r)], fill=(255, 230, 0), outline=(0, 0, 0))
            draw.ellipse([bx - r, by - r, bx + r, by + r], fill=(0, 245, 255), outline=(0, 0, 0))

        buf = io.BytesIO()
        im.save(buf, format="JPEG", quality=88)
        frames_b64.append("data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode("ascii"))

        dice_val = compute_dice(segs[idx] == 1, gt_segs[idx] == 1) if gt_segs is not None else None
        meta_list.append(
            {
                "f": idx + 1,
                "a": round(m.area_cm2, 2),
                "l": round(m.length_cm, 2),
                "v": round(m.volume_ml, 1),
                "tag": "ED" if idx == ed_idx else ("ES" if idx == es_idx else ""),
                "dice": round(dice_val, 4) if dice_val is not None else None,
            }
        )

    ed_pct = (ed_idx / max(1, n_f - 1)) * 100.0
    es_pct = (es_idx / max(1, n_f - 1)) * 100.0

    def _tick_pos_css(pct: float) -> str:
        if pct <= 10.0:
            return "left: 0%; transform: none;"
        if pct >= 90.0:
            return "right: 0%; left: auto; transform: none;"
        return f"left: {pct:.2f}%; transform: translateX(-50%);"

    ed_pos_css = _tick_pos_css(ed_pct)
    es_pos_css = _tick_pos_css(es_pct)
    frames_json = json.dumps(frames_b64)
    meta_json = json.dumps(meta_list)

    legend_txt = (
        '<span class="ldot" style="background:#ff4747;"></span>예측 '
        '<span class="ldot" style="background:#26f273;"></span>정답(GT) '
        '<span class="ldot" style="background:#ffeb40;"></span>일치'
        if use_overlap
        else (
            '<span class="ldot" style="background:#ff4747;"></span>LV'
            + ("" if lv_only else ' <span class="ldot" style="background:#33d173;"></span>MYO <span class="ldot" style="background:#409eff;"></span>LA')
            + ' <span style="opacity:0.65;">· --- L</span>'
        )
    )
    html = f"""
    <!doctype html>
    <html>
    <head>
    <meta charset="utf-8" />
    <style>
      * {{ box-sizing: border-box; font-family: "Pretendard", "Apple SD Gothic Neo", "Malgun Gothic", -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif; }}
      body {{ margin: 0; padding: 0; background: transparent; color: #f1f5f9; }}
      .player {{
        background: #0b1120;
        border: 1px solid #1e293b;
        border-radius: 10px;
        overflow: hidden;
      }}
      .hud {{
        display: flex; flex-wrap: wrap; justify-content: space-between; align-items: center;
        padding: 9px 14px; background: #0f172a; border-bottom: 1px solid #1e293b;
        font-size: 12.5px; gap: 6px; font-variant-numeric: tabular-nums;
      }}
      .hud-left {{ display: flex; align-items: center; gap: 8px; font-weight: 600; }}
      .hud-right {{ color: #cbd5e1; font-size: 12px; }}
      .badge {{
        display: inline-block; padding: 1px 7px; border-radius: 4px; font-size: 10.5px; font-weight: 700; letter-spacing: 0.02em;
      }}
      .badge-ed {{ background: rgba(22,163,74,0.22); color: #4ade80; border: 1px solid rgba(74,222,128,0.40); }}
      .badge-es {{ background: rgba(234,88,12,0.22); color: #fb923c; border: 1px solid rgba(251,146,60,0.40); }}
      .stage {{
        position: relative; background: #000; display: flex; justify-content: center; align-items: center;
        height: 390px; cursor: pointer; user-select: none;
      }}
      .stage img {{ max-width: 100%; max-height: 100%; object-fit: contain; display: block; }}
      .legend {{
        position: absolute; top: 9px; left: 10px; background: rgba(15,23,42,0.82);
        border: 1px solid #334155; border-radius: 6px; padding: 4px 9px; font-size: 11px; color: #e2e8f0;
        display: inline-flex; align-items: center; gap: 5px;
      }}
      .ldot {{ display: inline-block; width: 7px; height: 7px; border-radius: 50%; margin-left: 3px; }}
      .ldot:first-child {{ margin-left: 0; }}
      .controls {{ padding: 11px 14px 13px 14px; background: #0f172a; border-top: 1px solid #1e293b; }}
      .scrub-wrap {{ position: relative; padding: 4px 0 18px 0; }}
      input[type="range"] {{
        width: 100%; accent-color: #94a3b8; cursor: pointer; height: 5px; margin: 0;
      }}
      .tick {{
        position: absolute; top: 20px; white-space: nowrap;
        font-size: 10px; font-weight: 600; padding: 1px 6px; border-radius: 4px; cursor: pointer;
      }}
      .tick-ed {{ {ed_pos_css} color: #4ade80; background: rgba(22,163,74,0.16); }}
      .tick-es {{ {es_pos_css} color: #fb923c; background: rgba(234,88,12,0.16); }}
      .btn-row {{
        display: flex; flex-wrap: wrap; align-items: center; justify-content: space-between; gap: 6px; margin-top: 4px;
      }}
      .btn-group {{ display: flex; align-items: center; gap: 5px; flex-wrap: wrap; }}
      button, select {{
        background: #1e293b; color: #e2e8f0; border: 1px solid #334155; border-radius: 6px;
        padding: 5px 10px; font-size: 11.5px; font-weight: 600; cursor: pointer;
      }}
      button:hover, select:hover {{ background: #334155; }}
      .btn-primary {{ background: #f1f5f9; color: #0f172a; border-color: #f1f5f9; }}
      .btn-primary:hover {{ background: #e2e8f0; }}
      .btn-ed {{ color: #4ade80; border-color: rgba(74,222,128,0.35); }}
      .btn-es {{ color: #fb923c; border-color: rgba(251,146,60,0.35); }}
    </style>
    </head>
    <body>
      <div class="player">
        <div class="hud">
          <div class="hud-left">
            <span id="hudFrame">Frame 1 / {n_f}</span>
            <span id="hudBadge"></span>
          </div>
          <div class="hud-right" id="hudMetrics"></div>
        </div>
        <div class="stage" id="stage" title="클릭하여 재생 / 일시정지">
          <img id="frameImg" />
          <div class="legend">{legend_txt}</div>
        </div>
        <div class="controls">
          <div class="scrub-wrap">
            <input type="range" id="scrubber" min="0" max="{n_f - 1}" value="{ed_idx}" step="1" />
            <span class="tick tick-ed" id="tickEd" title="ED 프레임으로 이동">ED F{ed_idx + 1}</span>
            <span class="tick tick-es" id="tickEs" title="ES 프레임으로 이동">ES F{es_idx + 1}</span>
          </div>
          <div class="btn-row">
            <div class="btn-group">
              <button class="btn-primary" id="btnPlay">❚❚ 일시정지</button>
              <button id="btnPrev">‹ 이전</button>
              <button id="btnNext">다음 ›</button>
              <button class="btn-ed" id="btnEd">ED</button>
              <button class="btn-es" id="btnEs">ES</button>
            </div>
            <div class="btn-group">
              <select id="selSpeed" title="재생 속도">
                <option value="2.5">0.25x</option>
                <option value="5">0.5x</option>
                <option value="10" selected>1.0x</option>
                <option value="15">1.5x</option>
                <option value="20">2.0x</option>
              </select>
              <button id="btnLoop" title="반복 방식 전환">왕복</button>
            </div>
          </div>
        </div>
      </div>

      <script>
        const frames = {frames_json};
        const meta = {meta_json};
        const n = frames.length;
        const edIdx = {ed_idx};
        const esIdx = {es_idx};

        let cur = 0;
        let dir = 1;
        let playing = true;
        let pingpong = true;
        let fps = 10;
        let timer = null;

        const imgEl = document.getElementById("frameImg");
        const scrubEl = document.getElementById("scrubber");
        const hudFrame = document.getElementById("hudFrame");
        const hudBadge = document.getElementById("hudBadge");
        const hudMetrics = document.getElementById("hudMetrics");
        const btnPlay = document.getElementById("btnPlay");
        const btnLoop = document.getElementById("btnLoop");

        function render(idx) {{
          cur = Math.max(0, Math.min(n - 1, idx));
          imgEl.src = frames[cur];
          scrubEl.value = cur;
          const m = meta[cur];
          hudFrame.textContent = `Frame ${{m.f}} / ${{n}}`;
          if (m.tag === "ED") {{
            hudBadge.innerHTML = '<span class="badge badge-ed">ED</span>';
          }} else if (m.tag === "ES") {{
            hudBadge.innerHTML = '<span class="badge badge-es">ES</span>';
          }} else {{
            hudBadge.innerHTML = "";
          }}
          const diceTxt = m.dice !== null ? ` · Dice ${{m.dice.toFixed(4)}}` : "";
          hudMetrics.textContent = `A ${{m.a.toFixed(2)}} cm² · L ${{m.l.toFixed(2)}} cm · V ${{m.v.toFixed(1)}} mL${{diceTxt}}`;
        }}

        function step() {{
          if (n <= 1) return;
          if (pingpong) {{
            if (cur + dir >= n || cur + dir < 0) dir = -dir;
            render(cur + dir);
          }} else {{
            render((cur + 1) % n);
          }}
        }}

        function startTimer() {{
          stopTimer();
          if (playing) timer = setInterval(step, Math.round(1000 / fps));
        }}
        function stopTimer() {{
          if (timer !== null) {{ clearInterval(timer); timer = null; }}
        }}
        function setPlaying(p) {{
          playing = p;
          btnPlay.textContent = playing ? "❚❚ 일시정지" : "▸ 재생";
          if (playing) startTimer(); else stopTimer();
        }}

        btnPlay.onclick = () => setPlaying(!playing);
        document.getElementById("stage").onclick = () => setPlaying(!playing);
        document.getElementById("btnPrev").onclick = () => {{ setPlaying(false); render((cur - 1 + n) % n); }};
        document.getElementById("btnNext").onclick = () => {{ setPlaying(false); render((cur + 1) % n); }};
        document.getElementById("btnEd").onclick = () => {{ setPlaying(false); render(edIdx); }};
        document.getElementById("btnEs").onclick = () => {{ setPlaying(false); render(esIdx); }};
        document.getElementById("tickEd").onclick = () => {{ setPlaying(false); render(edIdx); }};
        document.getElementById("tickEs").onclick = () => {{ setPlaying(false); render(esIdx); }};

        scrubEl.oninput = (e) => {{ setPlaying(false); render(parseInt(e.target.value, 10)); }};
        document.getElementById("selSpeed").onchange = (e) => {{ fps = parseFloat(e.target.value); if (playing) startTimer(); }};
        btnLoop.onclick = () => {{
          pingpong = !pingpong;
          btnLoop.textContent = pingpong ? "왕복" : "순방향";
        }};

        render(0);
        startTimer();
      </script>
    </body>
    </html>
    """
    components.html(html, height=555, scrolling=False)


def make_beating_gif(
    imgs: List[np.ndarray],
    segs: List[np.ndarray],
    metrics_list: List[LVFrameMetrics],
    ed_idx: int,
    es_idx: int,
    contour_only: bool,
    contour_width: int,
    lv_only: bool,
    alpha: float,
    show_long_axis: bool,
    fps: int = 10,
) -> Optional[bytes]:
    if Image is None or ImageDraw is None or not imgs:
        return None
    frames = []
    n_f = len(imgs)
    for idx in range(n_f):
        ov = render_overlay_rgb(imgs[idx], segs[idx], alpha=alpha, lv_only=lv_only, show_contour=True, contour_only=contour_only, contour_width=contour_width)
        h, w = ov.shape[:2]
        hud_h = 32
        canvas = np.full((h + hud_h, w, 3), fill_value=(11, 17, 32), dtype=np.uint8)
        canvas[hud_h:, :, :] = ov
        im = Image.fromarray(canvas)
        draw = ImageDraw.Draw(im)
        m = metrics_list[idx]
        if show_long_axis and m.apex_yx is not None and m.base_yx is not None:
            ay, ax_x = int(round(m.apex_yx[0])) + hud_h, int(round(m.apex_yx[1]))
            by, bx = int(round(m.base_yx[0])) + hud_h, int(round(m.base_yx[1]))
            steps = max(8, int(np.hypot(ax_x - bx, ay - by) / 10))
            for s in range(0, steps, 2):
                t0, t1 = s / steps, min(1.0, (s + 1) / steps)
                draw.line([(ax_x + (bx - ax_x) * t0, ay + (by - ay) * t0), (ax_x + (bx - ax_x) * t1, ay + (by - ay) * t1)], fill=(0, 245, 255), width=2)
            r = 5
            draw.polygon([(ax_x, ay - r - 1), (ax_x - r, ay + r), (ax_x + r, ay + r)], fill=(255, 230, 0), outline=(0, 0, 0))
            draw.ellipse([bx - r, by - r, bx + r, by + r], fill=(0, 245, 255), outline=(0, 0, 0))
        tag = " [AUTO ED]" if idx == ed_idx else (" [AUTO ES]" if idx == es_idx else "")
        hud_col = (52, 211, 153) if idx == ed_idx else ((251, 146, 60) if idx == es_idx else (241, 245, 249))
        draw.text((10, 9), f"Frame {idx + 1:02d}/{n_f:02d}{tag} | A={m.area_cm2:.1f} cm2 | L={m.length_cm:.2f} cm | V={m.volume_ml:.1f} mL", fill=hud_col)
        frames.append(im)
    loop_frames = frames + frames[-2:0:-1] if n_f > 2 else frames
    buf = io.BytesIO()
    loop_frames[0].save(buf, format="GIF", save_all=True, append_images=loop_frames[1:], duration=max(40, int(1000 / max(1, fps))), loop=0)
    return buf.getvalue()


def make_report_png(panels: List[Tuple[np.ndarray, np.ndarray, LVFrameMetrics, str]], header_text: str, contour_only: bool, contour_width: int, lv_only: bool, alpha: float) -> bytes:
    n = len(panels)
    rows = 2 if n == 4 else 1
    cols = 1 if n == 1 else 2
    fig, axes = plt.subplots(rows, cols, figsize=(6.2 * cols, 5.2 * rows), facecolor="#0b1120")
    axes_flat = np.atleast_1d(axes).ravel()
    for ax, (img, seg, m, lbl) in zip(axes_flat, panels):
        ov = render_overlay_rgb(img, seg, alpha=alpha, lv_only=lv_only, show_contour=True, contour_only=contour_only, contour_width=contour_width)
        ax.set_facecolor("#0b1120")
        ax.imshow(ov)
        if m.apex_yx is not None and m.base_yx is not None:
            ax.plot([m.apex_yx[1], m.base_yx[1]], [m.apex_yx[0], m.base_yx[0]], color="#00f5ff", lw=2.0, ls="--")
            ax.scatter([m.apex_yx[1]], [m.apex_yx[0]], color="#ffe600", edgecolors="black", s=65, marker="^", zorder=5)
            ax.scatter([m.base_yx[1]], [m.base_yx[0]], color="#00f5ff", edgecolors="black", s=60, marker="o", zorder=5)
        ax.set_title(f"{lbl}\nArea {m.area_cm2:.2f} cm²  ·  L {m.length_cm:.2f} cm", color="#f8fafc", fontsize=10.0, fontweight="bold")
        ax.axis("off")
    fig.suptitle(header_text, color="#f8fafc", fontsize=11.0, fontweight="bold", y=0.98)
    fig.tight_layout(rect=[0, 0, 1, 0.90 if rows == 1 else 0.94])
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=170, facecolor="#0b1120")
    plt.close(fig)
    return buf.getvalue()


# ---------------------------------------------------------------------------
# Main App
# ---------------------------------------------------------------------------
def main() -> None:
    st.set_page_config(page_title="CardioVision · CAMUS LV Analysis", layout="wide")
    inject_css()

    # ---------------- Sidebar ----------------
    final_ens_data = load_final_ensemble_json()
    ens_status = ensemble_checkpoints_status()
    ens_available = all(ens_status.values()) and has_final_checkpoint(DEFAULT_MODEL_DIR, fold=0)

    model_dir = DEFAULT_MODEL_DIR
    ckpts = list_available_checkpoints(model_dir, fold=0)
    ckpt_name = ckpts[0] if ckpts else "checkpoint_final.pth"
    final_ready = ens_available

    with st.sidebar:
        st.markdown("### 분석 및 표시 설정")
        if not ens_available:
            st.warning("최종 앙상블 체크포인트 일부를 찾을 수 없습니다.")

        cuda_avail = torch.cuda.is_available()
        device_str = st.radio(
            "연산 장치",
            options=(["cpu", "cuda"] if cuda_avail else ["cpu"]),
            index=(1 if cuda_avail else 0),
            format_func=lambda d: "CPU" if d == "cpu" else "GPU (CUDA)",
            horizontal=True,
        )

        st.divider()
        overlay_style = st.radio("마스크 스타일", options=["윤곽선", "채우기"], index=0, horizontal=True)
        contour_only = overlay_style == "윤곽선"
        lv_only = st.checkbox("좌심실(LV)만 표시", value=False)
        show_long_axis = st.checkbox("장축(L) 표시", value=True)

        contour_width = 2
        alpha = 0.38
        use_live_tta = True
        with st.expander("세부 옵션", expanded=False):
            use_live_tta = st.checkbox("ED·ES 정밀 다중시야(TTA) 적용", value=True)
            contour_width = st.slider("선 굵기 (px)", 1, 4, 2, 1)
            if not contour_only:
                alpha = st.slider("투명도", 0.15, 0.80, 0.38, 0.05)

        st.divider()
        st.markdown(
            """
            <div class="cv-side-legend">
                <div class="cv-side-legend-row"><span class="cv-dot" style="background:#ef4444;"></span>LV · 좌심실</div>
                <div class="cv-side-legend-row"><span class="cv-dot" style="background:#22c55e;"></span>MYO · 심근</div>
                <div class="cv-side-legend-row"><span class="cv-dot" style="background:#3b82f6;"></span>LA · 좌심방</div>
            </div>
            <div class="cv-side-note">
                최종 4모델 기하평균 앙상블 (30:15:25:30)<br/>
                nnU-Net · ConvNeXt · MaxViT · 2.5D Cine<br/>
                좌우 반전 비활성 (<code>use_mirroring=False</code>)
            </div>
            """,
            unsafe_allow_html=True,
        )

    # ---------------- Header ----------------
    model_dice = load_model_dice_summary(model_dir, fold=0)
    dev_label = "GPU" if device_str == "cuda" else "CPU"
    status_color = "#15803d" if final_ready else "#b45309"
    status_label = "최종 4모델 앙상블"
    dice_chips = ""
    if final_ens_data is not None:
        det = final_ens_data.get("detailed_results", {})
        champ = next((v for k, v in det.items() if k.startswith("Sweep #1:")), None)
        if champ is not None:
            c_ov = champ["overall"]
            dice_chips = (
                f'<span class="cv-chip">LV 평균 Dice <strong>{c_ov["lv_dice"]["mean"]:.4f}</strong></span>'
                f'<span class="cv-chip">3클래스 평균 Dice <strong>{c_ov["mean3_dice"]:.4f}</strong></span>'
            )
    if not dice_chips and model_dice is not None:
        dice_chips = (
            f'<span class="cv-chip">LV 평균 Dice <strong>{model_dice["lv"]:.4f}</strong></span>'
            f'<span class="cv-chip">3클래스 평균 Dice <strong>{model_dice["mean"]:.4f}</strong></span>'
        )
    st.markdown(
        f"""
        <div class="cv-header">
            <div class="cv-brand">
                <h1>CardioVision</h1>
                <p>심장 초음파 좌심실 분할 및 박출률(LVEF) 분석</p>
            </div>
            <div class="cv-meta">
                <span class="cv-chip"><span class="cv-dot" style="background:{status_color};"></span>{status_label}</span>
                <span class="cv-chip">{dev_label}</span>
                {dice_chips}
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    tab1, tab2, tab3 = st.tabs(["ED·ES 분석", "연속 영상", "모델 성능"])

    # =======================================================================
    # TAB 1: ED & ES Analysis
    # =======================================================================
    with tab1:
        val_pids = get_fold0_val_patients()

        if "t1_pid" not in st.session_state or (val_pids and st.session_state["t1_pid"] not in val_pids):
            st.session_state["t1_pid"] = "patient0014" if "patient0014" in val_pids else (val_pids[0] if val_pids else "patient0014")

        r1, r2, r3 = st.columns([1.8, 1.8, 0.85])
        sel_pid = r1.selectbox("환자 선택 (Fold 0 검증셋)", options=val_pids or ["patient0014"], key="t1_pid")
        plane_choice = r2.radio("단면 방식", options=["4CH + 2CH (심슨법)", "4CH", "2CH"], horizontal=True, key="t1_plane")
        with r3:
            st.markdown('<div style="height:28px;"></div>', unsafe_allow_html=True)
            run_t1 = st.button("분석 실행", type="primary", use_container_width=True, key="btn_t1")

        # Quiet optional external NIfTI upload (satisfies direct upload requirement without visual clutter)
        up_ed = up_es = None
        with st.expander("외부 영상(.nii.gz) 직접 업로드", expanded=False):
            uc1, uc2, uc3 = st.columns([1.4, 1.4, 0.85])
            up_ed = uc1.file_uploader("ED 또는 단일 영상 (.nii.gz)", type=["gz", "nii"], key="up_t1_ed")
            up_es = uc2.file_uploader("ES 영상 (선택 · 박출률 계산 시)", type=["gz", "nii"], key="up_t1_es")
            with uc3:
                st.markdown('<div style="height:28px;"></div>', unsafe_allow_html=True)
                run_t1_up = st.button("업로드 분석", use_container_width=True, key="btn_t1_up", disabled=(up_ed is None))

        if run_t1_up and up_ed is not None:
            if not ckpts:
                st.error("체크포인트 파일을 찾을 수 없습니다.")
            else:
                predictor = load_nnunet_predictor(str(model_dir), ckpt_name, device_str)
                ens_bundle = load_ensemble_bundle(device_str)
                ed_raw, ed_aff, ed_z = load_nifti_from_bytes(up_ed.getvalue(), up_ed.name)
                ed_xy = ed_raw[..., 0] if ed_raw.ndim == 3 else ed_raw
                sp_ed = spacing_xy_to_yx(ed_z[:2])
                if up_es is not None:
                    es_raw, es_aff, es_z = load_nifti_from_bytes(up_es.getvalue(), up_es.name)
                    es_xy = es_raw[..., 0] if es_raw.ndim == 3 else es_raw
                    sp_es = spacing_xy_to_yx(es_z[:2])
                    with st.spinner("최종 앙상블 모델로 업로드 영상 분석 중..."):
                        seg_ed, _, ms_ed, _ = predict_2d_frame_ensemble(predictor, ens_bundle, ed_xy, ed_aff, use_tta=use_live_tta)
                        seg_es, _, ms_es, _ = predict_2d_frame_ensemble(predictor, ens_bundle, es_xy, es_aff, use_tta=use_live_tta)
                    ef_res = compute_ef(compute_lv_frame_metrics(seg_ed, sp_ed), compute_lv_frame_metrics(seg_es, sp_es))
                    st.session_state["t1_res"] = {
                        "kind": "single",
                        "source": "upload",
                        "title": f"{up_ed.name}",
                        "img_ed": nifti_slice_to_display(ed_xy), "img_es": nifti_slice_to_display(es_xy),
                        "seg_ed": seg_ed, "seg_es": seg_es,
                        "sp_ed": sp_ed, "sp_es": sp_es,
                        "ms": ms_ed + ms_es, "ef_res": ef_res,
                        "gt_ed": None, "gt_es": None, "cfg": {},
                    }
                else:
                    with st.spinner("최종 앙상블 모델로 업로드 영상 분석 중..."):
                        seg_ed, _, ms_ed, _ = predict_2d_frame_ensemble(predictor, ens_bundle, ed_xy, ed_aff, use_tta=use_live_tta)
                    m_one = compute_lv_frame_metrics(seg_ed, sp_ed)
                    st.session_state["t1_res"] = {
                        "kind": "frame",
                        "source": "upload",
                        "title": f"{up_ed.name}",
                        "img": nifti_slice_to_display(ed_xy),
                        "seg": seg_ed,
                        "metrics": m_one,
                        "ms": ms_ed,
                        "cfg": {},
                    }

        if run_t1:
            if not ckpts:
                st.error("체크포인트 파일을 찾을 수 없습니다.")
            else:
                predictor = load_nnunet_predictor(str(model_dir), ckpt_name, device_str)
                ens_bundle = load_ensemble_bundle(device_str)

                def _load_seq_ctx_for_view(pid_s: str, view_s: str):
                    if "C25D" not in ens_bundle:
                        return None
                    sp_seq = RAW_CAMUS_DIR / pid_s / f"{pid_s}_{view_s}_half_sequence.nii.gz"
                    if not sp_seq.exists():
                        return None
                    sd_raw, _, _ = load_nifti_from_path(sp_seq)
                    return prepare_sequence_context(sd_raw)

                if plane_choice == "4CH + 2CH (심슨법)":
                    keys = ["4CH_ED", "4CH_ES", "2CH_ED", "2CH_ES"]
                    bp_out: Dict[str, Any] = {}
                    seq_ctxs = {v: _load_seq_ctx_for_view(sel_pid, v) for v in ("4CH", "2CH")}
                    prog = st.progress(0.0, text="최종 4모델 앙상블로 4CH / 2CH 분석 진행 중...")
                    for i, k in enumerate(keys):
                        v_k = k.split("_")[0]
                        p = NNUNET_RAW_DIR / "imagesTr" / f"CAMUS_{sel_pid}_{k}_0000.nii.gz"
                        raw, aff, zooms = load_nifti_from_path(p)
                        xy = raw[..., 0] if raw.ndim == 3 else raw
                        seg, _, ms, _ = predict_2d_frame_ensemble(
                            predictor, ens_bundle, xy, aff, seq_ctx=seq_ctxs.get(v_k), use_tta=use_live_tta
                        )
                        sp = spacing_xy_to_yx(zooms[:2])
                        m = compute_lv_frame_metrics(seg, sp)
                        gt_p = NNUNET_RAW_DIR / "labelsTr" / f"CAMUS_{sel_pid}_{k}.nii.gz"
                        gt_2d = None
                        if gt_p.exists():
                            gr = np.rint(load_nifti_from_path(gt_p)[0]).astype(np.uint8)
                            gt_2d = nifti_slice_to_display(gr[..., 0] if gr.ndim == 3 else gr)
                        bp_out[k] = {"img": nifti_slice_to_display(xy), "seg": seg, "gt": gt_2d, "sp": sp, "metrics": m, "ms": ms}
                        prog.progress((i + 1) / 4.0, text=f"{k} 완료 ({ms:.0f} ms)")
                    prog.empty()
                    bp_res = compute_biplane_ef(
                        bp_out["4CH_ED"]["metrics"], bp_out["4CH_ES"]["metrics"],
                        bp_out["2CH_ED"]["metrics"], bp_out["2CH_ES"]["metrics"],
                    )
                    st.session_state["t1_res"] = {
                        "kind": "biplane",
                        "source": "local",
                        "title": f"{sel_pid} (4CH + 2CH)",
                        "bp": bp_out, "bp_res": bp_res,
                        "cfg": read_camus_cfg(sel_pid, "4CH"),
                    }

                else:
                    v = plane_choice
                    ed_p = NNUNET_RAW_DIR / "imagesTr" / f"CAMUS_{sel_pid}_{v}_ED_0000.nii.gz"
                    es_p = NNUNET_RAW_DIR / "imagesTr" / f"CAMUS_{sel_pid}_{v}_ES_0000.nii.gz"
                    ed_raw, ed_aff, ed_z = load_nifti_from_path(ed_p)
                    es_raw, es_aff, es_z = load_nifti_from_path(es_p)
                    ed_xy = ed_raw[..., 0] if ed_raw.ndim == 3 else ed_raw
                    es_xy = es_raw[..., 0] if es_raw.ndim == 3 else es_raw
                    seq_ctx_v = _load_seq_ctx_for_view(sel_pid, v)
                    with st.spinner(f"최종 4모델 앙상블로 {sel_pid} ({v}) 분석 중..."):
                        seg_ed, _, ms_ed, _ = predict_2d_frame_ensemble(
                            predictor, ens_bundle, ed_xy, ed_aff, seq_ctx=seq_ctx_v, use_tta=use_live_tta
                        )
                        seg_es, _, ms_es, _ = predict_2d_frame_ensemble(
                            predictor, ens_bundle, es_xy, es_aff, seq_ctx=seq_ctx_v, use_tta=use_live_tta
                        )
                    sp_ed, sp_es = spacing_xy_to_yx(ed_z[:2]), spacing_xy_to_yx(es_z[:2])
                    ef_res = compute_ef(compute_lv_frame_metrics(seg_ed, sp_ed), compute_lv_frame_metrics(seg_es, sp_es))
                    gt_ed_p = NNUNET_RAW_DIR / "labelsTr" / f"CAMUS_{sel_pid}_{v}_ED.nii.gz"
                    gt_es_p = NNUNET_RAW_DIR / "labelsTr" / f"CAMUS_{sel_pid}_{v}_ES.nii.gz"
                    st.session_state["t1_res"] = {
                        "kind": "single",
                        "source": "local",
                        "title": f"{sel_pid} ({v})",
                        "img_ed": nifti_slice_to_display(ed_xy), "img_es": nifti_slice_to_display(es_xy),
                        "seg_ed": seg_ed, "seg_es": seg_es,
                        "sp_ed": sp_ed, "sp_es": sp_es,
                        "ms": ms_ed + ms_es, "ef_res": ef_res,
                        "gt_ed": load_nifti_from_path(gt_ed_p)[0] if gt_ed_p.exists() else None,
                        "gt_es": load_nifti_from_path(gt_es_p)[0] if gt_es_p.exists() else None,
                        "cfg": read_camus_cfg(sel_pid, v),
                    }

        # --- Render Tab 1 Results ---
        res1 = st.session_state.get("t1_res")
        if res1 is None:
            st.markdown(
                '<div class="cv-empty">환자와 단면 방식을 선택한 뒤 <strong>분석 실행</strong>을 눌러주세요.<br/>'
                '<span style="font-size:0.82rem;opacity:0.75;">4CH + 2CH 양면 수정 심슨법(20-Disk) 또는 단면 면적-길이법으로 박출률을 계산합니다.</span></div>',
                unsafe_allow_html=True,
            )
        else:
            expected_t1 = (
                f"{sel_pid} (4CH + 2CH)"
                if plane_choice == "4CH + 2CH (심슨법)"
                else f"{sel_pid} ({plane_choice})"
            )
            if res1.get("source") != "upload" and res1.get("title") != expected_t1:
                st.caption(f"현재 표시 결과: **{res1.get('title')}** · **{expected_t1}** 결과를 보려면 분석 실행을 눌러주세요.")
            cfg = res1.get("cfg", {})
            img_qual = cfg.get("ImageQuality")

            if res1["kind"] == "frame":
                m_one: LVFrameMetrics = res1["metrics"]
                c1, c2 = st.columns(2)
                card(c1, "좌심실 면적 (Area)", f"{m_one.area_cm2:.2f} cm²", res1["title"])
                card(c2, "좌심실 장축 (L)", f"{m_one.length_cm:.2f} cm", f"추론 {res1['ms']:.0f} ms")
                png_one = make_report_png(
                    [(res1["img"], res1["seg"], m_one, res1["title"])],
                    f"CardioVision — {res1['title']}",
                    contour_only, contour_width, lv_only, alpha,
                )
                st.download_button("리포트 이미지 저장 (.png)", data=png_one, file_name=f"{re.sub(r'[^A-Za-z0-9_-]+','_',res1['title'])}.png", mime="image/png")
                f_one = plot_overlay(res1["img"], res1["seg"], m_one, res1["title"], contour_only, contour_width, lv_only, show_long_axis, alpha)
                st.pyplot(f_one, use_container_width=False); plt.close(f_one)

            elif res1["kind"] == "single":
                ef_res: EFResult = res1["ef_res"]
                gt_ed_2d = gt_es_2d = gt_ef = dice_ed = dice_es = None
                if res1["gt_ed"] is not None and res1["gt_es"] is not None:
                    ge = np.rint(res1["gt_ed"]).astype(np.uint8)
                    gs = np.rint(res1["gt_es"]).astype(np.uint8)
                    gt_ed_2d = nifti_slice_to_display(ge[..., 0] if ge.ndim == 3 else ge)
                    gt_es_2d = nifti_slice_to_display(gs[..., 0] if gs.ndim == 3 else gs)
                    dice_ed = compute_dice(res1["seg_ed"] == 1, gt_ed_2d == 1)
                    dice_es = compute_dice(res1["seg_es"] == 1, gt_es_2d == 1)
                    gt_ef = compute_ef(compute_lv_frame_metrics(gt_ed_2d, res1["sp_ed"]), compute_lv_frame_metrics(gt_es_2d, res1["sp_es"]))

                render_ef_gauge(
                    ef_res.ef_percent, ef_res.report,
                    gt_ef=(gt_ef.ef_percent if gt_ef else None),
                    quality=img_qual,
                    subtitle="2021 ESC 지침 · 단면 면적-길이법",
                )

                if dice_ed is not None and dice_es is not None:
                    c1, c2 = st.columns(2)
                    gc, gb = _grade_colors(ef_res.ef_percent)
                    card(c1, "박출률 (EF)", f"{ef_res.ef_percent:.1f}%", ef_res.grade, gc, gb, gc)
                    card(c2, "LV Dice", f"{(dice_ed + dice_es)/2:.4f}", f"ED {dice_ed:.3f} · ES {dice_es:.3f}")
                else:
                    c1 = st.columns(1)[0]
                    gc, gb = _grade_colors(ef_res.ef_percent)
                    card(c1, "박출률 (EF)", f"{ef_res.ef_percent:.1f}%", ef_res.grade, gc, gb, gc)

                png_b = make_report_png(
                    [(res1["img_ed"], res1["seg_ed"], ef_res.ed, "ED"), (res1["img_es"], res1["seg_es"], ef_res.es, "ES")],
                    f"CardioVision — {res1['title']} | LVEF={ef_res.ef_percent:.1f}%",
                    contour_only, contour_width, lv_only, alpha,
                )
                act_l, act_r = st.columns([2.6, 0.9])
                view_opts = ["예측 결과", "정답 경계 비교", "3단 비교"] if gt_ed_2d is not None else ["예측 결과"]
                view_mode = act_l.radio("보기 모드", options=view_opts, horizontal=True, label_visibility="collapsed", key="t1_vmode")
                act_r.download_button("리포트 저장 (.png)", data=png_b, file_name=f"{re.sub(r'[^A-Za-z0-9_-]+','_',res1['title'])}_report.png", mime="image/png", use_container_width=True)

                if view_mode == "3단 비교" and gt_ed_2d is not None:
                    ft1 = plot_triptych(res1["img_ed"], res1["seg_ed"], gt_ed_2d, "ED", dice_ed, contour_only, contour_width, lv_only, alpha)
                    st.pyplot(ft1, use_container_width=True); plt.close(ft1)
                    ft2 = plot_triptych(res1["img_es"], res1["seg_es"], gt_es_2d, "ES", dice_es, contour_only, contour_width, lv_only, alpha)
                    st.pyplot(ft2, use_container_width=True); plt.close(ft2)
                else:
                    vc1, vc2 = st.columns(2)
                    if view_mode == "정답 경계 비교" and gt_ed_2d is not None:
                        with vc1:
                            f1 = plot_overlap(res1["img_ed"], res1["seg_ed"], gt_ed_2d, f"ED · Dice {dice_ed:.4f}", contour_width)
                            st.pyplot(f1, use_container_width=True); plt.close(f1)
                        with vc2:
                            f2 = plot_overlap(res1["img_es"], res1["seg_es"], gt_es_2d, f"ES · Dice {dice_es:.4f}", contour_width)
                            st.pyplot(f2, use_container_width=True); plt.close(f2)
                    else:
                        with vc1:
                            f1 = plot_overlay(res1["img_ed"], res1["seg_ed"], ef_res.ed, "End-Diastole (ED)", contour_only, contour_width, lv_only, show_long_axis, alpha)
                            st.pyplot(f1, use_container_width=True); plt.close(f1)
                        with vc2:
                            f2 = plot_overlay(res1["img_es"], res1["seg_es"], ef_res.es, "End-Systole (ES)", contour_only, contour_width, lv_only, show_long_axis, alpha)
                            st.pyplot(f2, use_container_width=True); plt.close(f2)

            else:  # Biplane 4CH + 2CH
                bp = res1["bp"]
                bp_res: BiplaneEFResult = res1["bp_res"]
                has_gt_bp = all(bp[k]["gt"] is not None for k in ("4CH_ED", "4CH_ES", "2CH_ED", "2CH_ES"))
                gt_bp = None
                dices_bp = {}
                if has_gt_bp:
                    gm = {}
                    for k in ("4CH_ED", "4CH_ES", "2CH_ED", "2CH_ES"):
                        dices_bp[k] = compute_dice(bp[k]["seg"] == 1, bp[k]["gt"] == 1)
                        gm[k] = compute_lv_frame_metrics(bp[k]["gt"], bp[k]["sp"])
                    gt_bp = compute_biplane_ef(gm["4CH_ED"], gm["4CH_ES"], gm["2CH_ED"], gm["2CH_ES"])

                render_ef_gauge(
                    bp_res.ef_percent, bp_res.report,
                    gt_ef=(gt_bp.ef_percent if gt_bp else None),
                    quality=img_qual,
                    subtitle="2021 ESC 지침 · 4CH + 2CH 양면 수정 심슨법 (20-Disk)",
                )

                c1, c2, c3 = st.columns(3)
                gc, gb = _grade_colors(bp_res.ef_percent)
                card(c1, "박출률 (Biplane EF)", f"{bp_res.ef_percent:.1f}%", f"{bp_res.grade} · 20-Disk", gc, gb, gc)
                card(c2, "참고 EF (4CH / 2CH)", f"{bp_res.ef_4ch.ef_percent:.1f}% / {bp_res.ef_2ch.ef_percent:.1f}%", f"양면 면적-길이법 {bp_res.al_ef_percent:.1f}%")
                if dices_bp:
                    mean_d = float(np.mean(list(dices_bp.values())))
                    card(c3, "4면 평균 LV Dice", f"{mean_d:.4f}", f"4CH {(dices_bp['4CH_ED']+dices_bp['4CH_ES'])/2:.3f} · 2CH {(dices_bp['2CH_ED']+dices_bp['2CH_ES'])/2:.3f}")

                png_bp = make_report_png(
                    [
                        (bp["4CH_ED"]["img"], bp["4CH_ED"]["seg"], bp_res.ef_4ch.ed, "4CH ED"),
                        (bp["4CH_ES"]["img"], bp["4CH_ES"]["seg"], bp_res.ef_4ch.es, "4CH ES"),
                        (bp["2CH_ED"]["img"], bp["2CH_ED"]["seg"], bp_res.ef_2ch.ed, "2CH ED"),
                        (bp["2CH_ES"]["img"], bp["2CH_ES"]["seg"], bp_res.ef_2ch.es, "2CH ES"),
                    ],
                    f"CardioVision Biplane — {res1['title']} | EF={bp_res.ef_percent:.1f}%",
                    contour_only, contour_width, lv_only, alpha,
                )
                act_l, act_r = st.columns([2.6, 0.9])
                bp_opts = ["예측 결과", "정답 경계 비교"] if has_gt_bp else ["예측 결과"]
                bp_mode = act_l.radio("보기 모드", options=bp_opts, horizontal=True, label_visibility="collapsed", key="t1_bp_vmode")
                act_r.download_button("리포트 저장 (.png)", data=png_bp, file_name=f"{re.sub(r'[^A-Za-z0-9_-]+','_',res1['title'])}.png", mime="image/png", use_container_width=True)

                for rv in ("4CH", "2CH"):
                    cl, cr = st.columns(2)
                    for col_w, ph in ((cl, "ED"), (cr, "ES")):
                        k = f"{rv}_{ph}"
                        pk = bp[k]
                        with col_w:
                            if bp_mode == "정답 경계 비교" and has_gt_bp:
                                fk = plot_overlap(pk["img"], pk["seg"], pk["gt"], f"{rv} · {ph}  (Dice {dices_bp[k]:.4f})", contour_width)
                            else:
                                fk = plot_overlay(pk["img"], pk["seg"], pk["metrics"], f"{rv} · {ph}", contour_only, contour_width, lv_only, show_long_axis, alpha, show_simpson_disks=True)
                            st.pyplot(fk, use_container_width=True); plt.close(fk)

    # =======================================================================
    # TAB 2: Continuous Video (half_sequence)
    # =======================================================================
    with tab2:
        val_pids = get_fold0_val_patients()

        if "t2_pid" not in st.session_state or (val_pids and st.session_state["t2_pid"] not in val_pids):
            st.session_state["t2_pid"] = "patient0009" if "patient0009" in val_pids else (val_pids[0] if val_pids else "patient0009")

        b1, b2, b3 = st.columns([1.8, 1.2, 0.85])
        sel_pid2 = b1.selectbox("환자 선택 (Fold 0 검증셋)", options=val_pids or ["patient0009"], key="t2_pid")
        sel_view2 = b2.radio("단면", options=["4CH", "2CH"], horizontal=True, key="t2_view")
        with b3:
            st.markdown('<div style="height:28px;"></div>', unsafe_allow_html=True)
            run_t2 = st.button("영상 분석", type="primary", use_container_width=True, key="btn_t2")

        if run_t2:
            if not ckpts:
                st.error("체크포인트 파일을 찾을 수 없습니다.")
            else:
                seq_pack = seq_gt_pack = None
                cfg2: Dict[str, Any] = {}
                seq_p = RAW_CAMUS_DIR / sel_pid2 / f"{sel_pid2}_{sel_view2}_half_sequence.nii.gz"
                seq_gt_p = RAW_CAMUS_DIR / sel_pid2 / f"{sel_pid2}_{sel_view2}_half_sequence_gt.nii.gz"
                if seq_p.exists():
                    seq_pack = (seq_p.name, *load_nifti_from_path(seq_p))
                    if seq_gt_p.exists():
                        seq_gt_pack = load_nifti_from_path(seq_gt_p)
                    cfg2 = read_camus_cfg(sel_pid2, sel_view2)
                else:
                    st.error(f"파일을 찾을 수 없습니다: {seq_p}")

                if seq_pack is not None:
                    predictor = load_nnunet_predictor(str(model_dir), ckpt_name, device_str)
                    ens_bundle = load_ensemble_bundle(device_str)
                    sname, sdata, saff, szooms = seq_pack
                    n_f = 1 if sdata.ndim == 2 else int(sdata.shape[2])
                    sp_yx = spacing_xy_to_yx(szooms[:2])
                    imgs, segs, probs_list, tms = [], [], [], []
                    prog = st.progress(0.0, text="최종 4모델 앙상블로 프레임별 분석 진행 중...")
                    if n_f > 1:
                        seq_ctx_2 = prepare_sequence_context(sdata)
                        seq_thw_2, stats_2, summary_2 = seq_ctx_2
                        # Pass 1: Stage-1 (M1 + TM) across all frames -> steady full-cycle union ROI
                        m1_probs_all, tm_probs_all = [], []
                        union_fg_clip = np.zeros(seq_thw_2.shape[1:], dtype=bool)
                        for t in range(n_f):
                            t0_f = time.perf_counter()
                            fxy = sdata[:, :, t]
                            img_d = nifti_slice_to_display(fxy)
                            imgs.append(img_d)
                            seg_m1, p_m1, _ = predict_single_2d_frame(predictor, fxy, saff, return_probs=True)
                            p_m1_f = p_m1.astype(np.float32)
                            m1_probs_all.append(p_m1_f)
                            if "TM" in ens_bundle:
                                tm_m, tm_d = ens_bundle["TM"]
                                p_tm_f = predict_tm_probs(tm_m, tm_d, img_d, use_tta=False)
                                tm_probs_all.append(p_tm_f)
                                s1_seg = postprocess_lv_segmentation(np.argmax(0.5 * p_m1_f + 0.5 * p_tm_f, axis=0).astype(np.uint8))
                                union_fg_clip |= (s1_seg > 0)
                            else:
                                tm_probs_all.append(None)
                                union_fg_clip |= (seg_m1 > 0)
                            tms.append((time.perf_counter() - t0_f) * 1000.0)
                            prog.progress(0.5 * (t + 1) / n_f, text=f"1단계 전체 프레임 분석 {t + 1} / {n_f}")
                        # Pass 2: Stage-2 (MaxViT ROI + 7-ch 2.5D Cine ROI) -> 4-Model GeoMean
                        for t in range(n_f):
                            t0_f = time.perf_counter()
                            p_dict: Dict[str, np.ndarray] = {"M1": m1_probs_all[t]}
                            if tm_probs_all[t] is not None:
                                p_dict["TM"] = tm_probs_all[t]
                            vmask_t = None
                            if "S2" in ens_bundle:
                                s2_m, s2_d, s2_sz = ens_bundle["S2"]
                                p_s2, v_s2 = predict_s2_probs(s2_m, s2_d, imgs[t], union_fg_clip, img_size=s2_sz, use_tta=False)
                                p_dict["S2"] = p_s2
                                vmask_t = v_s2
                            if "C25D" in ens_bundle:
                                c_m, c_d, c_sz = ens_bundle["C25D"]
                                p_c, v_c = predict_c25d_probs(
                                    c_m, c_d, seq_thw_2, t, union_fg_clip, stats_2, summary_2, img_size=c_sz, use_tta=False
                                )
                                p_dict["C25D"] = p_c
                                vmask_t = v_c if vmask_t is None else (vmask_t | v_c)
                            seg_t, p_fused = fuse_ensemble_probs(
                                p_dict,
                                CHAMPION_4M_WEIGHTS if "C25D" in p_dict else TRIO_2D_WEIGHTS,
                                fusion_mode="geomean" if "C25D" in p_dict else "arithmetic",
                                roi_valid_mask=vmask_t,
                            )
                            segs.append(seg_t)
                            probs_list.append(p_fused)
                            tms[t] += (time.perf_counter() - t0_f) * 1000.0
                            prog.progress(0.5 + 0.5 * (t + 1) / n_f, text=f"2단계 2.5D 앙상블 분석 {t + 1} / {n_f}")
                    else:
                        fxy = sdata if sdata.ndim == 2 else sdata[:, :, 0]
                        seg, prob, ms, _ = predict_2d_frame_ensemble(predictor, ens_bundle, fxy, saff, use_tta=use_live_tta)
                        imgs.append(nifti_slice_to_display(fxy))
                        segs.append(seg)
                        probs_list.append(prob)
                        tms.append(ms)
                        prog.progress(1.0, text=f"프레임 1 / 1 ({ms:.0f} ms)")
                    prog.empty()

                    if n_f > 1 and len(probs_list) == n_f:
                        segs = apply_temporal_probability_smoothing(probs_list, neighbor_weight=0.18)
                    mlist = [compute_lv_frame_metrics(s, sp_yx) for s in segs]

                    gt_segs = gt_mlist = None
                    if seq_gt_pack is not None:
                        gr = np.rint(seq_gt_pack[0]).astype(np.uint8)
                        if (1 if gr.ndim == 2 else int(gr.shape[2])) == n_f:
                            gt_segs, gt_mlist = [], []
                            for t in range(n_f):
                                g2d = nifti_slice_to_display(gr if gr.ndim == 2 else gr[:, :, t])
                                gt_segs.append(g2d)
                                gt_mlist.append(compute_lv_frame_metrics(g2d, sp_yx))

                    st.session_state["t2_res"] = {
                        "name": sname, "imgs": imgs, "segs": segs,
                        "metrics": mlist,
                        "tms": tms, "gt_segs": gt_segs, "gt_metrics": gt_mlist, "cfg": cfg2,
                    }

        res2 = st.session_state.get("t2_res")
        if res2 is None:
            st.markdown(
                '<div class="cv-empty">환자와 단면을 선택한 뒤 <strong>영상 분석</strong>을 눌러주세요.<br/>'
                '<span style="font-size:0.82rem;opacity:0.75;">전 프레임 자동 분할과 시간축 보정으로 ED·ES 프레임과 박출률을 자동 탐지합니다.</span></div>',
                unsafe_allow_html=True,
            )
        else:
            expected_t2 = f"{sel_pid2}_{sel_view2}_half_sequence.nii.gz"
            if res2.get("name") != expected_t2:
                st.caption(f"현재 표시 결과: **{res2.get('name')}** · **{sel_pid2} ({sel_view2})** 영상을 보려면 영상 분석을 눌러주세요.")
            imgs2, segs2, m2 = res2["imgs"], res2["segs"], res2["metrics"]
            gt_s2, gt_m2, cfg2 = res2.get("gt_segs"), res2.get("gt_metrics"), res2.get("cfg", {})
            n_f = len(imgs2)

            if n_f == 1:
                c1, c2 = st.columns(2)
                card(c1, "좌심실 면적 (Area)", f"{m2[0].area_cm2:.2f} cm²")
                card(c2, "좌심실 장축 (L)", f"{m2[0].length_cm:.2f} cm")
                fs = plot_overlay(imgs2[0], segs2[0], m2[0], res2["name"], contour_only, contour_width, lv_only, show_long_axis, alpha)
                st.pyplot(fs, use_container_width=False); plt.close(fs)
            else:
                valid = [i for i, m in enumerate(m2) if m.lv_pixels > 0 and m.volume_ml > 0] or list(range(n_f))
                ed_i = max(valid, key=lambda i: m2[i].volume_ml)
                es_i = min(valid, key=lambda i: m2[i].volume_ml)
                auto_ef = compute_ef(m2[ed_i], m2[es_i])

                gt_ef2 = None
                if gt_m2 is not None:
                    gv = [i for i, m in enumerate(gt_m2) if m.lv_pixels > 0 and m.volume_ml > 0] or list(range(n_f))
                    gt_ef2 = compute_ef(gt_m2[max(gv, key=lambda i: gt_m2[i].volume_ml)], gt_m2[min(gv, key=lambda i: gt_m2[i].volume_ml)])

                render_ef_gauge(
                    auto_ef.ef_percent, auto_ef.report,
                    gt_ef=(gt_ef2.ef_percent if gt_ef2 else None),
                    quality=cfg2.get("ImageQuality"),
                    subtitle=f"{res2['name']} · 자동 탐지 ED(F{ed_i+1}) / ES(F{es_i+1})",
                )

                c1, c2, c3, c4 = st.columns(4)
                gc, gb = _grade_colors(auto_ef.ef_percent)
                card(c1, "자동 탐지 EF", f"{auto_ef.ef_percent:.1f}%", auto_ef.grade, gc, gb, gc)
                card(c2, f"ED 프레임 (F{ed_i+1})", f"{m2[ed_i].area_cm2:.1f} cm²", f"L {m2[ed_i].length_cm:.2f} cm")
                card(c3, f"ES 프레임 (F{es_i+1})", f"{m2[es_i].area_cm2:.1f} cm²", f"L {m2[es_i].length_cm:.2f} cm")
                if gt_s2 is not None:
                    avg_d = float(np.mean([compute_dice(s == 1, g == 1) for s, g in zip(segs2, gt_s2)]))
                    card(c4, "평균 LV Dice", f"{avg_d:.4f}", f"총 {n_f}프레임")
                else:
                    card(c4, "프레임당 추론 시간", f"{np.mean(res2['tms']):.0f} ms", f"총 {n_f}프레임")

                gif_b = make_beating_gif(imgs2, segs2, m2, ed_i, es_i, contour_only, contour_width, lv_only, alpha, show_long_axis, fps=10)
                t2_act_l, t2_act_r = st.columns([2.6, 0.9])
                t2_opts = ["예측 결과", "정답 경계 비교"] if gt_s2 is not None else ["예측 결과"]
                t2_mode = t2_act_l.radio("보기 모드", options=t2_opts, horizontal=True, label_visibility="collapsed", key="t2_vmode")
                show_ov_t2 = (t2_mode == "정답 경계 비교") and (gt_s2 is not None)
                if gif_b:
                    t2_act_r.download_button("애니메이션 저장 (.gif)", data=gif_b, file_name=f"{Path(res2['name']).stem}_beating.gif", mime="image/gif", use_container_width=True)

                col_l, col_r = st.columns([1.12, 1.0])

                with col_l:
                    render_interactive_echo_player(
                        imgs2, segs2, m2, ed_i, es_i,
                        contour_only=contour_only, contour_width=contour_width,
                        lv_only=lv_only, alpha=alpha, show_long_axis=show_long_axis,
                        gt_segs=gt_s2,
                        show_gt_overlap=show_ov_t2,
                    )

                with col_r:
                    fx = np.arange(1, n_f + 1)
                    vols = [m.volume_ml for m in m2]
                    fig_c, ax = plt.subplots(figsize=(5.8, 5.25), dpi=160, facecolor="#ffffff")
                    ax.set_facecolor("#ffffff")
                    ax.plot(fx, vols, color="#2563eb", marker="o", lw=2.2, ms=4.5, label="Prediction (mL)")
                    ax.fill_between(fx, min(vols), vols, color="#2563eb", alpha=0.06)
                    if gt_m2 is not None:
                        ax.plot(fx, [m.volume_ml for m in gt_m2], color="#059669", ls="--", lw=1.8, label="GT (mL)")
                    ax.axvline(ed_i + 1, color="#16a34a", ls=":", lw=1.4, label=f"ED (F{ed_i+1})")
                    ax.axvline(es_i + 1, color="#ea580c", ls=":", lw=1.4, label=f"ES (F{es_i+1})")
                    for sp in ("top", "right"):
                        ax.spines[sp].set_visible(False)
                    for sp in ("bottom", "left"):
                        ax.spines[sp].set_color("#cbd5e1")
                    ax.set_xlabel("Frame", color="#475569", fontsize=9.2, labelpad=6)
                    ax.set_ylabel("Volume (mL)", color="#475569", fontsize=9.2, labelpad=6)
                    ax.tick_params(colors="#475569", labelsize=8.6)
                    ax.set_title("LV Volume Curve", loc="left", color="#0f172a", fontsize=10.5, fontweight="bold", pad=10)
                    ax.grid(True, axis="y", color="#e2e8f0", lw=0.8)
                    ax.grid(False, axis="x")
                    ax.legend(frameon=True, facecolor="#ffffff", edgecolor="#e2e8f0", fontsize=8.3)
                    fig_c.tight_layout()
                    st.pyplot(fig_c, use_container_width=True); plt.close(fig_c)

    # =======================================================================
    # TAB 3: Model Performance & Training Status
    # =======================================================================
    with tab3:
        nn_json = EVAL_OUTPUT_DIR / "eval_nnunet_fold0.json"
        nn_d = json.loads(nn_json.read_text(encoding="utf-8")) if nn_json.exists() else None
        is_default_model = model_dir.resolve() == DEFAULT_MODEL_DIR.resolve()

        if final_ens_data is not None:
            det = final_ens_data.get("detailed_results", {})
            champ_key = next((k for k in det if k.startswith("Sweep #1:")), None)
            oof_key = "Nested OOF View-Adaptive"
            champ_r = det.get(champ_key) if champ_key else None
            oof_r = det.get(oof_key)
            ref_r = champ_r or oof_r

            if ref_r is not None:
                ov = ref_r["overall"]
                ef = ref_r["biplane_ef"]
                bq = ref_r.get("by_quality", {})
                bv = ref_r["by_view"]
                bp = ref_r["by_phase"]
                st.markdown("#### 최종 챔피언 성능 요약 · Fold 0 (400장 · 누수 0%)")
                cc1, cc2, cc3, cc4 = st.columns(4)
                card(
                    cc1,
                    "최종 LV 평균 Dice",
                    f"{ov['lv_dice']['mean']:.4f}",
                    f"중앙값 {ov['lv_dice']['median']:.4f} · 하위10% {ov['worst10_lv_dice']:.4f}",
                    accent="#15803d",
                )
                card(
                    cc2,
                    "3클래스 평균 Dice",
                    f"{ov['mean3_dice']:.4f}",
                    f"MYO {ov['myo_dice']['mean']:.4f} · LA {ov['la_dice']['mean']:.4f}",
                    accent="#0369a1",
                )
                card(
                    cc3,
                    "Biplane EF 평균 오차",
                    f"{ef['mae']:.2f}%p",
                    f"상관계수 r = {ef['r']:.3f} · 2021 ESC {ef['esc_acc']*100:.0f}%",
                    accent="#b45309",
                )
                good_d = bq.get("Good", {}).get("mean", 0.0)
                card(
                    cc4,
                    "단면 · 화질별 LV Dice",
                    f"4CH {bv['4CH']['mean']:.4f} / 2CH {bv['2CH']['mean']:.4f}",
                    f"Good 화질 {good_d:.4f} · ED {bp['ED']['mean']:.4f} / ES {bp['ES']['mean']:.4f}",
                )

            st.markdown("#### 전체 모델 · 앙상블 성능 비교 (Fold 0, n=400, 누수 0%)")
            display_order = [
                ("Solo M1 (nnU-Net Std 2D)", "Model 1 · nnU-Net v2 표준 (2D)"),
                ("Solo M3 (nnU-Net CardiacOpt)", "Model 3 · nnU-Net 심장증강 (2D)"),
                ("Solo TM_TTA (ConvNeXt-S 2D)", "팀원 1 · ConvNeXt-S Full-FOV (5-TTA)"),
                ("Solo S2_TTA (MaxViT-ROI 2D)", "Model 4 · MaxViT-Tiny 심장확대 (5-TTA)"),
                ("Solo C25D_TTA (7ch 2.5D Cine)", "Model 5 · 7채널 2.5D 시계열 (7-TTA)"),
                ("2D Trio (M1+TM+S2 Eq)", "2D 이종 트리오 (M1+TM+S2)"),
                ("2M Fast (M1+C25D 50:50)", "2모델 빠른 결합 (M1+2.5D)"),
                ("3M Our Trio (M1+S2+C25D Eq)", "3모델 균등 (M1+MaxViT+2.5D)"),
                (champ_key, "최종 챔피언 · 4모델 기하평균 (30:15:25:30)"),
                (oof_key, "중첩 CV 단면맞춤 검증 (과적합 0% OOF)"),
            ]
            tbl_all = []
            for raw_k, nice_lbl in display_order:
                if not raw_k or raw_k not in det:
                    continue
                r = det[raw_k]
                ov_r = r["overall"]
                ef_r = r["biplane_ef"]
                tbl_all.append({
                    "모델 / 조합": nice_lbl,
                    "LV Dice": f"{ov_r['lv_dice']['mean']:.4f}",
                    "중앙값": f"{ov_r['lv_dice']['median']:.4f}",
                    "하위10%": f"{ov_r['worst10_lv_dice']:.4f}",
                    "3클래스": f"{ov_r['mean3_dice']:.4f}",
                    "4CH": f"{r['by_view']['4CH']['mean']:.4f}",
                    "2CH": f"{r['by_view']['2CH']['mean']:.4f}",
                    "ED / ES": f"{r['by_phase']['ED']['mean']:.4f} / {r['by_phase']['ES']['mean']:.4f}",
                    "EF MAE": f"{ef_r['mae']:.2f}%p",
                    "r": f"{ef_r['r']:.3f}",
                    "ESC": f"{ef_r['esc_acc']*100:.0f}%",
                })
            if tbl_all:
                st.table(tbl_all)

            st.markdown("#### 초음파 화질별 LV Dice 비교 (`Good` 216장 · `Medium` 134장 · `Poor` 50장)")
            q_tbl = []
            for raw_k, nice_lbl in [
                ("Solo M1 (nnU-Net Std 2D)", "Model 1 · nnU-Net 단독"),
                ("Solo S2_TTA (MaxViT-ROI 2D)", "Model 4 · MaxViT 심장확대"),
                ("Solo C25D_TTA (7ch 2.5D Cine)", "Model 5 · 7채널 2.5D 시계열"),
                ("2D Trio (M1+TM+S2 Eq)", "2D 이종 트리오 (M1+TM+S2)"),
                (champ_key, "최종 챔피언 · 4모델 기하평균"),
                (oof_key, "중첩 CV 단면맞춤 (OOF)"),
            ]:
                if not raw_k or raw_k not in det:
                    continue
                r = det[raw_k]
                bq_r = r.get("by_quality", {})
                q_tbl.append({
                    "모델 / 조합": nice_lbl,
                    "전체 (400장)": f"{r['overall']['lv_dice']['mean']:.4f}",
                    "Good (216장)": f"{bq_r.get('Good', {}).get('mean', 0.0):.4f}",
                    "Medium (134장)": f"{bq_r.get('Medium', {}).get('mean', 0.0):.4f}",
                    "Poor (50장)": f"{bq_r.get('Poor', {}).get('mean', 0.0):.4f}",
                })
            if q_tbl:
                st.table(q_tbl)

            orc = final_ens_data.get("oracle_5model_upper_bound")
            if orc:
                st.caption(
                    f"참고: 5개 개별 모델 이론적 오라클 상한선 LV {orc['lv_mean']:.4f} "
                    f"(4CH {orc['lv_4ch']:.4f} · 2CH {orc['lv_2ch']:.4f}) · 팀원 2 모델은 분할 불일치(76% 환자 겹침)로 공식 400장 비교에서 제외"
                )
        elif model_dice is not None:
            st.markdown(f"#### 분할 정확도 요약 · Fold 0 ({model_dice['source_label']})")
            dc1, dc2, dc3, dc4 = st.columns(4)
            card(dc1, "LV 평균 Dice", f"{model_dice['lv']:.4f}", f"MYO {model_dice['myo']:.3f} / LA {model_dice['la']:.3f}", accent="#15803d")
            card(dc2, "MYO Dice", f"{model_dice['myo']:.4f}", "심근")
            card(dc3, "3클래스 평균 Dice", f"{model_dice['mean']:.4f}", "LV · MYO · LA 평균", accent="#0369a1")
            card(dc4, "LA Dice", f"{model_dice['la']:.4f}", "좌심방")

        worst_dir = EVAL_OUTPUT_DIR / "worst_cases_nnunet"
        if worst_dir.exists() and any(worst_dir.glob("*.png")):
            with st.expander("하위 성능 케이스 보기"):
                for p in sorted(worst_dir.glob("*.png")):
                    st.image(str(p), caption=p.name, use_container_width=True)

        live = parse_live_training_log(model_dir, fold=0)
        if live is not None:
            st.divider()
            st.markdown("#### 주축 모델(nnU-Net v2) 학습 곡선")
            if live.get("is_done"):
                best_txt = f" · Best 체크포인트 Epoch {live['best_epoch']}" if live.get("best_epoch") else ""
                hr_txt = f" · 총 약 {live['total_hr']:.1f}시간" if live.get("total_hr", 0.0) > 0 else ""
                st.caption(f"{live['total_epochs']} Epoch 학습 완료{hr_txt}{best_txt}")
            else:
                pct = min(1.0, live["current_epoch"] / live["total_epochs"])
                st.progress(
                    pct,
                    text=f"Epoch {live['current_epoch']} / {live['total_epochs']} ({pct*100:.1f}%) · 예상 잔여 {live['eta_hr']:.1f}시간",
                )
                c1, c2, c3, c4 = st.columns(4)
                card(c1, "현재 Epoch", f"{live['current_epoch']} / {live['total_epochs']}", f"에폭당 약 {live['avg_sec']:.0f}초")
                card(c2, "최고 EMA Dice", f"{live['best_ema']:.4f}", "LV·MYO·LA 평균")
                card(c3, "최근 LV Dice", f"{live['latest_lv']:.4f}", "Pseudo Dice")
                card(c4, "MYO / LA Dice", f"{live['latest_myo']:.3f} / {live['latest_la']:.3f}", "Pseudo Dice")
            hist_eps = (live.get("history") or {}).get("epochs", [])
            if len(hist_eps) >= 2:
                fig_tr = plot_training_curve(live)
                st.pyplot(fig_tr, use_container_width=True)
                plt.close(fig_tr)
            elif live["progress_png"].exists():
                st.image(str(live["progress_png"]), caption="Fold 0 학습 곡선 (progress.png)", use_container_width=True)


if __name__ == "__main__":
    main()
