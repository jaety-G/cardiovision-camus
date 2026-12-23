"""Final 5-Model Fine-Grained Ensemble Optimization, Nested OOF CV & Quality Breakdown.

Evaluates all 5 leak-free official Fold-0 models (N=400, 0% leakage):
    1. M1        : nnU-Net v2 ResEnc-M 2D Standard (250ep)
    2. M3        : nnU-Net v2 ResEnc-M 2D CardiacOpt (250ep, temp-calibrated T=1.8)
    3. TM_TTA    : Teammate 1 Full-FOV ConvNeXt-Small U-Net + MTL (5-View Safe TTA)
    4. S2_TTA    : 2D Heart-ROI MaxViT-Tiny UNet++ + scSE + MTL (5-View Safe ROI TTA)
    5. C25D_TTA  : 7-Ch 2.5D Cine-ROI ConvNeXt-Small UNet++ + scSE + MTL (7-View Safe ROI TTA)

Outputs:
    - Fine-grained 5-model Arithmetic & Geometric Mean weight sweep (strictly validated
      with Patient-Level 5-Subfold Nested Out-of-Fold CV -> 0% val-tuning overfitting!)
    - View-Adaptive (4CH vs 2CH) & Phase-Adaptive (ED vs ES) Nested OOF CV test
    - 5-Model Per-Image Theoretical Oracle Upper Bound
    - Full Image-Quality Stratified Breakdown (Good / Medium / Poor) + 4CH/2CH + ED/ES
      + Biplane Simpson EF MAE / r / 2021 ESC Accuracy
    - Saves JSON report -> /home/ayu/bootcamp/eval_outputs/eval_final_5model_analysis.json

Run inside WSL (CPU only, ~2 min):
    source ~/venv_camus/bin/activate && python /home/ayu/bootcamp/training/eval_final_5model_analysis.py
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

_TRAIN_DIR = Path(__file__).resolve().parent
_ROOT = _TRAIN_DIR.parent
_WEB_DIR = _ROOT / "web"
for _p in (str(_TRAIN_DIR), str(_WEB_DIR), str(_ROOT / "teammate_handoff")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import numpy as np
import scipy.ndimage as ndi

from eval_team_ensemble import (
    DEFAULT_M1_VAL,
    DEFAULT_M3_VAL,
    OUTPUT_DIR,
    RAW_DIR,
    SPLITS_PATH,
    detect_orientation_mode,
    parse_case_id,
    summarize_values,
)
from eval_step1_tta_calib import (
    DEFAULT_TM_TTA_PROBS,
    _temp_scale_probs,
    preload_dataset,
)
from lv_metrics import (
    classify_ef_esc2021,
    compute_biplane_ef,
    compute_dice,
    compute_lv_frame_metrics,
    postprocess_lv_segmentation,
)
from train_stage2_roi import (
    DEFAULT_OUT_DIR as STAGE2_OUT_DIR,
    DEFAULT_S2_TTA_DIR,
    compute_square_roi_box,
)
from train_cine25d_roi import (
    CAMUS_NIFTI_DIR,
    DEFAULT_C25D_TTA_DIR,
    ROI_TTA_VIEWS_7,
    read_camus_cfg,
)

MODEL_KEYS = ["M1", "M3", "TM_TTA", "S2_TTA", "C25D_TTA"]
ROI_MODELS = {"S2_TTA", "C25D_TTA"}


def build_roi_valid_masks(val_cases: List[str], stage1_val_fg: Dict[str, np.ndarray]) -> Dict[str, np.ndarray]:
    """Reconstruct exact leak-free Stage-1 ED|ES union ROI valid masks across 7 TTA views."""
    by_pv: Dict[Tuple[str, str], List[str]] = {}
    for cid in val_cases:
        _, pid, view, _ = parse_case_id(cid)
        by_pv.setdefault((pid, view), []).append(cid)

    roi_masks: Dict[str, np.ndarray] = {}
    for (_, _), cids in by_pv.items():
        H, W = stage1_val_fg[cids[0]].shape
        union_fg = np.zeros((H, W), dtype=bool)
        for cid in cids:
            union_fg |= stage1_val_fg[cid].astype(bool)
        vmask = np.zeros((H, W), dtype=bool)
        for margin, _ in ROI_TTA_VIEWS_7:
            sy1, sy2, sx1, sx2 = compute_square_roi_box(union_fg, margin, margin, margin, margin)
            ny1, ny2 = max(0, sy1), min(H, sy2)
            nx1, nx2 = max(0, sx1), min(W, sx2)
            if ny2 > ny1 and nx2 > nx1:
                vmask[ny1:ny2, nx1:nx2] = True
        for cid in cids:
            roi_masks[cid] = vmask
    return roi_masks


def load_quality_map(val_cases: List[str], camus_dir: Path = CAMUS_NIFTI_DIR) -> Dict[str, str]:
    qmap: Dict[str, str] = {}
    cache_cfg: Dict[Tuple[str, str], Dict[str, str]] = {}
    for cid in val_cases:
        _, pid, view, _ = parse_case_id(cid)
        if (pid, view) not in cache_cfg:
            cache_cfg[(pid, view)] = read_camus_cfg(pid, view, camus_dir)
        q = cache_cfg[(pid, view)].get("ImageQuality", "Unknown")
        qmap[cid] = q
    return qmap


def fuse_case_seg(
    cid: str,
    prob_cache: Dict[str, Dict[str, np.ndarray]],
    roi_valid_masks: Dict[str, np.ndarray],
    weights: Dict[str, float],
    fusion_mode: str = "arithmetic",
    postprocess: bool = False,
) -> np.ndarray:
    active = [(k, float(w)) for k, w in weights.items() if float(w) > 0.0]
    w_sum = sum(w for _, w in active)
    active = [(k, w / w_sum) for k, w in active]

    fullfov_active = [(k, w) for k, w in active if k not in ROI_MODELS]
    has_mixed_roi = bool(fullfov_active) and any(k in ROI_MODELS for k, _ in active)
    ff_sum = sum(w for _, w in fullfov_active) if fullfov_active else 1.0

    acc = None
    for mname, w in active:
        arr = prob_cache[mname][cid].astype(np.float32)
        if fusion_mode == "geomean":
            arr = np.log(np.clip(arr, 1e-6, 1.0))
        acc = (w * arr) if acc is None else (acc + w * arr)

    if has_mixed_roi:
        outside = ~roi_valid_masks[cid]
        if np.any(outside):
            acc_ff = None
            for mname, w in fullfov_active:
                wn = w / ff_sum
                arr = prob_cache[mname][cid].astype(np.float32)
                if fusion_mode == "geomean":
                    arr = np.log(np.clip(arr, 1e-6, 1.0))
                acc_ff = (wn * arr) if acc_ff is None else (acc_ff + wn * arr)
            acc[:, outside] = acc_ff[:, outside]

    seg = np.argmax(acc, axis=0).astype(np.uint8)
    if postprocess:
        seg = postprocess_lv_segmentation(seg)
    return seg


def evaluate_full_metrics(
    val_cases: List[str],
    gt_cache: Dict[str, Dict[str, Any]],
    quality_map: Dict[str, str],
    segs_by_cid: Dict[str, np.ndarray],
) -> Dict[str, Any]:
    rows: List[Dict[str, Any]] = []
    by_pv_pred: Dict[Tuple[str, str], Dict[str, Any]] = {}
    by_pv_gt: Dict[Tuple[str, str], Dict[str, Any]] = {}
    multi_cc_count = 0

    for cid in val_cases:
        meta = gt_cache[cid]
        gt_2d = meta["gt_2d"]
        sp_yx = meta["sp_yx"]
        seg_2d = segs_by_cid[cid]

        _, n_cc = ndi.label(seg_2d == 1)
        if n_cc > 1:
            multi_cc_count += 1

        lv_d = compute_dice(seg_2d == 1, gt_2d == 1)
        myo_d = compute_dice(seg_2d == 2, gt_2d == 2)
        la_d = compute_dice(seg_2d == 3, gt_2d == 3)
        pred_m = compute_lv_frame_metrics(seg_2d, sp_yx)

        pid, view, phase = meta["pid"], meta["view"], meta["phase"]
        by_pv_pred.setdefault((pid, view), {})[phase] = pred_m
        by_pv_gt.setdefault((pid, view), {})[phase] = meta["gt_metrics"]
        rows.append({
            "case_id": cid,
            "patient_id": pid,
            "view": view,
            "phase": phase,
            "quality": quality_map.get(cid, "Unknown"),
            "lv_dice": lv_d,
            "myo_dice": myo_d,
            "la_dice": la_d,
        })

    lv_sorted = sorted(r["lv_dice"] for r in rows)
    worst10_lv = float(np.mean(lv_sorted[: max(1, len(lv_sorted) // 10)]))

    bp_gt, bp_pr = [], []
    for pid in sorted({r["patient_id"] for r in rows}):
        p4, p2 = by_pv_pred.get((pid, "4CH"), {}), by_pv_pred.get((pid, "2CH"), {})
        g4, g2 = by_pv_gt.get((pid, "4CH"), {}), by_pv_gt.get((pid, "2CH"), {})
        if all(k in d for d in (p4, p2, g4, g2) for k in ("ED", "ES")):
            bp_gt.append(compute_biplane_ef(g4["ED"], g4["ES"], g2["ED"], g2["ES"]).ef_percent)
            bp_pr.append(compute_biplane_ef(p4["ED"], p4["ES"], p2["ED"], p2["ES"]).ef_percent)
    bg_a, bp_a = np.asarray(bp_gt), np.asarray(bp_pr)
    bp_diffs = bp_a - bg_a

    lv_s = summarize_values([r["lv_dice"] for r in rows])
    myo_s = summarize_values([r["myo_dice"] for r in rows])
    la_s = summarize_values([r["la_dice"] for r in rows])

    by_quality: Dict[str, Any] = {}
    for q in ("Good", "Medium", "Poor"):
        q_vals = [r["lv_dice"] for r in rows if r["quality"] == q]
        if q_vals:
            by_quality[q] = summarize_values(q_vals)

    return {
        "overall": {
            "lv_dice": lv_s,
            "myo_dice": myo_s,
            "la_dice": la_s,
            "mean3_dice": (lv_s["mean"] + myo_s["mean"] + la_s["mean"]) / 3.0,
            "worst10_lv_dice": worst10_lv,
            "multi_cc_count": multi_cc_count,
        },
        "by_view": {v: summarize_values([r["lv_dice"] for r in rows if r["view"] == v]) for v in ("4CH", "2CH")},
        "by_phase": {ph: summarize_values([r["lv_dice"] for r in rows if r["phase"] == ph]) for ph in ("ED", "ES")},
        "by_quality": by_quality,
        "biplane_ef": {
            "mae": float(np.mean(np.abs(bp_diffs))),
            "bias": float(np.mean(bp_diffs)),
            "r": float(np.corrcoef(bg_a, bp_a)[0, 1]),
            "esc_acc": float(np.mean([classify_ef_esc2021(g) == classify_ef_esc2021(p) for g, p in zip(bg_a, bp_a)])),
        },
        "worst5": sorted(rows, key=lambda r: r["lv_dice"])[:5],
    }


def main() -> None:
    t0 = time.perf_counter()
    splits = json.loads(SPLITS_PATH.read_text(encoding="utf-8"))
    val_cases: List[str] = sorted(splits[0]["val"])
    labels_dir = RAW_DIR / "labelsTr"

    model_dirs = {
        "M1": DEFAULT_M1_VAL,
        "M3": DEFAULT_M3_VAL,
        "TM_TTA": DEFAULT_TM_TTA_PROBS,
        "S2_TTA": DEFAULT_S2_TTA_DIR,
        "C25D_TTA": DEFAULT_C25D_TTA_DIR,
    }
    orient_modes = {k: detect_orientation_mode(d, val_cases[0], labels_dir, k) for k, d in model_dirs.items()}
    gt_cache, raw_prob_cache = preload_dataset(val_cases, model_dirs, orient_modes, labels_dir)
    quality_map = load_quality_map(val_cases)

    # Load leak-free Stage-1 Val ROI masks
    with np.load(str(STAGE2_OUT_DIR / "stage1_val_fg_cache.npz")) as zf:
        stage1_val_fg = {cid: zf[cid].astype(bool) for cid in val_cases}
    roi_valid_masks = build_roi_valid_masks(val_cases, stage1_val_fg)

    # Calibrate M3 in-place as float16 (keeps total RAM < 5 GB on 15 GB WSL2 VM!)
    print("[Precompute] Applying in-place M3 calibration (T_M3=1.8, float16 low-RAM mode)...", flush=True)
    gt_lv_masks: Dict[str, np.ndarray] = {}
    for cid in val_cases:
        gt_lv_masks[cid] = (gt_cache[cid]["gt_2d"] == 1)
        p_m3 = _temp_scale_probs(raw_prob_cache["M3"][cid].astype(np.float32), 1.8)
        raw_prob_cache["M3"][cid] = p_m3.astype(np.float16)
    prob_cal = raw_prob_cache

    # 1. Compute 5-Model Per-Image Oracle Upper Bound (v2 PP)
    solo_lv_dices: Dict[str, Dict[str, float]] = {k: {} for k in MODEL_KEYS}
    for k in MODEL_KEYS:
        for cid in val_cases:
            seg = postprocess_lv_segmentation(np.argmax(prob_cal[k][cid], axis=0).astype(np.uint8))
            solo_lv_dices[k][cid] = compute_dice(seg == 1, gt_lv_masks[cid])
    oracle_vals = [max(solo_lv_dices[k][cid] for k in MODEL_KEYS) for cid in val_cases]
    oracle_mean = float(np.mean(oracle_vals))
    oracle_4ch = float(np.mean([v for cid, v in zip(val_cases, oracle_vals) if parse_case_id(cid)[2] == "4CH"]))
    oracle_2ch = float(np.mean([v for cid, v in zip(val_cases, oracle_vals) if parse_case_id(cid)[2] == "2CH"]))
    print(f"\n[5-Model Per-Image Theoretical Oracle (v2 PP)] LV={oracle_mean:.4f} (4CH={oracle_4ch:.4f}, 2CH={oracle_2ch:.4f})", flush=True)

    # 2. Define 34 Diverse Candidate Ensemble Weight Vectors (Arith + GeoMean)
    candidates: List[Tuple[str, Dict[str, float], str]] = [
        # Strong 2-3 model lean combos
        ("M1+C25D (50:50) Arith",            {"M1": 0.50, "C25D_TTA": 0.50}, "arithmetic"),
        ("M1+S2+C25D (34:33:33) Arith",      {"M1": 0.34, "S2_TTA": 0.33, "C25D_TTA": 0.33}, "arithmetic"),
        ("M1+S2+C25D (40:30:30) Arith",      {"M1": 0.40, "S2_TTA": 0.30, "C25D_TTA": 0.30}, "arithmetic"),
        ("M1+S2+C25D (35:25:40) Arith",      {"M1": 0.35, "S2_TTA": 0.25, "C25D_TTA": 0.40}, "arithmetic"),
        ("M1+S2+C25D (34:33:33) Geo",        {"M1": 0.34, "S2_TTA": 0.33, "C25D_TTA": 0.33}, "geomean"),
        ("M1+TM+C25D (34:33:33) Arith",      {"M1": 0.34, "TM_TTA": 0.33, "C25D_TTA": 0.33}, "arithmetic"),
        ("M1+TM+S2 (34:33:33) Arith [2D]",   {"M1": 0.34, "TM_TTA": 0.33, "S2_TTA": 0.33}, "arithmetic"),
        # 4-model clean (M1, TM, S2, C25D) - fine grid
        ("4M Clean (25:25:25:25) Arith",     {"M1": 0.25, "TM_TTA": 0.25, "S2_TTA": 0.25, "C25D_TTA": 0.25}, "arithmetic"),
        ("4M Clean (30:20:25:25) Arith",     {"M1": 0.30, "TM_TTA": 0.20, "S2_TTA": 0.25, "C25D_TTA": 0.25}, "arithmetic"),
        ("4M Clean (30:15:25:30) Arith",     {"M1": 0.30, "TM_TTA": 0.15, "S2_TTA": 0.25, "C25D_TTA": 0.30}, "arithmetic"),
        ("4M Clean (35:15:25:25) Arith",     {"M1": 0.35, "TM_TTA": 0.15, "S2_TTA": 0.25, "C25D_TTA": 0.25}, "arithmetic"),
        ("4M Clean (35:15:20:30) Arith",     {"M1": 0.35, "TM_TTA": 0.15, "S2_TTA": 0.20, "C25D_TTA": 0.30}, "arithmetic"),
        ("4M Clean (25:20:25:30) Arith",     {"M1": 0.25, "TM_TTA": 0.20, "S2_TTA": 0.25, "C25D_TTA": 0.30}, "arithmetic"),
        ("4M Clean (20:20:25:35) Arith",     {"M1": 0.20, "TM_TTA": 0.20, "S2_TTA": 0.25, "C25D_TTA": 0.35}, "arithmetic"),
        ("4M Clean (25:25:25:25) Geo",       {"M1": 0.25, "TM_TTA": 0.25, "S2_TTA": 0.25, "C25D_TTA": 0.25}, "geomean"),
        ("4M Clean (30:20:25:25) Geo",       {"M1": 0.30, "TM_TTA": 0.20, "S2_TTA": 0.25, "C25D_TTA": 0.25}, "geomean"),
        ("4M Clean (30:15:25:30) Geo",       {"M1": 0.30, "TM_TTA": 0.15, "S2_TTA": 0.25, "C25D_TTA": 0.30}, "geomean"),
        ("4M Clean (25:20:25:30) Geo",       {"M1": 0.25, "TM_TTA": 0.20, "S2_TTA": 0.25, "C25D_TTA": 0.30}, "geomean"),
        ("4M Clean (20:20:20:40) Geo",       {"M1": 0.20, "TM_TTA": 0.20, "S2_TTA": 0.20, "C25D_TTA": 0.40}, "geomean"),
        # 5-model full (M1, M3, TM, S2, C25D) - fine grid
        ("5M (25:10:20:20:25) Arith",        {"M1": 0.25, "M3": 0.10, "TM_TTA": 0.20, "S2_TTA": 0.20, "C25D_TTA": 0.25}, "arithmetic"),
        ("5M (25:10:15:25:25) Arith",        {"M1": 0.25, "M3": 0.10, "TM_TTA": 0.15, "S2_TTA": 0.25, "C25D_TTA": 0.25}, "arithmetic"),
        ("5M (25:10:15:20:30) Arith",        {"M1": 0.25, "M3": 0.10, "TM_TTA": 0.15, "S2_TTA": 0.20, "C25D_TTA": 0.30}, "arithmetic"),
        ("5M (20:10:20:20:30) Arith",        {"M1": 0.20, "M3": 0.10, "TM_TTA": 0.20, "S2_TTA": 0.20, "C25D_TTA": 0.30}, "arithmetic"),
        ("5M (20:10:15:25:30) Arith",        {"M1": 0.20, "M3": 0.10, "TM_TTA": 0.15, "S2_TTA": 0.25, "C25D_TTA": 0.30}, "arithmetic"),
        ("5M (30:10:15:20:25) Arith",        {"M1": 0.30, "M3": 0.10, "TM_TTA": 0.15, "S2_TTA": 0.20, "C25D_TTA": 0.25}, "arithmetic"),
        ("5M (25:15:15:20:25) Arith",        {"M1": 0.25, "M3": 0.15, "TM_TTA": 0.15, "S2_TTA": 0.20, "C25D_TTA": 0.25}, "arithmetic"),
        ("5M (20:05:20:25:30) Arith",        {"M1": 0.20, "M3": 0.05, "TM_TTA": 0.20, "S2_TTA": 0.25, "C25D_TTA": 0.30}, "arithmetic"),
        ("5M (25:10:20:20:25) Geo",          {"M1": 0.25, "M3": 0.10, "TM_TTA": 0.20, "S2_TTA": 0.20, "C25D_TTA": 0.25}, "geomean"),
        ("5M (25:10:15:25:25) Geo",          {"M1": 0.25, "M3": 0.10, "TM_TTA": 0.15, "S2_TTA": 0.25, "C25D_TTA": 0.25}, "geomean"),
        ("5M (25:10:15:20:30) Geo",          {"M1": 0.25, "M3": 0.10, "TM_TTA": 0.15, "S2_TTA": 0.20, "C25D_TTA": 0.30}, "geomean"),
        ("5M (20:10:20:20:30) Geo",          {"M1": 0.20, "M3": 0.10, "TM_TTA": 0.20, "S2_TTA": 0.20, "C25D_TTA": 0.30}, "geomean"),
        ("5M (20:10:15:25:30) Geo",          {"M1": 0.20, "M3": 0.10, "TM_TTA": 0.15, "S2_TTA": 0.25, "C25D_TTA": 0.30}, "geomean"),
        ("5M (15:10:15:20:40) Geo",          {"M1": 0.15, "M3": 0.10, "TM_TTA": 0.15, "S2_TTA": 0.20, "C25D_TTA": 0.40}, "geomean"),
        ("5M (25:05:20:20:30) Geo",          {"M1": 0.25, "M3": 0.05, "TM_TTA": 0.20, "S2_TTA": 0.20, "C25D_TTA": 0.30}, "geomean"),
    ]

    print(f"\n[Fine Sweep] Evaluating {len(candidates)} candidate ensembles on 400 cases (v2 PP)...", flush=True)
    t_sw = time.perf_counter()
    cand_lv: Dict[str, Dict[str, float]] = {}
    cand_means: List[Tuple[float, float, float, float, float, str]] = []

    for idx, (cname, w, mode) in enumerate(candidates, start=1):
        lv_map: Dict[str, float] = {}
        for cid in val_cases:
            seg = fuse_case_seg(cid, prob_cal, roi_valid_masks, w, fusion_mode=mode, postprocess=True)
            lv_map[cid] = compute_dice(seg == 1, gt_lv_masks[cid])
        cand_lv[cname] = lv_map
        m_all = float(np.mean(list(lv_map.values())))
        m_4ch = float(np.mean([v for cid, v in lv_map.items() if parse_case_id(cid)[2] == "4CH"]))
        m_2ch = float(np.mean([v for cid, v in lv_map.items() if parse_case_id(cid)[2] == "2CH"]))
        m_ed = float(np.mean([v for cid, v in lv_map.items() if parse_case_id(cid)[3] == "ED"]))
        m_es = float(np.mean([v for cid, v in lv_map.items() if parse_case_id(cid)[3] == "ES"]))
        cand_means.append((m_all, m_4ch, m_2ch, m_ed, m_es, cname))
        if idx % 10 == 0 or idx == len(candidates):
            print(f"  Sweep progress: {idx:2d}/{len(candidates)} ({time.perf_counter() - t_sw:.1f}s)", flush=True)

    cand_means.sort(reverse=True)
    print("\n=== TOP 10 CANDIDATES (v2 PP, N=400) ===")
    print(f"{'Candidate':34s} | {'LV':>6s} | {'4CH':>6s} | {'2CH':>6s} | {'ED':>6s} | {'ES':>6s}")
    print("-" * 78)
    for m_all, m_4ch, m_2ch, m_ed, m_es, cname in cand_means[:10]:
        print(f"{cname:34s} | {m_all:.4f} | {m_4ch:.4f} | {m_2ch:.4f} | {m_ed:.4f} | {m_es:.4f}")

    # 3. Strict 5-Subfold Patient-Level Nested OOF CV:
    #    (a) Global best weight selection
    #    (b) View-Adaptive (separate best weight for 4CH and 2CH)
    #    (c) Phase-Adaptive (separate best weight for ED and ES)
    #    (d) View x Phase Adaptive (4CH_ED, 4CH_ES, 2CH_ED, 2CH_ES)
    val_pids = sorted({parse_case_id(c)[1] for c in val_cases})
    cand_dict = {cname: (w, mode) for cname, w, mode in candidates}

    oof_global_lv: List[float] = []
    oof_view_lv: List[float] = []
    oof_phase_lv: List[float] = []
    oof_vp_lv: List[float] = []

    oof_view_segs: Dict[str, np.ndarray] = {}
    oof_vp_segs: Dict[str, np.ndarray] = {}
    chosen_global: List[str] = []
    chosen_view: List[Dict[str, str]] = []
    chosen_phase: List[Dict[str, str]] = []
    chosen_vp: List[Dict[str, str]] = []

    for f_idx in range(5):
        test_pids = set(val_pids[f_idx::5])
        tr_cids = [c for c in val_cases if parse_case_id(c)[1] not in test_pids]
        te_cids = [c for c in val_cases if parse_case_id(c)[1] in test_pids]

        # (a) Global
        best_g = max(cand_lv.keys(), key=lambda cn: float(np.mean([cand_lv[cn][c] for c in tr_cids])))
        chosen_global.append(best_g)
        oof_global_lv.extend([cand_lv[best_g][c] for c in te_cids])

        # (b) View-Adaptive
        cv_map: Dict[str, str] = {}
        for v in ("4CH", "2CH"):
            tr_v = [c for c in tr_cids if parse_case_id(c)[2] == v]
            cv_map[v] = max(cand_lv.keys(), key=lambda cn: float(np.mean([cand_lv[cn][c] for c in tr_v])))
        chosen_view.append(cv_map)
        for c in te_cids:
            v = parse_case_id(c)[2]
            cn = cv_map[v]
            oof_view_lv.append(cand_lv[cn][c])
            w, mode = cand_dict[cn]
            oof_view_segs[c] = fuse_case_seg(c, prob_cal, roi_valid_masks, w, fusion_mode=mode, postprocess=True)

        # (c) Phase-Adaptive
        cp_map: Dict[str, str] = {}
        for ph in ("ED", "ES"):
            tr_p = [c for c in tr_cids if parse_case_id(c)[3] == ph]
            cp_map[ph] = max(cand_lv.keys(), key=lambda cn: float(np.mean([cand_lv[cn][c] for c in tr_p])))
        chosen_phase.append(cp_map)
        for c in te_cids:
            ph = parse_case_id(c)[3]
            oof_phase_lv.append(cand_lv[cp_map[ph]][c])

        # (d) View x Phase Adaptive
        cvp_map: Dict[str, str] = {}
        for v in ("4CH", "2CH"):
            for ph in ("ED", "ES"):
                k_vp = f"{v}_{ph}"
                tr_vp = [c for c in tr_cids if parse_case_id(c)[2] == v and parse_case_id(c)[3] == ph]
                cvp_map[k_vp] = max(cand_lv.keys(), key=lambda cn: float(np.mean([cand_lv[cn][c] for c in tr_vp])))
        chosen_vp.append(cvp_map)
        for c in te_cids:
            k_vp = f"{parse_case_id(c)[2]}_{parse_case_id(c)[3]}"
            cn = cvp_map[k_vp]
            oof_vp_lv.append(cand_lv[cn][c])
            w, mode = cand_dict[cn]
            oof_vp_segs[c] = fuse_case_seg(c, prob_cal, roi_valid_masks, w, fusion_mode=mode, postprocess=True)

    nested_summary = {
        "global_oof_lv": float(np.mean(oof_global_lv)),
        "view_adaptive_oof_lv": float(np.mean(oof_view_lv)),
        "phase_adaptive_oof_lv": float(np.mean(oof_phase_lv)),
        "view_phase_adaptive_oof_lv": float(np.mean(oof_vp_lv)),
        "chosen_global": chosen_global,
        "chosen_view": chosen_view,
        "chosen_phase": chosen_phase,
        "chosen_view_phase": chosen_vp,
    }
    print("\n=== STRICT 5-SUBFOLD PATIENT NESTED OOF CV (0% TUNING LEAKAGE) ===")
    print(f"  Global best weight OOF LV          : {nested_summary['global_oof_lv']:.4f}")
    print(f"  View-Adaptive (4CH/2CH) OOF LV     : {nested_summary['view_adaptive_oof_lv']:.4f}")
    print(f"  Phase-Adaptive (ED/ES) OOF LV      : {nested_summary['phase_adaptive_oof_lv']:.4f}")
    print(f"  View x Phase Adaptive OOF LV       : {nested_summary['view_phase_adaptive_oof_lv']:.4f}")

    # 4. Full Detailed Quality-Stratified Breakdown for Key Solo Models + Top Ensembles
    top1_name = cand_means[0][5]
    top2_name = cand_means[1][5]

    report_specs: List[Tuple[str, Optional[Dict[str, float]], str, Optional[Dict[str, np.ndarray]]]] = [
        ("Solo M1 (nnU-Net Std 2D)",       {"M1": 1.0}, "arithmetic", None),
        ("Solo M3 (nnU-Net CardiacOpt)",   {"M3": 1.0}, "arithmetic", None),
        ("Solo TM_TTA (ConvNeXt-S 2D)",    {"TM_TTA": 1.0}, "arithmetic", None),
        ("Solo S2_TTA (MaxViT-ROI 2D)",    {"S2_TTA": 1.0}, "arithmetic", None),
        ("Solo C25D_TTA (7ch 2.5D Cine)",  {"C25D_TTA": 1.0}, "arithmetic", None),
        ("2D Trio (M1+TM+S2 Eq)",          {"M1": 1/3, "TM_TTA": 1/3, "S2_TTA": 1/3}, "arithmetic", None),
        ("2M Fast (M1+C25D 50:50)",        {"M1": 0.5, "C25D_TTA": 0.5}, "arithmetic", None),
        ("3M Our Trio (M1+S2+C25D Eq)",    {"M1": 1/3, "S2_TTA": 1/3, "C25D_TTA": 1/3}, "arithmetic", None),
        (f"Sweep #1: {top1_name}",         cand_dict[top1_name][0], cand_dict[top1_name][1], None),
        (f"Sweep #2: {top2_name}",         cand_dict[top2_name][0], cand_dict[top2_name][1], None),
        ("Nested OOF View-Adaptive",       None, "oof", oof_view_segs),
        ("Nested OOF View x Phase",        None, "oof", oof_vp_segs),
    ]

    detailed_results: Dict[str, Any] = {}
    print(f"\n{'='*138}\n  QUALITY-STRATIFIED & CLINICAL BREAKDOWN (Fold 0, N=400, 0% Leakage, v2 PP)\n{'='*138}")
    print(
        f"{'Model / Ensemble':34s} | {'LV':>6s} | {'Med':>6s} | {'W10%':>6s} | "
        f"{'Good':>6s} | {'MedQ':>6s} | {'Poor':>6s} | {'4CH':>6s} | {'2CH':>6s} | "
        f"{'ED':>6s} | {'ES':>6s} | {'Mean3':>6s} | {'EF MAE':>6s} | {'r':>5s} | {'ESC':>4s}"
    )
    print("-" * 138)

    for label, w, mode, pre_segs in report_specs:
        if pre_segs is not None:
            segs = pre_segs
        else:
            assert w is not None
            segs = {
                cid: fuse_case_seg(cid, prob_cal, roi_valid_masks, w, fusion_mode=mode, postprocess=True)
                for cid in val_cases
            }
        res = evaluate_full_metrics(val_cases, gt_cache, quality_map, segs)
        detailed_results[label] = res
        ov = res["overall"]
        bq = res["by_quality"]
        ef = res["biplane_ef"]
        print(
            f"{label:34s} | {ov['lv_dice']['mean']:.4f} | {ov['lv_dice']['median']:.4f} | {ov['worst10_lv_dice']:.4f} | "
            f"{bq['Good']['mean']:.4f} | {bq['Medium']['mean']:.4f} | {bq['Poor']['mean']:.4f} | "
            f"{res['by_view']['4CH']['mean']:.4f} | {res['by_view']['2CH']['mean']:.4f} | "
            f"{res['by_phase']['ED']['mean']:.4f} | {res['by_phase']['ES']['mean']:.4f} | "
            f"{ov['mean3_dice']:.4f} | {ef['mae']:5.2f}p | {ef['r']:.3f} | {ef['esc_acc']*100:3.0f}%"
        )

    out_payload = {
        "n_cases": len(val_cases),
        "quality_counts": {q: sum(1 for cid in val_cases if quality_map[cid] == q) for q in ("Good", "Medium", "Poor")},
        "oracle_5model_upper_bound": {
            "lv_mean": oracle_mean,
            "lv_4ch": oracle_4ch,
            "lv_2ch": oracle_2ch,
        },
        "sweep_top15": [
            {"rank": i + 1, "name": cname, "lv": m_all, "4ch": m_4ch, "2ch": m_2ch, "ed": m_ed, "es": m_es}
            for i, (m_all, m_4ch, m_2ch, m_ed, m_es, cname) in enumerate(cand_means[:15])
        ],
        "nested_oof_cv": nested_summary,
        "detailed_results": detailed_results,
        "elapsed_sec": round(time.perf_counter() - t0, 1),
    }

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    out_json = OUTPUT_DIR / "eval_final_5model_analysis.json"
    out_json.write_text(json.dumps(out_payload, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nDone in {time.perf_counter() - t0:.1f}s -> Saved {out_json}")


if __name__ == "__main__":
    main()
