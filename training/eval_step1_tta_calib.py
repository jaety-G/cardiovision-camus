#!/usr/bin/env python3
"""Step 1 (Zero Retraining, ~2 min): Cardiac-Safe 5-View TTA + Calibrated Fusion Benchmark (Fold 0, N=400).

1. Runs 5-View Cardiac-Safe TTA (NO mirroring/flipping!) on Teammate 1 (Full-FOV ConvNeXt-S MTL):
   - Views: (448, 0 deg), (448, -5 deg), (448, +5 deg), (512, 0 deg), (416, 0 deg)
   - Exact inverse-rotation on square letterbox before uncropping to native resolution.
   - Caches float16 .npz probabilities into teammate_handoff/val_probs_fold0_tta5/.
2. Compares against cached M1 (nnU-Net Standard), M3 (nnU-Net CardiacOpt), and TM (No TTA):
   - Arithmetic Mean (33:33:34 equal, 35:25:40, 50:50)
   - Geometric Mean / Log-Prob Fusion (zero tuned hyperparameters)
   - Principled Temperature Dampening for overconfident M3 (T_M3 = 1.5, 2.0)
   - Both Raw (0% postprocess) and v2 Anatomical Post-Processing, including Biplane Simpson EF!

Usage (inside WSL with ~/venv_camus activated):
    source ~/venv_camus/bin/activate
    python /home/ayu/bootcamp/training/eval_step1_tta_calib.py
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import nibabel as nib
import numpy as np
import SimpleITK as sitk
import torch
import torch.nn.functional as F
from scipy import ndimage as ndi

_HERE = Path(__file__).resolve().parent
_ROOT = _HERE.parent
_WEB_DIR = _ROOT / "web"
_TM_DIR = _ROOT / "teammate_handoff"
for _p in (_HERE, _WEB_DIR, _TM_DIR):
    if _p.is_dir() and str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from eval_lv import parse_case_id, summarize_values
from eval_team_ensemble import (
    DEFAULT_M1_VAL,
    DEFAULT_M3_VAL,
    DEFAULT_TM_CKPT,
    DEFAULT_TM_PROBS,
    RAW_DIR,
    SPLITS_PATH,
    OUTPUT_DIR,
    detect_orientation_mode,
    preload_dataset,
)
from lv_metrics import (
    classify_ef_esc2021,
    compute_biplane_ef,
    compute_dice,
    compute_ef,
    compute_lv_frame_metrics,
    postprocess_lv_segmentation,
)

DEFAULT_TM_TTA_PROBS = _TM_DIR / "val_probs_fold0_tta5"

# 5-View Cardiac-Safe TTA (NO horizontal/vertical flip!)
TTA_VIEWS: List[Tuple[int, float]] = [
    (448, 0.0),
    (448, -5.0),
    (448, +5.0),
    (512, 0.0),
    (416, 0.0),
]


def _rotate_square(x: torch.Tensor, angle_deg: float, mode: str = "bilinear", padding_mode: str = "zeros") -> torch.Tensor:
    if abs(angle_deg) < 1e-6:
        return x
    rad = math.radians(angle_deg)
    c, s = math.cos(rad), math.sin(rad)
    theta = torch.tensor([[[c, -s, 0.0], [s, c, 0.0]]], dtype=x.dtype, device=x.device).expand(x.shape[0], -1, -1)
    grid = F.affine_grid(theta, size=x.size(), align_corners=False)
    return F.grid_sample(x, grid, mode=mode, padding_mode=padding_mode, align_corners=False)


@torch.no_grad()
def predict_array_safe_tta(
    model: torch.nn.Module,
    device: torch.device,
    img_2d: np.ndarray,
    views: List[Tuple[int, float]] = TTA_VIEWS,
) -> Tuple[np.ndarray, np.ndarray]:
    """Run multi-scale + small-rotation cardiac-safe TTA on an upright 2D array (H, W)."""
    from infer_fullfov_mtl import letterbox_2d

    H, W = img_2d.shape
    probs_sum = None
    for size, angle_deg in views:
        img_pad, (top, left, nh, nw, _, _) = letterbox_2d(img_2d, size=size)
        x = torch.from_numpy(img_pad)[None, None].to(device)
        if abs(angle_deg) > 1e-6:
            x = _rotate_square(x, angle_deg, mode="bilinear", padding_mode="zeros")
        with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
            logits = model(x).float()
        probs = F.softmax(logits, dim=1)
        if abs(angle_deg) > 1e-6:
            probs = _rotate_square(probs, -angle_deg, mode="bilinear", padding_mode="border")
        p_crop = probs[:, :, top : top + nh, left : left + nw]
        p_nat = F.interpolate(p_crop, size=(H, W), mode="bilinear", align_corners=False)
        probs_sum = p_nat if probs_sum is None else (probs_sum + p_nat)

    probs_avg = probs_sum / float(len(views))
    probs_avg = probs_avg / probs_avg.sum(dim=1, keepdim=True).clamp(min=1e-7)
    probs_np = probs_avg[0].cpu().numpy().astype(np.float32)
    mask_np = np.argmax(probs_np, axis=0).astype(np.uint8)
    return mask_np, probs_np


def ensure_tm_tta_probs(
    val_cases: List[str],
    images_dir: Path,
    ckpt_path: Path,
    out_dir: Path,
    device_str: Optional[str] = None,
    force: bool = False,
) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    missing = [cid for cid in val_cases if force or not (out_dir / f"{cid}.npz").exists()]
    if not missing:
        print(f"[TM-TTA Cache] Found all {len(val_cases)} cached .npz files in {out_dir}")
        return

    print(f"[TM 5-View Safe TTA] Running {len(TTA_VIEWS)}-view TTA on {len(missing)}/{len(val_cases)} Fold 0 val cases...")
    from infer_fullfov_mtl import load_model, save_native_nifti

    t0 = time.perf_counter()
    model, device = load_model(str(ckpt_path), device=device_str)
    print(f"  Loaded {ckpt_path.name} on {device} | Views: {TTA_VIEWS}")

    for idx, cid in enumerate(missing, 1):
        img_p = images_dir / f"{cid}_0000.nii.gz"
        ref = sitk.ReadImage(str(img_p))
        arr = np.squeeze(sitk.GetArrayFromImage(ref)).astype(np.float32)
        mask_nat, probs_nat = predict_array_safe_tta(model, device, arr, views=TTA_VIEWS)
        save_native_nifti(mask_nat, ref, out_dir / f"{cid}.nii.gz")
        np.savez_compressed(out_dir / f"{cid}.npz", probabilities=probs_nat.astype(np.float16))
        if idx % 100 == 0 or idx == len(missing):
            el = time.perf_counter() - t0
            print(f"  [{idx}/{len(missing)}] elapsed {el:.1f}s ({el / idx * 1000:.1f} ms/img)")


def _temp_scale_probs(p: np.ndarray, temp: float) -> np.ndarray:
    """Apply principled temperature scaling softmax(log(p) / T) to a probability map (C, H, W)."""
    if abs(temp - 1.0) < 1e-6:
        return p
    lp = np.log(np.clip(p, 1e-6, 1.0)) / float(temp)
    lp -= np.max(lp, axis=0, keepdims=True)
    ep = np.exp(lp)
    return ep / np.sum(ep, axis=0, keepdims=True)


def evaluate_fusion(
    val_cases: List[str],
    gt_cache: Dict[str, Dict[str, Any]],
    prob_cache: Dict[str, Dict[str, np.ndarray]],
    weights: Dict[str, float],
    fusion_mode: str = "arithmetic",  # "arithmetic" | "geometric"
    temps: Optional[Dict[str, float]] = None,
    postprocess: bool = True,
) -> Dict[str, Any]:
    active = [(k, w) for k, w in weights.items() if w > 0.0]
    w_sum = sum(w for _, w in active)
    active = [(k, w / w_sum) for k, w in active]
    temps = temps or {}

    rows: List[Dict[str, Any]] = []
    by_pv_pred: Dict[Tuple[str, str], Dict[str, Any]] = {}
    by_pv_gt: Dict[Tuple[str, str], Dict[str, Any]] = {}
    multi_cc_count = 0

    for cid in val_cases:
        meta = gt_cache[cid]
        gt_2d = meta["gt_2d"]
        sp_yx = meta["sp_yx"]

        if fusion_mode == "geometric":
            acc = None
            for mname, w in active:
                pm = prob_cache[mname][cid].astype(np.float32)
                t_val = temps.get(mname, 1.0)
                lp = np.log(np.clip(pm, 1e-6, 1.0)) / float(t_val)
                acc = (w * lp) if acc is None else (acc + w * lp)
            seg_2d = np.argmax(acc, axis=0).astype(np.uint8)
        else:
            acc = None
            for mname, w in active:
                pm = _temp_scale_probs(prob_cache[mname][cid].astype(np.float32), temps.get(mname, 1.0))
                acc = (w * pm) if acc is None else (acc + w * pm)
            seg_2d = np.argmax(acc, axis=0).astype(np.uint8)

        if postprocess:
            seg_2d = postprocess_lv_segmentation(seg_2d)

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
        rows.append({"case_id": cid, "patient_id": pid, "view": view, "phase": phase, "lv_dice": lv_d, "myo_dice": myo_d, "la_dice": la_d})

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
    return {
        "weights": weights,
        "fusion_mode": fusion_mode,
        "temps": temps,
        "postprocess": postprocess,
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
        "biplane_ef": {
            "mae": float(np.mean(np.abs(bp_diffs))),
            "bias": float(np.mean(bp_diffs)),
            "r": float(np.corrcoef(bg_a, bp_a)[0, 1]),
            "esc_acc": float(np.mean([classify_ef_esc2021(g) == classify_ef_esc2021(p) for g, p in zip(bg_a, bp_a)])),
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Step 1: Cardiac-Safe 5-View TTA + Calibrated Fusion (Fold 0)")
    parser.add_argument("--device", type=str, default=None)
    parser.add_argument("--force-tta", action="store_true")
    args = parser.parse_args()

    splits = json.loads(SPLITS_PATH.read_text(encoding="utf-8"))
    val_cases = sorted(splits[0]["val"])
    images_dir = RAW_DIR / "imagesTr"
    labels_dir = RAW_DIR / "labelsTr"

    ensure_tm_tta_probs(val_cases, images_dir, DEFAULT_TM_CKPT, DEFAULT_TM_TTA_PROBS, device_str=args.device, force=args.force_tta)

    model_dirs = {
        "M1": DEFAULT_M1_VAL,
        "M3": DEFAULT_M3_VAL,
        "TM": DEFAULT_TM_PROBS,
        "TM_TTA": DEFAULT_TM_TTA_PROBS,
    }
    orient_modes = {k: detect_orientation_mode(d, val_cases[0], labels_dir, k) for k, d in model_dirs.items()}
    gt_cache, prob_cache = preload_dataset(val_cases, model_dirs, orient_modes, labels_dir)

    # (label, weights, fusion_mode, temps)
    experiments: List[Tuple[str, Dict[str, float], str, Dict[str, float]]] = [
        ("TM Only (No TTA)", {"TM": 1.0}, "arithmetic", {}),
        ("TM_TTA Only (5-View Safe)", {"TM_TTA": 1.0}, "arithmetic", {}),
        ("Baseline M1+M3+TM (33:33:34)", {"M1": 1, "M3": 1, "TM": 1}, "arithmetic", {}),
        ("TTA M1+TM_TTA (50:50)", {"M1": 1, "TM_TTA": 1}, "arithmetic", {}),
        ("TTA M1+M3+TM_TTA (33:33:34)", {"M1": 1, "M3": 1, "TM_TTA": 1}, "arithmetic", {}),
        ("TTA M1+M3+TM_TTA (35:25:40)", {"M1": 0.35, "M3": 0.25, "TM_TTA": 0.40}, "arithmetic", {}),
        ("GeoMean M1+M3+TM_TTA (Equal)", {"M1": 1, "M3": 1, "TM_TTA": 1}, "geometric", {}),
        ("GeoMean M1+M3+TM_TTA (35:25:40)", {"M1": 0.35, "M3": 0.25, "TM_TTA": 0.40}, "geometric", {}),
        ("Calib(T_M3=1.5) Arith (Equal)", {"M1": 1, "M3": 1, "TM_TTA": 1}, "arithmetic", {"M3": 1.5}),
        ("Calib(T_M3=1.8) Arith (35:25:40)", {"M1": 0.35, "M3": 0.25, "TM_TTA": 0.40}, "arithmetic", {"M3": 1.8}),
        ("Calib(T_M3=1.5) GeoMean (Equal)", {"M1": 1, "M3": 1, "TM_TTA": 1}, "geometric", {"M3": 1.5}),
    ]

    out_all: Dict[str, Any] = {"raw_no_postprocess": {}, "v2_postprocess": {}}
    for pp_flag, bkey, title in [
        (False, "raw_no_postprocess", "A. 후처리 0% (Raw)"),
        (True, "v2_postprocess", "B. v2 해부학 후처리 적용"),
    ]:
        print(f"\n### {title}")
        print("| Setting | LV Mean | LV Med | MYO | LA | Mean3 | W10% | 4CH | 2CH | ED | ES | BP EF MAE (r, ESC) |")
        print("| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")
        for lbl, w, fm, tmps in experiments:
            res = evaluate_fusion(val_cases, gt_cache, prob_cache, w, fusion_mode=fm, temps=tmps, postprocess=pp_flag)
            out_all[bkey][lbl] = res
            ov = res["overall"]
            bp = res["biplane_ef"]
            print(
                f"| {lbl:<32} | **{ov['lv_dice']['mean']:.4f}** | {ov['lv_dice']['median']:.4f} | "
                f"{ov['myo_dice']['mean']:.4f} | {ov['la_dice']['mean']:.4f} | **{ov['mean3_dice']:.4f}** | "
                f"{ov['worst10_lv_dice']:.4f} | {res['by_view']['4CH']['mean']:.4f} | {res['by_view']['2CH']['mean']:.4f} | "
                f"{res['by_phase']['ED']['mean']:.4f} | {res['by_phase']['ES']['mean']:.4f} | "
                f"{bp['mae']:.2f}%p (r={bp['r']:.3f}, {bp['esc_acc']*100:.0f}%) |"
            )

    out_p = OUTPUT_DIR / "eval_step1_tta_calib_fold0.json"
    out_p.write_text(json.dumps(out_all, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nSaved -> {out_p}")


if __name__ == "__main__":
    main()
