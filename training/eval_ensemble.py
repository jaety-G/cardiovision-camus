#!/usr/bin/env python3
"""Ensemble Fold 0 validation softmax probabilities (.npz) from Model 1 (Standard) + Model 2 (NoMirroring).

Evaluates Model 1 alone, Model 2 alone, and weighted probability ensembles (e.g. 50:50, 40:60)
with our 3-class anatomical LV post-processing, plus 100-patient EF clinical accuracy!

Usage (after train_nnunet_nomirror_250.py finishes):
    source ~/venv_camus/bin/activate
    python /home/ayu/bootcamp/training/eval_ensemble.py
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile
from pathlib import Path
from typing import Any, Dict, List, Tuple

import nibabel as nib
import numpy as np

_HERE = Path(__file__).resolve().parent
_WEB_DIR = _HERE.parent / "web"
for _p in (_HERE, _WEB_DIR):
    if _p.is_dir() and str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from eval_lv import parse_case_id, summarize_values
from lv_metrics import (
    classify_ef_esc2021,
    compute_dice,
    compute_ef,
    compute_lv_frame_metrics,
    nifti_slice_to_display,
    postprocess_lv_segmentation,
    spacing_xy_to_yx,
)

RESULTS_ROOT = Path(
    os.environ.get("nnUNet_results", "/home/ayu/bootcamp/nnUNet_data/nnUNet_results")
) / "Dataset001_CAMUS"
RAW_DIR = Path(
    os.environ.get("nnUNet_raw", "/home/ayu/bootcamp/nnUNet_data/nnUNet_raw")
) / "Dataset001_CAMUS"
OUTPUT_DIR = Path("/home/ayu/bootcamp/eval_outputs")

DEFAULT_M1_VAL = RESULTS_ROOT / "nnUNetTrainer_250epochs__nnUNetResEncUNetMPlans__2d" / "fold_0" / "validation"
DEFAULT_M2_VAL = RESULTS_ROOT / "nnUNetTrainerNoMirroring__nnUNetResEncUNetMPlans__2d" / "fold_0" / "validation"
DEFAULT_M3_VAL = RESULTS_ROOT / "nnUNetTrainerNoMirroring_CardiacOpt__nnUNetResEncUNetMPlans__2d" / "fold_0" / "validation"


def _load_probs(npz_path: Path) -> np.ndarray:
    with np.load(str(npz_path)) as z:
        key = "probabilities" if "probabilities" in z.files else z.files[0]
        return z[key].astype(np.float32)


def _seg_to_display_matching_gt(
    seg_zyx: np.ndarray,
    gt_2d: np.ndarray,
    ref_nii_path: Path,
) -> np.ndarray:
    """Align (Z=1, Y, X) argmax array from nnU-Net .npz to display-oriented GT (H, W).

    Uses SimpleITKIOWithReorient via the corresponding .pkl if needed, or direct shape match.
    """
    # Standard CAMUS nnU-Net 2D: .npz probabilities have shape (C, 1, H, W) where H=ny, W=nx
    # which already matches nibabel (nx, ny).T == (H, W) unless SimpleITK reoriented axes!
    s2d = seg_zyx[0] if seg_zyx.ndim == 3 else seg_zyx
    if s2d.shape == gt_2d.shape:
        # Verify orientation matches the already-saved NIfTI prediction from nnU-Net
        ref_arr = np.rint(nib.load(str(ref_nii_path)).get_fdata()).astype(np.uint8)
        ref_2d = nifti_slice_to_display(ref_arr[..., 0] if ref_arr.ndim == 3 else ref_arr)
        if np.array_equal(s2d == 1, ref_2d == 1) or compute_dice(s2d == 1, ref_2d == 1) > 0.99:
            return s2d
        # Test axis flips if SimpleITKIOWithReorient inverted X/Y internally
        for candidate in (
            s2d[::-1, :],
            s2d[:, ::-1],
            s2d[::-1, ::-1],
        ):
            if compute_dice(candidate == 1, ref_2d == 1) > 0.99:
                return candidate
    if s2d.T.shape == gt_2d.shape:
        return s2d.T
    return s2d


def detect_npz_orientation_transform(m1_val: Path) -> str:
    """Detect once whether .npz argmax needs flipping relative to saved .nii.gz predictions."""
    sample_npz = sorted(m1_val.glob("*.npz"))[0]
    sample_nii = m1_val / f"{sample_npz.stem}.nii.gz"
    probs = _load_probs(sample_npz)
    seg = np.argmax(probs, axis=0)
    s2d = seg[0] if seg.ndim == 3 else seg
    ref_arr = np.rint(nib.load(str(sample_nii)).get_fdata()).astype(np.uint8)
    ref_2d = nifti_slice_to_display(ref_arr[..., 0] if ref_arr.ndim == 3 else ref_arr)

    transforms = {
        "id": lambda a: a,
        "flip_y": lambda a: a[::-1, :],
        "flip_x": lambda a: a[:, ::-1],
        "flip_xy": lambda a: a[::-1, ::-1],
        "T": lambda a: a.T,
    }
    best_name, best_d = "id", -1.0
    for name, fn in transforms.items():
        cand = fn(s2d)
        if cand.shape == ref_2d.shape:
            d = compute_dice(cand == 1, ref_2d == 1)
            if d > best_d:
                best_name, best_d = name, d
    print(f"[Orientation Check] Detected .npz -> display transform: '{best_name}' (match Dice={best_d:.6f})")
    return best_name


def apply_transform(arr_2d: np.ndarray, mode: str) -> np.ndarray:
    if mode == "flip_y":
        return arr_2d[::-1, :]
    if mode == "flip_x":
        return arr_2d[:, ::-1]
    if mode == "flip_xy":
        return arr_2d[::-1, ::-1]
    if mode == "T":
        return arr_2d.T
    return arr_2d


def evaluate_multi_weights(
    case_names: List[str],
    val_dirs: List[Path],
    weights: List[float],
    labels_dir: Path,
    orient_mode: str,
    postprocess: bool = True,
) -> Dict[str, Any]:
    rows: List[Dict[str, Any]] = []
    pred_masks: Dict[str, np.ndarray] = {}
    gt_masks: Dict[str, np.ndarray] = {}
    spacings: Dict[str, Tuple[float, float]] = {}

    for cid in case_names:
        blended = None
        for vd, w in zip(val_dirs, weights):
            if w <= 0.0:
                continue
            p = _load_probs(vd / f"{cid}.npz")
            blended = (w * p) if blended is None else (blended + w * p)

        seg_zyx = np.argmax(blended, axis=0).astype(np.uint8)
        s2d = apply_transform(seg_zyx[0] if seg_zyx.ndim == 3 else seg_zyx, orient_mode)
        if postprocess:
            s2d = postprocess_lv_segmentation(s2d)

        gt_nii = nib.load(str(labels_dir / f"{cid}.nii.gz"))
        gt_raw = np.rint(gt_nii.get_fdata()).astype(np.uint8)
        gt_2d = nifti_slice_to_display(gt_raw[..., 0] if gt_raw.ndim == 3 else gt_raw)

        _, pid, view, phase = parse_case_id(cid)
        rows.append(
            {
                "case_id": cid,
                "patient_id": pid,
                "view": view,
                "phase": phase,
                "lv_dice": compute_dice(s2d == 1, gt_2d == 1),
                "myo_dice": compute_dice(s2d == 2, gt_2d == 2),
                "la_dice": compute_dice(s2d == 3, gt_2d == 3),
            }
        )
        pred_masks[cid] = s2d
        gt_masks[cid] = gt_2d
        spacings[cid] = spacing_xy_to_yx(gt_nii.header.get_zooms()[:2])

    by_pv: Dict[Tuple[str, str], Dict[str, str]] = {}
    for r in rows:
        by_pv.setdefault((r["patient_id"], r["view"]), {})[r["phase"]] = r["case_id"]

    ef_eval: Dict[str, Any] = {}
    for view in ("4CH", "2CH"):
        gt_efs, pr_efs = [], []
        grade_ok = 0
        for (pid, v), phases in sorted(by_pv.items()):
            if v != view or "ED" not in phases or "ES" not in phases:
                continue
            ed_id, es_id = phases["ED"], phases["ES"]
            ef_gt = compute_ef(
                compute_lv_frame_metrics(gt_masks[ed_id], spacings[ed_id]),
                compute_lv_frame_metrics(gt_masks[es_id], spacings[es_id]),
            )
            ef_pr = compute_ef(
                compute_lv_frame_metrics(pred_masks[ed_id], spacings[ed_id]),
                compute_lv_frame_metrics(pred_masks[es_id], spacings[es_id]),
            )
            gt_efs.append(ef_gt.ef_percent)
            pr_efs.append(ef_pr.ef_percent)
            if classify_ef_esc2021(ef_pr.ef_percent) == classify_ef_esc2021(ef_gt.ef_percent):
                grade_ok += 1
        gt_a, pr_a = np.asarray(gt_efs), np.asarray(pr_efs)
        ef_eval[view] = {
            "n_patients": len(gt_efs),
            "ef_mae_percent": float(np.mean(np.abs(pr_a - gt_a))),
            "ef_bias_percent": float(np.mean(pr_a - gt_a)),
            "ef_pearson_r": float(np.corrcoef(gt_a, pr_a)[0, 1]),
            "esc2021_grade_acc": grade_ok / max(1, len(gt_efs)),
        }

    return {
        "weights": weights,
        "postprocess": postprocess,
        "num_cases": len(rows),
        "overall": {
            "lv_dice": summarize_values([r["lv_dice"] for r in rows]),
            "myo_dice": summarize_values([r["myo_dice"] for r in rows]),
            "la_dice": summarize_values([r["la_dice"] for r in rows]),
        },
        "by_view": {v: summarize_values([r["lv_dice"] for r in rows if r["view"] == v]) for v in ("4CH", "2CH")},
        "by_phase": {p: summarize_values([r["lv_dice"] for r in rows if r["phase"] == p]) for p in ("ED", "ES")},
        "by_view_phase": {
            f"{v}_{p}": summarize_values([r["lv_dice"] for r in rows if r["view"] == v and r["phase"] == p])
            for v in ("4CH", "2CH")
            for p in ("ED", "ES")
        },
        "ef_evaluation": ef_eval,
        "worst_cases": sorted(rows, key=lambda r: r["lv_dice"])[:10],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate Model 1 / Model 2 / Model 3 probability ensembles.")
    parser.add_argument("--m1-val", type=Path, default=DEFAULT_M1_VAL)
    parser.add_argument("--m2-val", type=Path, default=DEFAULT_M2_VAL)
    parser.add_argument("--m3-val", type=Path, default=DEFAULT_M3_VAL)
    parser.add_argument("--labels-dir", type=Path, default=RAW_DIR / "labelsTr")
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_DIR)
    args = parser.parse_args()

    available: List[Tuple[str, Path, set]] = []
    for tag, p in [("M1_Std", args.m1_val), ("M2_NoMir", args.m2_val), ("M3_CardiacOpt", args.m3_val)]:
        if p.exists():
            ids = {f.stem for f in p.glob("*.npz")}
            if ids:
                available.append((tag, p, ids))

    if len(available) < 2:
        print(f"[Error] Need at least 2 models with .npz files. Found: {[(t, len(i)) for t, _, i in available]}")
        return

    common = sorted(set.intersection(*(ids for _, _, ids in available)))
    val_dirs = [p for _, p, _ in available]
    names = [t for t, _, _ in available]
    print(f"Found {len(common)} common Fold 0 validation .npz files across {names}.")
    orient = detect_npz_orientation_transform(val_dirs[0])

    configs: List[Tuple[str, List[float]]] = []
    if len(available) == 2:
        configs = [
            (f"{names[0]} Only", [1.0, 0.0]),
            (f"{names[1]} Only", [0.0, 1.0]),
            (f"Ensemble 50:50 ({names[0]}+{names[1]})", [0.5, 0.5]),
            (f"Ensemble 60:40 ({names[0]}+{names[1]})", [0.6, 0.4]),
        ]
    else:
        configs = [
            ("M1 Only (Standard 250ep)", [1.0, 0.0, 0.0]),
            ("M2 Only (NoMirror 250ep)", [0.0, 1.0, 0.0]),
            ("M3 Only (CardiacOpt +-25deg)", [0.0, 0.0, 1.0]),
            ("Ensemble M1 + M3 (50:50)", [0.5, 0.0, 0.5]),
            ("Ensemble M1 + M2 + M3 (Equal)", [1 / 3, 1 / 3, 1 / 3]),
            ("Ensemble M1+M2+M3 (40:20:40)", [0.4, 0.2, 0.4]),
        ]

    results = {}
    print("\n| Setting | Overall LV | Median LV | 4CH | 2CH | ED | ES | 4CH EF MAE | 2CH EF MAE |")
    print("| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")
    for label, ws in configs:
        res = evaluate_multi_weights(common, val_dirs, ws, args.labels_dir, orient, postprocess=True)
        results[label] = res
        print(
            f"| {label} | **{res['overall']['lv_dice']['mean']:.4f}** | "
            f"{res['overall']['lv_dice']['median']:.4f} | "
            f"{res['by_view']['4CH']['mean']:.4f} | "
            f"{res['by_view']['2CH']['mean']:.4f} | "
            f"{res['by_phase']['ED']['mean']:.4f} | "
            f"{res['by_phase']['ES']['mean']:.4f} | "
            f"{res['ef_evaluation']['4CH']['ef_mae_percent']:.2f}%p | "
            f"{res['ef_evaluation']['2CH']['ef_mae_percent']:.2f}%p |"
        )

    args.output_dir.mkdir(parents=True, exist_ok=True)
    out_json = args.output_dir / "eval_ensemble_fold0.json"
    out_json.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nSaved full ensemble comparison -> {out_json}")


if __name__ == "__main__":
    main()
