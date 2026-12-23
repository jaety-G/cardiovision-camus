#!/usr/bin/env python3
"""3-Model Heterogeneous Soft-Voting Ensemble Evaluator (Fold 0 · 400 CAMUS val cases).

Combines:
  - Model 1 (M1): nnU-Net v2 ResEnc-M (2D, Standard 250ep)
  - Model 3 (M3): nnU-Net v2 ResEnc-M (2D, CardiacOpt 250ep)
  - Teammate (TM): Full-FOV ConvNeXt-Small U-Net + Anatomical MTL (448 Letterbox)

Automatically:
  1. Extracts & caches Teammate Softmax .npz probability maps for all 400 Fold 0 val images
     (takes ~25-40s on RTX 4060 GPU; skipped automatically if already cached).
  2. Verifies 1.000000 pixel orientation match for every model independently before blending.
  3. Evaluates BOTH Raw (postprocess=False, 0% tricks) and v2 Anatomical Post-Processing
     across single models and 2-/3-model ensembles, including Biplane Modified Simpson EF!

Usage (inside WSL with ~/venv_camus activated):
    source ~/venv_camus/bin/activate
    python /home/ayu/bootcamp/training/eval_team_ensemble.py
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import nibabel as nib
import numpy as np
from scipy import ndimage as ndi

_HERE = Path(__file__).resolve().parent
_ROOT = _HERE.parent
_WEB_DIR = _ROOT / "web"
_TM_DIR = _ROOT / "teammate_handoff"
for _p in (_HERE, _WEB_DIR, _TM_DIR):
    if _p.is_dir() and str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from eval_lv import parse_case_id, summarize_values
from lv_metrics import (
    classify_ef_esc2021,
    compute_biplane_ef,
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
SPLITS_PATH = Path(
    os.environ.get("nnUNet_preprocessed", "/home/ayu/bootcamp/nnUNet_data/nnUNet_preprocessed")
) / "Dataset001_CAMUS" / "splits_final.json"
OUTPUT_DIR = _ROOT / "eval_outputs"

DEFAULT_M1_VAL = RESULTS_ROOT / "nnUNetTrainer_250epochs__nnUNetResEncUNetMPlans__2d" / "fold_0" / "validation"
DEFAULT_M3_VAL = RESULTS_ROOT / "nnUNetTrainerNoMirroring_CardiacOpt__nnUNetResEncUNetMPlans__2d" / "fold_0" / "validation"
DEFAULT_TM_CKPT = _TM_DIR / "best_fullfov_mtl_fold0.pth"
DEFAULT_TM_PROBS = _TM_DIR / "val_probs_fold0"
DEFAULT_TM_REF_PREDS = _TM_DIR / "preds_fullfov_mtl"


def ensure_teammate_val_probs(
    val_cases: List[str],
    images_dir: Path,
    ckpt_path: Path,
    out_dir: Path,
    ref_preds_dir: Optional[Path] = None,
    device_str: Optional[str] = None,
    force: bool = False,
) -> None:
    """Run teammate Full-FOV ConvNeXt-S MTL inference on the 400 Fold 0 val cases and cache .npz probs."""
    out_dir.mkdir(parents=True, exist_ok=True)
    missing = [cid for cid in val_cases if force or not (out_dir / f"{cid}.npz").exists()]
    if not missing:
        print(f"[Teammate Cache] Found all {len(val_cases)} cached .npz files in {out_dir}")
        return

    print(f"[Teammate Inference] Running Full-FOV ConvNeXt-S MTL on {len(missing)}/{len(val_cases)} Fold 0 val cases...")
    from infer_fullfov_mtl import load_model, predict_nifti, save_native_nifti

    t0 = time.perf_counter()
    model, device = load_model(str(ckpt_path), device=device_str)
    print(f"  Loaded {ckpt_path.name} on {device}")

    checked_ref = False
    for idx, cid in enumerate(missing, 1):
        img_p = images_dir / f"{cid}_0000.nii.gz"
        if not img_p.exists():
            raise FileNotFoundError(f"Missing image: {img_p}")
        mask_nat, probs_nat, ref_sitk = predict_nifti(model, device, str(img_p), size=448)
        save_native_nifti(mask_nat, ref_sitk, out_dir / f"{cid}.nii.gz")
        np.savez_compressed(out_dir / f"{cid}.npz", probabilities=probs_nat.astype(np.float16))

        # Sanity-check reproduction against teammate's bundled preds_fullfov_mtl
        if not checked_ref and ref_preds_dir is not None and ref_preds_dir.exists():
            short_name = cid.replace("CAMUS_", "", 1) + ".nii.gz"
            ref_p = ref_preds_dir / short_name
            if ref_p.exists():
                import SimpleITK as sitk
                ref_mask = np.squeeze(sitk.GetArrayFromImage(sitk.ReadImage(str(ref_p)))).astype(np.uint8)
                d_repro = compute_dice(mask_nat == 1, ref_mask == 1)
                print(f"  [Reproduction Check] {cid} vs bundled teammate pred LV Dice = {d_repro:.6f}")
                checked_ref = True

        if idx % 100 == 0 or idx == len(missing):
            el = time.perf_counter() - t0
            print(f"  [{idx}/{len(missing)}] elapsed {el:.1f}s ({el / idx * 1000:.1f} ms/img)")


def _load_probs_chw(npz_path: Path) -> np.ndarray:
    with np.load(str(npz_path)) as z:
        key = "probabilities" if "probabilities" in z.files else z.files[0]
        arr = z[key].astype(np.float32)
    if arr.ndim == 4:
        arr = arr[:, 0, :, :]  # (C, 1, H, W) -> (C, H, W)
    return arr


def _apply_prob_transform(p_chw: np.ndarray, mode: str) -> np.ndarray:
    if mode == "flip_y":
        return p_chw[:, ::-1, :]
    if mode == "flip_x":
        return p_chw[:, :, ::-1]
    if mode == "flip_xy":
        return p_chw[:, ::-1, ::-1]
    if mode == "T":
        return np.transpose(p_chw, (0, 2, 1))
    if mode == "T_flip_y":
        return np.transpose(p_chw, (0, 2, 1))[:, ::-1, :]
    if mode == "T_flip_x":
        return np.transpose(p_chw, (0, 2, 1))[:, :, ::-1]
    if mode == "T_flip_xy":
        return np.transpose(p_chw, (0, 2, 1))[:, ::-1, ::-1]
    return p_chw


def detect_orientation_mode(val_dir: Path, sample_cid: str, labels_dir: Path, name: str) -> str:
    """Detect exact (C, H, W) -> display-GT (H, W) orientation transform with 1.000000 verification."""
    npz_p = val_dir / f"{sample_cid}.npz"
    nii_p = val_dir / f"{sample_cid}.nii.gz"
    gt_p = labels_dir / f"{sample_cid}.nii.gz"

    probs = _load_probs_chw(npz_p)
    # Reference target: saved .nii.gz in display space (exact 1.0 match expected) + GT sanity check
    ref_nii = nib.load(str(nii_p if nii_p.exists() else gt_p))
    ref_raw = np.rint(ref_nii.get_fdata()).astype(np.uint8)
    ref_2d = nifti_slice_to_display(ref_raw[..., 0] if ref_raw.ndim == 3 else ref_raw)

    gt_raw = np.rint(nib.load(str(gt_p)).get_fdata()).astype(np.uint8)
    gt_2d = nifti_slice_to_display(gt_raw[..., 0] if gt_raw.ndim == 3 else gt_raw)

    modes = ["id", "flip_y", "flip_x", "flip_xy", "T", "T_flip_y", "T_flip_x", "T_flip_xy"]
    best_mode, best_ref_d, best_gt_d = "id", -1.0, -1.0
    for m in modes:
        cand_p = _apply_prob_transform(probs, m)
        cand_seg = np.argmax(cand_p, axis=0)
        if cand_seg.shape != ref_2d.shape:
            continue
        d_ref = compute_dice(cand_seg == 1, ref_2d == 1)
        d_gt = compute_dice(cand_seg == 1, gt_2d == 1)
        if d_ref > best_ref_d:
            best_mode, best_ref_d, best_gt_d = m, d_ref, d_gt

    print(
        f"[Orientation Check] {name:<14}: mode='{best_mode:<9}' | "
        f"match vs own .nii.gz = {best_ref_d:.6f} | sample GT LV Dice = {best_gt_d:.4f}"
    )
    if best_ref_d < 0.999:
        raise RuntimeError(f"Orientation mismatch for {name}! best_ref_d={best_ref_d}")
    return best_mode


def preload_dataset(
    val_cases: List[str],
    model_dirs: Dict[str, Path],
    orient_modes: Dict[str, str],
    labels_dir: Path,
) -> Tuple[Dict[str, Dict[str, Any]], Dict[str, Dict[str, np.ndarray]]]:
    """Preload all 400 GT masks, spacings, and display-aligned float16 probability maps into RAM."""
    t0 = time.perf_counter()
    gt_cache: Dict[str, Dict[str, Any]] = {}
    prob_cache: Dict[str, Dict[str, np.ndarray]] = {m: {} for m in model_dirs}

    for cid in val_cases:
        gt_nii = nib.load(str(labels_dir / f"{cid}.nii.gz"))
        gt_raw = np.rint(gt_nii.get_fdata()).astype(np.uint8)
        gt_2d = nifti_slice_to_display(gt_raw[..., 0] if gt_raw.ndim == 3 else gt_raw)
        sp_yx = spacing_xy_to_yx(tuple(float(z) for z in gt_nii.header.get_zooms()[:2]))
        gt_m = compute_lv_frame_metrics(gt_2d, sp_yx)
        _, pid, view, phase = parse_case_id(cid)
        gt_cache[cid] = {
            "gt_2d": gt_2d,
            "sp_yx": sp_yx,
            "gt_metrics": gt_m,
            "pid": pid,
            "view": view,
            "phase": phase,
        }
        for mname, vdir in model_dirs.items():
            p = _load_probs_chw(vdir / f"{cid}.npz")
            p = _apply_prob_transform(p, orient_modes[mname])
            if p.shape[1:] != gt_2d.shape:
                raise ValueError(f"Shape mismatch {mname} {cid}: {p.shape} vs {gt_2d.shape}")
            prob_cache[mname][cid] = np.ascontiguousarray(p, dtype=np.float16)

    print(f"[Preload] Loaded {len(val_cases)} cases × {len(model_dirs)} models in {time.perf_counter() - t0:.1f}s")
    return gt_cache, prob_cache


def evaluate_combo(
    val_cases: List[str],
    gt_cache: Dict[str, Dict[str, Any]],
    prob_cache: Dict[str, Dict[str, np.ndarray]],
    weights: Dict[str, float],
    postprocess: bool,
) -> Dict[str, Any]:
    active = [(k, w) for k, w in weights.items() if w > 0.0]
    w_sum = sum(w for _, w in active)
    active = [(k, w / w_sum) for k, w in active]

    rows: List[Dict[str, Any]] = []
    by_pv_pred: Dict[Tuple[str, str], Dict[str, Any]] = {}
    by_pv_gt: Dict[Tuple[str, str], Dict[str, Any]] = {}
    multi_cc_count = 0

    for cid in val_cases:
        meta = gt_cache[cid]
        gt_2d = meta["gt_2d"]
        sp_yx = meta["sp_yx"]

        p_blend = None
        for mname, w in active:
            pm = prob_cache[mname][cid].astype(np.float32)
            p_blend = (w * pm) if p_blend is None else (p_blend + w * pm)

        seg_2d = np.argmax(p_blend, axis=0).astype(np.uint8)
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

        rows.append({
            "case_id": cid, "patient_id": pid, "view": view, "phase": phase,
            "lv_dice": lv_d, "myo_dice": myo_d, "la_dice": la_d,
        })

    # Worst 10% LV Dice (40 worst out of 400)
    lv_sorted = sorted(r["lv_dice"] for r in rows)
    k10 = max(1, len(lv_sorted) // 10)
    worst10_lv = float(np.mean(lv_sorted[:k10]))

    # Single-plane EF evaluation (4CH, 2CH)
    ef_eval: Dict[str, Any] = {}
    for view in ("4CH", "2CH"):
        gt_efs, pred_efs = [], []
        for (pid, v), pm_dict in sorted(by_pv_pred.items()):
            if v != view or "ED" not in pm_dict or "ES" not in pm_dict:
                continue
            gm_dict = by_pv_gt[(pid, v)]
            gt_efs.append(compute_ef(gm_dict["ED"], gm_dict["ES"]).ef_percent)
            pred_efs.append(compute_ef(pm_dict["ED"], pm_dict["ES"]).ef_percent)
        gt_a, pr_a = np.asarray(gt_efs), np.asarray(pred_efs)
        diffs = pr_a - gt_a
        r_val = float(np.corrcoef(gt_a, pr_a)[0, 1]) if gt_a.size >= 2 else float("nan")
        esc_acc = float(np.mean([classify_ef_esc2021(g) == classify_ef_esc2021(p) for g, p in zip(gt_a, pr_a)]))
        ef_eval[view] = {
            "n_patients": int(gt_a.size),
            "ef_mae_percent": float(np.mean(np.abs(diffs))),
            "ef_bias_percent": float(np.mean(diffs)),
            "ef_pearson_r": r_val,
            "esc2021_grade_acc": esc_acc,
        }

    # Biplane Modified Simpson (20-Disk) EF evaluation (100 patients)
    bp_gt_efs, bp_pr_efs = [], []
    pids = sorted({r["patient_id"] for r in rows})
    for pid in pids:
        p4, p2 = by_pv_pred.get((pid, "4CH"), {}), by_pv_pred.get((pid, "2CH"), {})
        g4, g2 = by_pv_gt.get((pid, "4CH"), {}), by_pv_gt.get((pid, "2CH"), {})
        if all(k in d for d in (p4, p2, g4, g2) for k in ("ED", "ES")):
            bp_gt_efs.append(compute_biplane_ef(g4["ED"], g4["ES"], g2["ED"], g2["ES"]).ef_percent)
            bp_pr_efs.append(compute_biplane_ef(p4["ED"], p4["ES"], p2["ED"], p2["ES"]).ef_percent)
    bg_a, bp_a = np.asarray(bp_gt_efs), np.asarray(bp_pr_efs)
    bp_diffs = bp_a - bg_a
    ef_eval["Biplane_Simpson"] = {
        "n_patients": int(bg_a.size),
        "ef_mae_percent": float(np.mean(np.abs(bp_diffs))),
        "ef_bias_percent": float(np.mean(bp_diffs)),
        "ef_pearson_r": float(np.corrcoef(bg_a, bp_a)[0, 1]) if bg_a.size >= 2 else float("nan"),
        "esc2021_grade_acc": float(np.mean([classify_ef_esc2021(g) == classify_ef_esc2021(p) for g, p in zip(bg_a, bp_a)])),
    }

    lv_s = summarize_values([r["lv_dice"] for r in rows])
    myo_s = summarize_values([r["myo_dice"] for r in rows])
    la_s = summarize_values([r["la_dice"] for r in rows])
    mean3 = (lv_s["mean"] + myo_s["mean"] + la_s["mean"]) / 3.0

    return {
        "weights": weights,
        "postprocess": postprocess,
        "num_cases": len(rows),
        "overall": {
            "lv_dice": lv_s,
            "myo_dice": myo_s,
            "la_dice": la_s,
            "mean3_dice": mean3,
            "worst10_lv_dice": worst10_lv,
            "multi_cc_count": multi_cc_count,
        },
        "by_view": {v: summarize_values([r["lv_dice"] for r in rows if r["view"] == v]) for v in ("4CH", "2CH")},
        "by_phase": {ph: summarize_values([r["lv_dice"] for r in rows if r["phase"] == ph]) for ph in ("ED", "ES")},
        "ef_evaluation": ef_eval,
        "worst5": sorted(rows, key=lambda r: r["lv_dice"])[:5],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate 3-model heterogeneous CAMUS Fold 0 ensemble.")
    parser.add_argument("--m1-val", type=Path, default=DEFAULT_M1_VAL)
    parser.add_argument("--m3-val", type=Path, default=DEFAULT_M3_VAL)
    parser.add_argument("--tm-ckpt", type=Path, default=DEFAULT_TM_CKPT)
    parser.add_argument("--tm-probs", type=Path, default=DEFAULT_TM_PROBS)
    parser.add_argument("--device", type=str, default=None)
    parser.add_argument("--force-tm-infer", action="store_true")
    args = parser.parse_args()

    splits = json.loads(SPLITS_PATH.read_text(encoding="utf-8"))
    val_cases: List[str] = sorted(splits[0]["val"])
    images_dir = RAW_DIR / "imagesTr"
    labels_dir = RAW_DIR / "labelsTr"

    # 1. Generate/cache Teammate Softmax .npz probabilities for Fold 0 val (400 cases)
    ensure_teammate_val_probs(
        val_cases=val_cases,
        images_dir=images_dir,
        ckpt_path=args.tm_ckpt,
        out_dir=args.tm_probs,
        ref_preds_dir=DEFAULT_TM_REF_PREDS,
        device_str=args.device,
        force=args.force_tm_infer,
    )

    model_dirs = {"M1": args.m1_val, "M3": args.m3_val, "TM": args.tm_probs}
    for k, d in model_dirs.items():
        n_npz = sum(1 for cid in val_cases if (d / f"{cid}.npz").exists())
        if n_npz != len(val_cases):
            raise FileNotFoundError(f"Model {k} missing .npz files in {d} ({n_npz}/{len(val_cases)})")

    # 2. Detect & verify orientation independently for every model
    orient_modes = {
        k: detect_orientation_mode(d, val_cases[0], labels_dir, k)
        for k, d in model_dirs.items()
    }

    # 3. Preload all 400 cases into RAM for fast multi-weight evaluation
    gt_cache, prob_cache = preload_dataset(val_cases, model_dirs, orient_modes, labels_dir)

    configs: List[Tuple[str, Dict[str, float]]] = [
        ("M1 Only (nnU-Net Standard)", {"M1": 1.0, "M3": 0.0, "TM": 0.0}),
        ("M3 Only (nnU-Net CardiacOpt)", {"M1": 0.0, "M3": 1.0, "TM": 0.0}),
        ("TM Only (ConvNeXt-S MTL)", {"M1": 0.0, "M3": 0.0, "TM": 1.0}),
        ("Ens M1 + M3 (50:50)", {"M1": 0.5, "M3": 0.5, "TM": 0.0}),
        ("Ens M1 + TM (50:50)", {"M1": 0.5, "M3": 0.0, "TM": 0.5}),
        ("Ens M3 + TM (50:50)", {"M1": 0.0, "M3": 0.5, "TM": 0.5}),
        ("Ens M1 + M3 + TM (33:33:34)", {"M1": 1.0, "M3": 1.0, "TM": 1.0}),
        ("Ens M1 + M3 + TM (25:25:50)", {"M1": 0.25, "M3": 0.25, "TM": 0.50}),
        ("Ens M1 + M3 + TM (30:20:50)", {"M1": 0.30, "M3": 0.20, "TM": 0.50}),
        ("Ens M1 + M3 + TM (35:25:40)", {"M1": 0.35, "M3": 0.25, "TM": 0.40}),
    ]

    all_results: Dict[str, Any] = {"raw_no_postprocess": {}, "v2_postprocess": {}}

    for pp_flag, bucket_key, title in [
        (False, "raw_no_postprocess", "A. 후처리 0% (Raw Soft-Voting, 공정 비교)"),
        (True, "v2_postprocess", "B. v2 해부학 포위율 후처리 적용"),
    ]:
        print(f"\n### {title}")
        print(
            "| Setting | LV Mean | LV Med | Mean3 | Worst10% | 4CH | 2CH | ED | ES | MultiCC | Biplane EF MAE (r) |"
        )
        print("| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")
        for label, wdict in configs:
            res = evaluate_combo(val_cases, gt_cache, prob_cache, wdict, postprocess=pp_flag)
            all_results[bucket_key][label] = res
            ov = res["overall"]
            bp = res["ef_evaluation"]["Biplane_Simpson"]
            print(
                f"| {label:<28} | **{ov['lv_dice']['mean']:.4f}** | {ov['lv_dice']['median']:.4f} | "
                f"{ov['mean3_dice']:.4f} | {ov['worst10_lv_dice']:.4f} | "
                f"{res['by_view']['4CH']['mean']:.4f} | {res['by_view']['2CH']['mean']:.4f} | "
                f"{res['by_phase']['ED']['mean']:.4f} | {res['by_phase']['ES']['mean']:.4f} | "
                f"{ov['multi_cc_count']:>2d}/400 | {bp['ef_mae_percent']:.2f}%p (r={bp['ef_pearson_r']:.3f}) |"
            )

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    out_json = OUTPUT_DIR / "eval_team_ensemble_fold0.json"
    out_json.write_text(json.dumps(all_results, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nSaved full 3-model ensemble benchmark -> {out_json}")


if __name__ == "__main__":
    main()
