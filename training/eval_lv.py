#!/usr/bin/env python3
"""Evaluate CAMUS Fold 0 LV segmentation performance (nnU-Net v2) and compare against baseline.

Usage (inside WSL with ~/venv_camus activated):
    # 1. After nnU-Net v2 Fold 0 training finishes:
    python eval_lv.py --save-worst-plots

    # 2. CPU-only GT geometry / EF sanity check (safe while training is running):
    python eval_lv.py --check-gt-ef

    # 3. Print comparison table after baseline U-Net finishes:
    python eval_lv.py --compare-only
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

_WEB_DIR = Path(__file__).resolve().parent.parent / "web"
if _WEB_DIR.is_dir() and str(_WEB_DIR) not in sys.path:
    sys.path.insert(0, str(_WEB_DIR))

from lv_metrics import (
    classify_ef_esc2021,
    compute_dice,
    compute_ef,
    compute_lv_frame_metrics,
    nifti_slice_to_display,
    postprocess_lv_segmentation,
    render_overlay_rgb,
    spacing_xy_to_yx,
)

DEFAULT_NNUNET_RESULTS = Path(
    os.environ.get("nnUNet_results", "/home/ayu/bootcamp/nnUNet_data/nnUNet_results")
)
DEFAULT_NNUNET_RAW = Path(
    os.environ.get("nnUNet_raw", "/home/ayu/bootcamp/nnUNet_data/nnUNet_raw")
)
DEFAULT_NNUNET_PREPROC = Path(
    os.environ.get(
        "nnUNet_preprocessed", "/home/ayu/bootcamp/nnUNet_data/nnUNet_preprocessed"
    )
)
DEFAULT_FOLD0_DIR = (
    DEFAULT_NNUNET_RESULTS
    / "Dataset001_CAMUS"
    / "nnUNetTrainer_250epochs__nnUNetResEncUNetMPlans__2d"
    / "fold_0"
)
DEFAULT_OUTPUT_DIR = Path("/home/ayu/bootcamp/eval_outputs")

CASE_PATTERN = re.compile(r"^(?:CAMUS_)?(patient\d+)_(2CH|4CH)_(ED|ES)$")


def parse_case_id(name: str) -> Tuple[str, str, str, str]:
    """Parse case filename or ID into (case_id, patient_id, view, phase)."""
    stem = Path(name).name
    for suffix in (".nii.gz", ".nii", "_0000"):
        if stem.endswith(suffix):
            stem = stem[: -len(suffix)]
    m = CASE_PATTERN.match(stem)
    if not m:
        return stem, "unknown", "unknown", "unknown"
    return stem, m.group(1), m.group(2), m.group(3)


def _get_metric_entry(metrics_dict: Dict[str, Any], label_id: int) -> Optional[Dict[str, Any]]:
    for key in (str(label_id), label_id, f"({label_id},)"):
        if key in metrics_dict:
            return metrics_dict[key]
    return None


def summarize_values(values: List[float]) -> Dict[str, float]:
    if not values:
        return {"count": 0, "mean": float("nan"), "std": float("nan"), "median": float("nan"), "min": float("nan"), "max": float("nan")}
    arr = np.asarray(values, dtype=np.float64)
    return {
        "count": int(arr.size),
        "mean": float(np.mean(arr)),
        "std": float(np.std(arr)),
        "median": float(np.median(arr)),
        "min": float(np.min(arr)),
        "max": float(np.max(arr)),
    }


def load_cases_from_summary(summary_path: Path) -> List[Dict[str, Any]]:
    data = json.loads(summary_path.read_text(encoding="utf-8"))
    per_case = data.get("metric_per_case", [])
    rows: List[Dict[str, Any]] = []
    for item in per_case:
        pred_file = item.get("prediction_file", "")
        ref_file = item.get("reference_file", "")
        case_id, pid, view, phase = parse_case_id(pred_file or ref_file)
        m = item.get("metrics", {})
        lv_m = _get_metric_entry(m, 1) or {}
        myo_m = _get_metric_entry(m, 2) or {}
        la_m = _get_metric_entry(m, 3) or {}
        rows.append(
            {
                "case_id": case_id,
                "patient_id": pid,
                "view": view,
                "phase": phase,
                "lv_dice": float(lv_m.get("Dice", float("nan"))),
                "myo_dice": float(myo_m.get("Dice", float("nan"))) if myo_m else float("nan"),
                "la_dice": float(la_m.get("Dice", float("nan"))) if la_m else float("nan"),
                "n_pred_lv": lv_m.get("n_pred"),
                "n_ref_lv": lv_m.get("n_ref"),
                "prediction_file": pred_file,
                "reference_file": ref_file,
            }
        )
    return rows


def recompute_cases_from_nifti(
    val_dir: Path, labels_dir: Path, apply_postprocess: bool = False
) -> List[Dict[str, Any]]:
    import nibabel as nib

    pred_files = sorted(val_dir.glob("*.nii.gz"))
    rows: List[Dict[str, Any]] = []
    for pf in pred_files:
        case_id, pid, view, phase = parse_case_id(pf.name)
        rf = labels_dir / pf.name
        if not rf.exists():
            continue
        pred_raw = np.rint(nib.load(str(pf)).get_fdata()).astype(np.uint8)
        gt_raw = np.rint(nib.load(str(rf)).get_fdata()).astype(np.uint8)
        pred_2d = nifti_slice_to_display(pred_raw[..., 0] if pred_raw.ndim == 3 else pred_raw)
        gt_2d = nifti_slice_to_display(gt_raw[..., 0] if gt_raw.ndim == 3 else gt_raw)
        if apply_postprocess:
            pred_2d = postprocess_lv_segmentation(pred_2d)
        rows.append(
            {
                "case_id": case_id,
                "patient_id": pid,
                "view": view,
                "phase": phase,
                "lv_dice": compute_dice(pred_2d == 1, gt_2d == 1),
                "myo_dice": compute_dice(pred_2d == 2, gt_2d == 2),
                "la_dice": compute_dice(pred_2d == 3, gt_2d == 3),
                "n_pred_lv": int(np.count_nonzero(pred_2d == 1)),
                "n_ref_lv": int(np.count_nonzero(gt_2d == 1)),
                "prediction_file": str(pf),
                "reference_file": str(rf),
            }
        )
    return rows


def inspect_lv_rv_shift(pred_path: Path, gt_path: Path) -> Dict[str, Any]:
    """Check centroid shift between predicted LV and GT LV to flag potential LV/RV confusion."""
    import nibabel as nib

    pred_arr = np.rint(nib.load(str(pred_path)).get_fdata()).astype(np.uint8)
    gt_arr = np.rint(nib.load(str(gt_path)).get_fdata()).astype(np.uint8)
    pred_2d = nifti_slice_to_display(pred_arr[..., 0] if pred_arr.ndim == 3 else pred_arr)
    gt_2d = nifti_slice_to_display(gt_arr[..., 0] if gt_arr.ndim == 3 else gt_arr)

    pred_lv = pred_2d == 1
    gt_lv = gt_2d == 1
    if not np.any(pred_lv) or not np.any(gt_lv):
        return {"dx_px": None, "dy_px": None, "suspected_lv_rv_swap": False}

    py, px = np.nonzero(pred_lv)
    gy, gx = np.nonzero(gt_lv)
    dx = float(np.mean(px) - np.mean(gx))
    dy = float(np.mean(py) - np.mean(gy))
    gt_width = float(np.max(gx) - np.min(gx)) + 1e-6
    # Large horizontal centroid shift (> 45% of GT LV width) strongly hints at RV confusion
    suspected = abs(dx) > 0.45 * gt_width
    return {"dx_px": round(dx, 1), "dy_px": round(dy, 1), "suspected_lv_rv_swap": suspected}


def save_worst_case_plots(
    worst_rows: List[Dict[str, Any]],
    images_dir: Path,
    labels_dir: Path,
    out_dir: Path,
) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import nibabel as nib

    out_dir.mkdir(parents=True, exist_ok=True)
    for rank, row in enumerate(worst_rows, start=1):
        cid = row["case_id"]
        img_path = images_dir / f"{cid}_0000.nii.gz"
        pred_path = Path(row["prediction_file"])
        gt_path = Path(row["reference_file"]) if row.get("reference_file") else (labels_dir / f"{cid}.nii.gz")
        if not (img_path.exists() and pred_path.exists() and gt_path.exists()):
            continue

        img_raw = nib.load(str(img_path)).get_fdata(dtype=np.float32)
        pred_raw = np.rint(nib.load(str(pred_path)).get_fdata()).astype(np.uint8)
        gt_raw = np.rint(nib.load(str(gt_path)).get_fdata()).astype(np.uint8)

        img_2d = nifti_slice_to_display(img_raw[..., 0] if img_raw.ndim == 3 else img_raw)
        pred_2d = nifti_slice_to_display(pred_raw[..., 0] if pred_raw.ndim == 3 else pred_raw)
        gt_2d = nifti_slice_to_display(gt_raw[..., 0] if gt_raw.ndim == 3 else gt_raw)

        gt_ov = render_overlay_rgb(img_2d, gt_2d, lv_only=False)
        pred_ov = render_overlay_rgb(img_2d, pred_2d, lv_only=False)

        fig, axes = plt.subplots(1, 3, figsize=(13, 4.5))
        axes[0].imshow(img_2d, cmap="gray")
        axes[0].set_title(f"Original: {cid}")
        axes[1].imshow(gt_ov)
        axes[1].set_title("Ground Truth (LV/MYO/LA)")
        axes[2].imshow(pred_ov)
        swap_tag = " [LV/RV shift!]" if row.get("suspected_lv_rv_swap") else ""
        axes[2].set_title(f"Pred (LV Dice={row['lv_dice']:.4f}){swap_tag}")
        for ax in axes:
            ax.axis("off")
        fig.tight_layout()
        fig.savefig(out_dir / f"rank{rank:02d}_{cid}_dice{row['lv_dice']:.3f}.png", dpi=150)
        plt.close(fig)


def evaluate_ef_pairs(
    rows: List[Dict[str, Any]],
    labels_dir: Path,
    val_dir: Optional[Path] = None,
    apply_postprocess: bool = False,
) -> Dict[str, Any]:
    """Compute GT EF (and Predicted EF vs GT EF if val_dir is provided) per (patient, view)."""
    import nibabel as nib

    by_pv: Dict[Tuple[str, str], Dict[str, Dict[str, Any]]] = {}
    for r in rows:
        key = (r["patient_id"], r["view"])
        by_pv.setdefault(key, {})[r["phase"]] = r

    results_by_view: Dict[str, Dict[str, Any]] = {}
    for view in ("4CH", "2CH"):
        gt_efs: List[float] = []
        pred_efs: List[float] = []
        grade_matches = 0
        la_interface_count = 0
        total_frames = 0

        for (pid, v), phases in sorted(by_pv.items()):
            if v != view or "ED" not in phases or "ES" not in phases:
                continue
            gt_ed_p = labels_dir / f"{phases['ED']['case_id']}.nii.gz"
            gt_es_p = labels_dir / f"{phases['ES']['case_id']}.nii.gz"
            if not (gt_ed_p.exists() and gt_es_p.exists()):
                continue

            gt_ed_nii = nib.load(str(gt_ed_p))
            gt_es_nii = nib.load(str(gt_es_p))
            sp_ed = spacing_xy_to_yx(gt_ed_nii.header.get_zooms()[:2])
            sp_es = spacing_xy_to_yx(gt_es_nii.header.get_zooms()[:2])

            gt_ed_arr = np.rint(gt_ed_nii.get_fdata()).astype(np.uint8)
            gt_es_arr = np.rint(gt_es_nii.get_fdata()).astype(np.uint8)
            gt_ed_2d = nifti_slice_to_display(gt_ed_arr[..., 0] if gt_ed_arr.ndim == 3 else gt_ed_arr)
            gt_es_2d = nifti_slice_to_display(gt_es_arr[..., 0] if gt_es_arr.ndim == 3 else gt_es_arr)

            m_gt_ed = compute_lv_frame_metrics(gt_ed_2d, sp_ed)
            m_gt_es = compute_lv_frame_metrics(gt_es_2d, sp_es)
            ef_gt = compute_ef(m_gt_ed, m_gt_es)
            gt_efs.append(ef_gt.ef_percent)
            total_frames += 2
            la_interface_count += int(m_gt_ed.base_method == "lv_la_interface") + int(
                m_gt_es.base_method == "lv_la_interface"
            )

            if val_dir is not None:
                pr_ed_p = val_dir / f"{phases['ED']['case_id']}.nii.gz"
                pr_es_p = val_dir / f"{phases['ES']['case_id']}.nii.gz"
                if pr_ed_p.exists() and pr_es_p.exists():
                    pr_ed_arr = np.rint(nib.load(str(pr_ed_p)).get_fdata()).astype(np.uint8)
                    pr_es_arr = np.rint(nib.load(str(pr_es_p)).get_fdata()).astype(np.uint8)
                    pr_ed_2d = nifti_slice_to_display(pr_ed_arr[..., 0] if pr_ed_arr.ndim == 3 else pr_ed_arr)
                    pr_es_2d = nifti_slice_to_display(pr_es_arr[..., 0] if pr_es_arr.ndim == 3 else pr_es_arr)
                    if apply_postprocess:
                        pr_ed_2d = postprocess_lv_segmentation(pr_ed_2d)
                        pr_es_2d = postprocess_lv_segmentation(pr_es_2d)

                    ef_pr = compute_ef(
                        compute_lv_frame_metrics(pr_ed_2d, sp_ed),
                        compute_lv_frame_metrics(pr_es_2d, sp_es),
                    )
                    pred_efs.append(ef_pr.ef_percent)
                    if classify_ef_esc2021(ef_pr.ef_percent) == classify_ef_esc2021(ef_gt.ef_percent):
                        grade_matches += 1

        view_stat: Dict[str, Any] = {
            "n_patients": len(gt_efs),
            "gt_ef_mean": float(np.mean(gt_efs)) if gt_efs else float("nan"),
            "gt_ef_std": float(np.std(gt_efs)) if gt_efs else float("nan"),
            "la_interface_rate": (la_interface_count / total_frames) if total_frames else 0.0,
        }
        if pred_efs and len(pred_efs) == len(gt_efs):
            gt_a = np.asarray(gt_efs)
            pr_a = np.asarray(pred_efs)
            mae = float(np.mean(np.abs(pr_a - gt_a)))
            bias = float(np.mean(pr_a - gt_a))
            corr = float(np.corrcoef(gt_a, pr_a)[0, 1]) if len(gt_a) > 1 else float("nan")
            view_stat.update(
                {
                    "pred_ef_mean": float(np.mean(pr_a)),
                    "ef_mae_percent": mae,
                    "ef_bias_percent": bias,
                    "ef_pearson_r": corr,
                    "esc2021_grade_acc": grade_matches / len(gt_efs),
                }
            )
        results_by_view[view] = view_stat
    return results_by_view


def print_comparison_table(nnunet_json: Path, baseline_json: Path) -> None:
    if not (nnunet_json.exists() and baseline_json.exists()):
        print(
            f"[Info] Comparison table requires both:\n  - {nnunet_json}\n  - {baseline_json}"
        )
        return

    nn = json.loads(nnunet_json.read_text(encoding="utf-8"))
    bl = json.loads(baseline_json.read_text(encoding="utf-8"))

    def _fmt(d: Dict[str, Any], *keys: str, pct: bool = False) -> str:
        cur: Any = d
        for k in keys:
            if not isinstance(cur, dict) or k not in cur:
                return "N/A"
            cur = cur[k]
        if cur is None or (isinstance(cur, float) and np.isnan(cur)):
            return "N/A"
        return f"{cur * 100:.2f}%" if pct else f"{cur:.4f}"

    print("\n================ Model Comparison (Fold 0, n=400) ================")
    print("| Metric | nnU-Net v2 (ResEnc-M, 2D) | Baseline smp.Unet (ResNet34) |")
    print("| :--- | :---: | :---: |")
    print(
        f"| Overall LV Dice (Mean) | {_fmt(nn, 'overall', 'lv_dice', 'mean')} | {_fmt(bl, 'overall', 'lv_dice', 'mean')} |"
    )
    print(
        f"| Overall LV Dice (Median) | {_fmt(nn, 'overall', 'lv_dice', 'median')} | {_fmt(bl, 'overall', 'lv_dice', 'median')} |"
    )
    print(
        f"| 4CH LV Dice (Mean) | {_fmt(nn, 'by_view', '4CH', 'mean')} | {_fmt(bl, 'by_view', '4CH', 'mean')} |"
    )
    print(
        f"| 2CH LV Dice (Mean) | {_fmt(nn, 'by_view', '2CH', 'mean')} | {_fmt(bl, 'by_view', '2CH', 'mean')} |"
    )
    print(
        f"| ED LV Dice (Mean) | {_fmt(nn, 'by_phase', 'ED', 'mean')} | {_fmt(bl, 'by_phase', 'ED', 'mean')} |"
    )
    print(
        f"| ES LV Dice (Mean) | {_fmt(nn, 'by_phase', 'ES', 'mean')} | {_fmt(bl, 'by_phase', 'ES', 'mean')} |"
    )
    if "inference_ms_per_image" in bl or "inference_ms_per_image" in nn:
        nn_ms = nn.get("inference_ms_per_image", "N/A")
        bl_ms = bl.get("inference_ms_per_image", "N/A")
        nn_s = f"{nn_ms:.1f} ms" if isinstance(nn_ms, (int, float)) else str(nn_ms)
        bl_s = f"{bl_ms:.1f} ms" if isinstance(bl_ms, (int, float)) else str(bl_ms)
        print(f"| Inference Time / Image | {nn_s} | {bl_s} |")
    print("==================================================================\n")


def run_check_gt_ef(splits_path: Path, labels_dir: Path) -> None:
    splits = json.loads(splits_path.read_text(encoding="utf-8"))
    val_ids = splits[0]["val"]
    rows = []
    for cid in val_ids:
        _, pid, view, phase = parse_case_id(cid)
        rows.append({"case_id": cid, "patient_id": pid, "view": view, "phase": phase})

    ef_stats = evaluate_ef_pairs(rows, labels_dir=labels_dir, val_dir=None)
    print("=== CPU-Only GT EF Sanity Check (Fold 0 Validation, n=100 patients) ===")
    for view, st in ef_stats.items():
        print(
            f"  {view}: n={st['n_patients']} patients | "
            f"GT EF = {st['gt_ef_mean']:.2f}% ± {st['gt_ef_std']:.2f}% | "
            f"LV-LA interface hit rate = {st['la_interface_rate']*100:.1f}%"
        )


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate CAMUS Fold 0 LV segmentation results.")
    parser.add_argument("--fold-dir", type=Path, default=DEFAULT_FOLD0_DIR)
    parser.add_argument("--raw-dir", type=Path, default=DEFAULT_NNUNET_RAW / "Dataset001_CAMUS")
    parser.add_argument("--splits-file", type=Path, default=DEFAULT_NNUNET_PREPROC / "Dataset001_CAMUS" / "splits_final.json")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--top-k", type=int, default=10, help="Number of worst LV Dice cases to inspect.")
    parser.add_argument("--recompute", action="store_true", help="Recompute Dice from validation/*.nii.gz instead of summary.json.")
    parser.add_argument("--postprocess", action="store_true", help="Apply anatomical 3-class LV post-processing and evaluate cleaned predictions.")
    parser.add_argument("--save-worst-plots", action="store_true", help="Save GT vs Pred overlay PNGs for worst cases.")
    parser.add_argument("--check-gt-ef", action="store_true", help="CPU-only GT EF geometry verification on Fold 0 val set.")
    parser.add_argument("--compare-only", action="store_true", help="Only print nnU-Net vs Baseline comparison table.")
    args = parser.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    nnunet_json = args.output_dir / "eval_nnunet_fold0.json"
    baseline_json = args.output_dir / "eval_baseline_fold0.json"

    if args.compare_only:
        print_comparison_table(nnunet_json, baseline_json)
        return

    labels_dir = args.raw_dir / "labelsTr"
    images_dir = args.raw_dir / "imagesTr"

    if args.check_gt_ef:
        run_check_gt_ef(args.splits_file, labels_dir)
        return

    val_dir = args.fold_dir / "validation"
    summary_path = val_dir / "summary.json"

    if args.postprocess and val_dir.exists() and any(val_dir.glob("*.nii.gz")):
        rows = recompute_cases_from_nifti(val_dir, labels_dir, apply_postprocess=True)
        source_used = f"{val_dir} (+ anatomical 3-class postprocess)"
    elif not args.recompute and summary_path.exists():
        rows = load_cases_from_summary(summary_path)
        source_used = str(summary_path)
    elif val_dir.exists() and any(val_dir.glob("*.nii.gz")):
        rows = recompute_cases_from_nifti(val_dir, labels_dir, apply_postprocess=False)
        source_used = str(val_dir)
    else:
        print(f"[Waiting] Validation results not found yet at: {summary_path}")
        print("  -> Fold 0 학습 완료 후 자동으로 생성됩니다. 학습 중에는 `--check-gt-ef`로 GT EF 검증만 실행할 수 있습니다.")
        return

    overall_lv = summarize_values([r["lv_dice"] for r in rows if not np.isnan(r["lv_dice"])])
    overall_myo = summarize_values([r["myo_dice"] for r in rows if not np.isnan(r["myo_dice"])])
    overall_la = summarize_values([r["la_dice"] for r in rows if not np.isnan(r["la_dice"])])

    by_view = {
        v: summarize_values([r["lv_dice"] for r in rows if r["view"] == v])
        for v in ("4CH", "2CH")
    }
    by_phase = {
        p: summarize_values([r["lv_dice"] for r in rows if r["phase"] == p])
        for p in ("ED", "ES")
    }
    by_view_phase = {
        f"{v}_{p}": summarize_values(
            [r["lv_dice"] for r in rows if r["view"] == v and r["phase"] == p]
        )
        for v in ("4CH", "2CH")
        for p in ("ED", "ES")
    }

    # Inspect worst-K cases for potential LV/RV confusion
    worst_rows = sorted(rows, key=lambda r: r["lv_dice"])[: args.top_k]
    for r in worst_rows:
        pred_p = Path(r["prediction_file"]) if r.get("prediction_file") else (val_dir / f"{r['case_id']}.nii.gz")
        gt_p = Path(r["reference_file"]) if r.get("reference_file") else (labels_dir / f"{r['case_id']}.nii.gz")
        if pred_p.exists() and gt_p.exists():
            r.update(inspect_lv_rv_shift(pred_p, gt_p))

    if args.save_worst_plots:
        save_worst_case_plots(
            worst_rows,
            images_dir=images_dir,
            labels_dir=labels_dir,
            out_dir=args.output_dir / "worst_cases_nnunet",
        )

    # Evaluate predicted vs GT EF if prediction NIfTI files exist
    ef_eval: Dict[str, Any] = {}
    if val_dir.exists() and any(val_dir.glob("*.nii.gz")):
        ef_eval = evaluate_ef_pairs(rows, labels_dir=labels_dir, val_dir=val_dir, apply_postprocess=args.postprocess)

    report = {
        "model": "nnU-Net v2 (ResEnc-M, 2D, Fold 0)",
        "source": source_used,
        "num_cases": len(rows),
        "overall": {
            "lv_dice": overall_lv,
            "myo_dice": overall_myo,
            "la_dice": overall_la,
        },
        "by_view": by_view,
        "by_phase": by_phase,
        "by_view_phase": by_view_phase,
        "ef_evaluation": ef_eval,
        "worst_cases": worst_rows,
    }
    nnunet_json.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")

    # Console summary
    print(f"\n=== nnU-Net v2 Fold 0 Evaluation ({len(rows)} cases) ===")
    print(f"Source: {source_used}\n")
    print(
        f"Overall LV  (1) Dice : {overall_lv['mean']:.4f} ± {overall_lv['std']:.4f} "
        f"(median={overall_lv['median']:.4f}, min={overall_lv['min']:.4f}, max={overall_lv['max']:.4f})"
    )
    print(f"Overall MYO (2) Dice : {overall_myo['mean']:.4f} ± {overall_myo['std']:.4f}")
    print(f"Overall LA  (3) Dice : {overall_la['mean']:.4f} ± {overall_la['std']:.4f}\n")

    print("[4CH vs 2CH LV Dice]")
    for v, st in by_view.items():
        print(f"  {v:3s} (n={st['count']:3d}): {st['mean']:.4f} ± {st['std']:.4f} (median={st['median']:.4f})")

    print("\n[ED vs ES LV Dice]")
    for p, st in by_phase.items():
        print(f"  {p:3s} (n={st['count']:3d}): {st['mean']:.4f} ± {st['std']:.4f} (median={st['median']:.4f})")

    print("\n[View x Phase LV Dice]")
    for vp, st in by_view_phase.items():
        print(f"  {vp:6s} (n={st['count']:3d}): {st['mean']:.4f} ± {st['std']:.4f} (median={st['median']:.4f})")

    if ef_eval:
        print("\n[EF Evaluation (Predicted vs GT, Area-Length Method)]")
        for v, st in ef_eval.items():
            if "ef_mae_percent" in st:
                print(
                    f"  {v}: n={st['n_patients']} | GT={st['gt_ef_mean']:.1f}%, Pred={st['pred_ef_mean']:.1f}% | "
                    f"MAE={st['ef_mae_percent']:.2f}%, Bias={st['ef_bias_percent']:+.2f}%, "
                    f"r={st['ef_pearson_r']:.3f}, ESC Grade Acc={st['esc2021_grade_acc']*100:.1f}%"
                )

    print(f"\n[Worst {len(worst_rows)} LV Cases (LV/RV Confusion Check)]")
    for idx, r in enumerate(worst_rows, start=1):
        shift = (
            f"dx={r.get('dx_px')}px, dy={r.get('dy_px')}px"
            if r.get("dx_px") is not None
            else "N/A"
        )
        flag = " <-- SUSPECTED LV/RV CONFUSION" if r.get("suspected_lv_rv_swap") else ""
        print(
            f"  {idx:2d}. {r['case_id']:26s} | LV Dice={r['lv_dice']:.4f} | "
            f"pred={r.get('n_pred_lv')} vs gt={r.get('n_ref_lv')} | {shift}{flag}"
        )

    print(f"\nSaved detailed report -> {nnunet_json}")
    if args.save_worst_plots:
        print(f"Saved worst-case overlay PNGs -> {args.output_dir / 'worst_cases_nnunet'}")

    if baseline_json.exists():
        print_comparison_table(nnunet_json, baseline_json)


if __name__ == "__main__":
    main()
