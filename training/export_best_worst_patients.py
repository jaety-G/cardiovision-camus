"""Export Best-3 and Worst-3 Fold-0 Validation Patients from Official Champion Ensemble.

Uses the confirmed Official Champion:
    4-Model Clean GeoMean: M1 (30%) + TM_TTA (15%) + S2_TTA (25%) + C25D_TTA (30%) + v2 PP
    (Fold 0, N=400 cases / 100 patients, 0% leakage, Mean LV Dice = 0.9471)

Generates crisp high-res Pred-vs-GT contour overlay figures:
    - 6 individual patient 2x2 sheets: best1..3, worst1..3
    - 2 combined 3x4 overview grids : best3_summary.png, worst3_summary.png
    - summary.json with exact per-patient & per-frame metrics

Run inside WSL (~45s CPU):
    source ~/venv_camus/bin/activate && python /home/ayu/bootcamp/training/export_best_worst_patients.py
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

_TRAIN_DIR = Path(__file__).resolve().parent
_ROOT = _TRAIN_DIR.parent
_WEB_DIR = _ROOT / "web"
for _p in (str(_TRAIN_DIR), str(_WEB_DIR), str(_ROOT / "teammate_handoff")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np

from eval_team_ensemble import (
    DEFAULT_M1_VAL,
    OUTPUT_DIR,
    RAW_DIR,
    SPLITS_PATH,
    detect_orientation_mode,
    parse_case_id,
)
from eval_step1_tta_calib import (
    DEFAULT_TM_TTA_PROBS,
    preload_dataset,
)
from lv_metrics import (
    compute_biplane_ef,
    compute_dice,
    compute_lv_frame_metrics,
    render_pred_vs_gt_contour_rgb,
)
from train_stage2_roi import (
    DEFAULT_OUT_DIR as STAGE2_OUT_DIR,
    DEFAULT_S2_TTA_DIR,
    load_display_nifti,
)
from train_cine25d_roi import (
    CAMUS_NIFTI_DIR,
    DEFAULT_C25D_TTA_DIR,
)
from eval_final_5model_analysis import (
    build_roi_valid_masks,
    fuse_case_seg,
    load_quality_map,
)

CHAMPION_WEIGHTS: Dict[str, float] = {
    "M1": 0.30,
    "TM_TTA": 0.15,
    "S2_TTA": 0.25,
    "C25D_TTA": 0.30,
}

OUT_DIR = OUTPUT_DIR / "best_worst_champion"
FRAME_ORDER = ["4CH_ED", "4CH_ES", "2CH_ED", "2CH_ES"]


def render_patient_2x2(
    rank_label: str,
    pid: str,
    rec: Dict[str, Any],
    frames_data: Dict[str, Dict[str, Any]],
    out_path: Path,
    accent_color: str,
) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(10.6, 9.6), dpi=170, facecolor="#0b1120")
    axes_flat = axes.ravel()

    for ax, key in zip(axes_flat, FRAME_ORDER):
        fd = frames_data[key]
        ov = render_pred_vs_gt_contour_rgb(
            fd["img"], fd["pred"], fd["gt"], contour_width=2, highlight_diff=True
        )
        ax.set_facecolor("#0b1120")
        ax.imshow(ov)
        ax.axis("off")
        view, phase = key.split("_")
        ax.set_title(
            f"{view} {phase}  |  LV Dice {fd['lv_dice']:.4f}  |  Quality: {fd['quality']}",
            color="#f8fafc",
            fontsize=10.5,
            fontweight="bold",
            pad=7,
        )

    ef_p = rec["pred_ef"]
    ef_g = rec["gt_ef"]
    title = (
        f"{rank_label}  —  {pid}  |  4-Frame Mean LV Dice: {rec['mean_lv_dice']:.4f}\n"
        f"Biplane Simpson EF: Pred {ef_p:.1f}% vs GT {ef_g:.1f}% (Diff {ef_p - ef_g:+.1f}%p)  "
        f"|  4CH Q: {rec['q_4ch']} · 2CH Q: {rec['q_2ch']}"
    )
    fig.suptitle(title, color=accent_color, fontsize=11.5, fontweight="bold", y=0.985)

    handles = [
        Line2D([0], [0], color="#ff4747", lw=2.8, label="AI Pred (Champion 4M GeoMean)"),
        Line2D([0], [0], color="#26f273", lw=2.8, label="Doctor GT"),
        Line2D([0], [0], color="#ffeb40", lw=2.8, label="Exact Contour Overlap"),
    ]
    fig.legend(
        handles=handles,
        loc="lower center",
        ncol=3,
        frameon=True,
        facecolor="#0f172a",
        edgecolor="#334155",
        labelcolor="#f1f5f9",
        fontsize=9.5,
        bbox_to_anchor=(0.5, 0.008),
    )
    fig.tight_layout(rect=[0.01, 0.045, 0.99, 0.92])
    fig.savefig(str(out_path), dpi=170, facecolor="#0b1120")
    plt.close(fig)


def render_group_3x4(
    group_title: str,
    patients: List[Tuple[str, Dict[str, Any], Dict[str, Dict[str, Any]]]],
    out_path: Path,
    accent_color: str,
) -> None:
    fig, axes = plt.subplots(3, 4, figsize=(16.5, 11.4), dpi=165, facecolor="#0b1120")

    for row_i, (rank_tag, rec, fdata) in enumerate(patients):
        pid = rec["patient_id"]
        for col_i, key in enumerate(FRAME_ORDER):
            ax = axes[row_i, col_i]
            fd = fdata[key]
            ov = render_pred_vs_gt_contour_rgb(
                fd["img"], fd["pred"], fd["gt"], contour_width=2, highlight_diff=True
            )
            ax.set_facecolor("#0b1120")
            ax.imshow(ov)
            ax.axis("off")
            view, phase = key.split("_")
            if col_i == 0:
                ax.set_title(
                    f"{rank_tag} {pid} (Mean {rec['mean_lv_dice']:.4f})\n"
                    f"{view} {phase} · Dice {fd['lv_dice']:.4f} · {fd['quality']}",
                    color="#f8fafc",
                    fontsize=9.2,
                    fontweight="bold",
                    pad=5,
                )
            elif col_i == 1:
                ax.set_title(
                    f"EF Pred {rec['pred_ef']:.1f}% vs GT {rec['gt_ef']:.1f}%\n"
                    f"{view} {phase} · Dice {fd['lv_dice']:.4f} · {fd['quality']}",
                    color="#cbd5e1",
                    fontsize=9.2,
                    fontweight="bold",
                    pad=5,
                )
            else:
                ax.set_title(
                    f"\n{view} {phase} · Dice {fd['lv_dice']:.4f} · {fd['quality']}",
                    color="#cbd5e1",
                    fontsize=9.2,
                    fontweight="bold",
                    pad=5,
                )

    fig.suptitle(group_title, color=accent_color, fontsize=13.5, fontweight="bold", y=0.985)
    handles = [
        Line2D([0], [0], color="#ff4747", lw=2.8, label="AI Pred (4M GeoMean Champion)"),
        Line2D([0], [0], color="#26f273", lw=2.8, label="Doctor GT"),
        Line2D([0], [0], color="#ffeb40", lw=2.8, label="Exact Contour Overlap"),
    ]
    fig.legend(
        handles=handles,
        loc="lower center",
        ncol=3,
        frameon=True,
        facecolor="#0f172a",
        edgecolor="#334155",
        labelcolor="#f1f5f9",
        fontsize=10.0,
        bbox_to_anchor=(0.5, 0.008),
    )
    fig.tight_layout(rect=[0.005, 0.04, 0.995, 0.945])
    fig.savefig(str(out_path), dpi=165, facecolor="#0b1120")
    plt.close(fig)


def main() -> None:
    t0 = time.perf_counter()
    splits = json.loads(SPLITS_PATH.read_text(encoding="utf-8"))
    val_cases: List[str] = sorted(splits[0]["val"])
    images_dir = RAW_DIR / "imagesTr"
    labels_dir = RAW_DIR / "labelsTr"

    model_dirs = {
        "M1": DEFAULT_M1_VAL,
        "TM_TTA": DEFAULT_TM_TTA_PROBS,
        "S2_TTA": DEFAULT_S2_TTA_DIR,
        "C25D_TTA": DEFAULT_C25D_TTA_DIR,
    }
    orient_modes = {k: detect_orientation_mode(d, val_cases[0], labels_dir, k) for k, d in model_dirs.items()}
    gt_cache, prob_cache = preload_dataset(val_cases, model_dirs, orient_modes, labels_dir)
    quality_map = load_quality_map(val_cases, CAMUS_NIFTI_DIR)

    with np.load(str(STAGE2_OUT_DIR / "stage1_val_fg_cache.npz")) as zf:
        stage1_val_fg = {cid: zf[cid].astype(bool) for cid in val_cases}
    roi_valid_masks = build_roi_valid_masks(val_cases, stage1_val_fg)

    # Compute Champion 4-Model GeoMean predictions for all 400 Fold-0 val cases
    by_pid: Dict[str, Dict[str, Any]] = {}
    for cid in val_cases:
        _, pid, view, phase = parse_case_id(cid)
        key = f"{view}_{phase}"
        seg = fuse_case_seg(cid, prob_cache, roi_valid_masks, CHAMPION_WEIGHTS, fusion_mode="geomean", postprocess=True)
        meta = gt_cache[cid]
        gt_2d = meta["gt_2d"]
        sp_yx = meta["sp_yx"]
        lv_d = compute_dice(seg == 1, gt_2d == 1)
        myo_d = compute_dice(seg == 2, gt_2d == 2)
        la_d = compute_dice(seg == 3, gt_2d == 3)
        by_pid.setdefault(pid, {})[key] = {
            "cid": cid,
            "pred": seg,
            "gt": gt_2d,
            "lv_dice": lv_d,
            "myo_dice": myo_d,
            "la_dice": la_d,
            "pred_m": compute_lv_frame_metrics(seg, sp_yx),
            "gt_m": meta["gt_metrics"],
            "quality": quality_map.get(cid, "Unknown"),
        }

    # Rank all 100 patients by 4-frame mean LV Dice
    patient_records: List[Dict[str, Any]] = []
    for pid, fdict in sorted(by_pid.items()):
        if not all(k in fdict for k in FRAME_ORDER):
            continue
        mean_lv = float(np.mean([fdict[k]["lv_dice"] for k in FRAME_ORDER]))
        mean_m3 = float(np.mean([(fdict[k]["lv_dice"] + fdict[k]["myo_dice"] + fdict[k]["la_dice"]) / 3.0 for k in FRAME_ORDER]))
        pred_ef = compute_biplane_ef(
            fdict["4CH_ED"]["pred_m"], fdict["4CH_ES"]["pred_m"],
            fdict["2CH_ED"]["pred_m"], fdict["2CH_ES"]["pred_m"],
        ).ef_percent
        gt_ef = compute_biplane_ef(
            fdict["4CH_ED"]["gt_m"], fdict["4CH_ES"]["gt_m"],
            fdict["2CH_ED"]["gt_m"], fdict["2CH_ES"]["gt_m"],
        ).ef_percent
        patient_records.append({
            "patient_id": pid,
            "mean_lv_dice": mean_lv,
            "mean3_dice": mean_m3,
            "pred_ef": float(pred_ef),
            "gt_ef": float(gt_ef),
            "ef_diff": float(pred_ef - gt_ef),
            "q_4ch": fdict["4CH_ED"]["quality"],
            "q_2ch": fdict["2CH_ED"]["quality"],
            "frames": {
                k: {
                    "lv_dice": float(fdict[k]["lv_dice"]),
                    "myo_dice": float(fdict[k]["myo_dice"]),
                    "la_dice": float(fdict[k]["la_dice"]),
                    "quality": fdict[k]["quality"],
                }
                for k in FRAME_ORDER
            },
        })

    patient_records.sort(key=lambda r: r["mean_lv_dice"], reverse=True)
    best3 = patient_records[:3]
    worst3 = list(reversed(patient_records[-3:]))  # worst #1 first

    OUT_DIR.mkdir(parents=True, exist_ok=True)

    def _load_imgs_for_pid(pid: str) -> Dict[str, Dict[str, Any]]:
        out = {}
        for k in FRAME_ORDER:
            item = dict(by_pid[pid][k])
            item["img"] = load_display_nifti(images_dir / f"CAMUS_{pid}_{k}_0000.nii.gz", is_mask=False)
            out[k] = item
        return out

    best_pack = []
    print("\n=== BEST 3 PATIENTS (Fold 0 Champion 4M GeoMean) ===")
    for i, rec in enumerate(best3, start=1):
        pid = rec["patient_id"]
        fdata = _load_imgs_for_pid(pid)
        out_p = OUT_DIR / f"best{i}_{pid}.png"
        render_patient_2x2(f"BEST #{i}", pid, rec, fdata, out_p, accent_color="#4ade80")
        rec["png_path"] = str(out_p)
        best_pack.append((f"BEST #{i}", rec, fdata))
        print(
            f"  BEST #{i}: {pid} | Mean LV={rec['mean_lv_dice']:.4f} | "
            f"4CH_ED={rec['frames']['4CH_ED']['lv_dice']:.4f}, 4CH_ES={rec['frames']['4CH_ES']['lv_dice']:.4f}, "
            f"2CH_ED={rec['frames']['2CH_ED']['lv_dice']:.4f}, 2CH_ES={rec['frames']['2CH_ES']['lv_dice']:.4f} | "
            f"EF Pred={rec['pred_ef']:.1f}% vs GT={rec['gt_ef']:.1f}% | Q={rec['q_4ch']}/{rec['q_2ch']}"
        )

    worst_pack = []
    print("\n=== WORST 3 PATIENTS (Fold 0 Champion 4M GeoMean) ===")
    for i, rec in enumerate(worst3, start=1):
        pid = rec["patient_id"]
        fdata = _load_imgs_for_pid(pid)
        out_p = OUT_DIR / f"worst{i}_{pid}.png"
        render_patient_2x2(f"WORST #{i}", pid, rec, fdata, out_p, accent_color="#fb923c")
        rec["png_path"] = str(out_p)
        worst_pack.append((f"WORST #{i}", rec, fdata))
        print(
            f"  WORST #{i}: {pid} | Mean LV={rec['mean_lv_dice']:.4f} | "
            f"4CH_ED={rec['frames']['4CH_ED']['lv_dice']:.4f}, 4CH_ES={rec['frames']['4CH_ES']['lv_dice']:.4f}, "
            f"2CH_ED={rec['frames']['2CH_ED']['lv_dice']:.4f}, 2CH_ES={rec['frames']['2CH_ES']['lv_dice']:.4f} | "
            f"EF Pred={rec['pred_ef']:.1f}% vs GT={rec['gt_ef']:.1f}% | Q={rec['q_4ch']}/{rec['q_2ch']}"
        )

    best_grid_path = OUT_DIR / "best3_summary.png"
    worst_grid_path = OUT_DIR / "worst3_summary.png"
    render_group_3x4(
        "CardioVision Champion (4M GeoMean · LV 0.9471) — TOP 3 BEST PATIENTS (Fold 0 Val)",
        best_pack,
        best_grid_path,
        accent_color="#4ade80",
    )
    render_group_3x4(
        "CardioVision Champion (4M GeoMean · LV 0.9471) — BOTTOM 3 WORST PATIENTS (Fold 0 Val)",
        worst_pack,
        worst_grid_path,
        accent_color="#fb923c",
    )

    summary = {
        "champion": "4M Clean GeoMean (M1:30, TM:15, S2:25, C25D:30) + v2 PP",
        "overall_mean_lv": float(np.mean([r["mean_lv_dice"] for r in patient_records])),
        "best3_grid": str(best_grid_path),
        "worst3_grid": str(worst_grid_path),
        "best3": best3,
        "worst3": worst3,
    }
    (OUT_DIR / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nDone in {time.perf_counter() - t0:.1f}s -> Saved all figures to {OUT_DIR}")


if __name__ == "__main__":
    main()
