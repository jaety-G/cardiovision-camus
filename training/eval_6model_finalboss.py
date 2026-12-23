#!/usr/bin/env python3
"""Final-Boss 6-Model Benchmark: Does 7-Ch 2.5D nnU-Net v2 Break 0.9500 LV Dice?

Evaluates the newly trained 7-Channel 2.5D nnU-Net v2 ResEnc-M (`NN25D`, Dataset002)
solo AND fused with our existing official Fold-0 models (`M1`, `TM_TTA`, `S2_TTA`, `C25D_TTA`)
using strict Patient-Level 5-Subfold Nested OOF CV (0% leakage, low-RAM float16 mode).

Never touches or overwrites any presentation benchmark file.
Saves result -> /home/ayu/bootcamp/eval_outputs/eval_6model_finalboss_fold0.json
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

os.environ.setdefault("nnUNet_results", "/home/ayu/bootcamp/nnUNet_data/nnUNet_results")

_TRAIN_DIR = Path(__file__).resolve().parent
_ROOT = _TRAIN_DIR.parent
_WEB_DIR = _ROOT / "web"
for _p in (str(_TRAIN_DIR), str(_WEB_DIR), str(_ROOT / "teammate_handoff")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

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
from lv_metrics import compute_dice, postprocess_lv_segmentation
from train_stage2_roi import (
    DEFAULT_OUT_DIR as STAGE2_OUT_DIR,
    DEFAULT_S2_TTA_DIR,
)
from train_cine25d_roi import (
    CAMUS_NIFTI_DIR,
    DEFAULT_C25D_TTA_DIR,
)
from eval_final_5model_analysis import (
    build_roi_valid_masks,
    evaluate_full_metrics,
    fuse_case_seg,
    load_quality_map,
)

DEFAULT_NN25D_VAL = (
    Path(os.environ["nnUNet_results"])
    / "Dataset002_CAMUS_Cine25D"
    / "nnUNetTrainerNoMirroring_Cine25D_FinalBoss__nnUNetResEncUNetMPlans__2d"
    / "fold_0"
    / "validation"
)


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark 7-ch 2.5D nnU-Net v2 + Final-Boss Ensembles (Fold 0).")
    parser.add_argument("--nn25d-val", type=Path, default=DEFAULT_NN25D_VAL)
    args = parser.parse_args()

    t0 = time.perf_counter()
    if not args.nn25d_val.exists():
        raise FileNotFoundError(f"NN25D validation directory not found: {args.nn25d_val}")

    splits = json.loads(SPLITS_PATH.read_text(encoding="utf-8"))
    val_cases: List[str] = sorted(splits[0]["val"])
    labels_dir = RAW_DIR / "labelsTr"

    model_dirs = {
        "M1": DEFAULT_M1_VAL,
        "TM_TTA": DEFAULT_TM_TTA_PROBS,
        "S2_TTA": DEFAULT_S2_TTA_DIR,
        "C25D_TTA": DEFAULT_C25D_TTA_DIR,
        "NN25D": args.nn25d_val,
    }
    orient_modes = {k: detect_orientation_mode(d, val_cases[0], labels_dir, k) for k, d in model_dirs.items()}
    gt_cache, prob_cache = preload_dataset(val_cases, model_dirs, orient_modes, labels_dir)
    quality_map = load_quality_map(val_cases, CAMUS_NIFTI_DIR)

    with np.load(str(STAGE2_OUT_DIR / "stage1_val_fg_cache.npz")) as zf:
        stage1_val_fg = {cid: zf[cid].astype(bool) for cid in val_cases}
    roi_valid_masks = build_roi_valid_masks(val_cases, stage1_val_fg)
    gt_lv_masks = {cid: (gt_cache[cid]["gt_2d"] == 1) for cid in val_cases}

    # 1. Solo NN25D Raw & v2 PP
    nn25d_raw_segs = {cid: np.argmax(prob_cache["NN25D"][cid], axis=0).astype(np.uint8) for cid in val_cases}
    nn25d_v2_segs = {cid: postprocess_lv_segmentation(nn25d_raw_segs[cid]) for cid in val_cases}
    res_nn25d_raw = evaluate_full_metrics(val_cases, gt_cache, quality_map, nn25d_raw_segs)
    res_nn25d_v2 = evaluate_full_metrics(val_cases, gt_cache, quality_map, nn25d_v2_segs)

    print(
        f"\n[SOLO NN25D (7-ch 2.5D nnU-Net v2 ResEnc-M)]\n"
        f"  Raw 0% PP : LV={res_nn25d_raw['overall']['lv_dice']['mean']:.4f} | "
        f"M3={res_nn25d_raw['overall']['mean3_dice']:.4f} | "
        f"4CH={res_nn25d_raw['by_view']['4CH']['mean']:.4f} | 2CH={res_nn25d_raw['by_view']['2CH']['mean']:.4f} | "
        f"EF MAE={res_nn25d_raw['biplane_ef']['mae']:.2f}%p\n"
        f"  v2 PP     : LV={res_nn25d_v2['overall']['lv_dice']['mean']:.4f} | "
        f"Med={res_nn25d_v2['overall']['lv_dice']['median']:.4f} | "
        f"Good={res_nn25d_v2['by_quality']['Good']['mean']:.4f} | "
        f"4CH={res_nn25d_v2['by_view']['4CH']['mean']:.4f} | 2CH={res_nn25d_v2['by_view']['2CH']['mean']:.4f} | "
        f"ED={res_nn25d_v2['by_phase']['ED']['mean']:.4f} | ES={res_nn25d_v2['by_phase']['ES']['mean']:.4f} | "
        f"EF MAE={res_nn25d_v2['biplane_ef']['mae']:.2f}%p (r={res_nn25d_v2['biplane_ef']['r']:.3f}, ESC={res_nn25d_v2['biplane_ef']['esc_acc']*100:.0f}%)",
        flush=True,
    )

    # 2. Candidate Ensembles including NN25D (Arith + GeoMean)
    candidates: List[Tuple[str, Dict[str, float], str]] = [
        ("Prev Champ (4M Geo 30:15:25:30)",    {"M1": 0.30, "TM_TTA": 0.15, "S2_TTA": 0.25, "C25D_TTA": 0.30}, "geomean"),
        ("2M NN25D + M1 (60:40) Geo",          {"NN25D": 0.60, "M1": 0.40}, "geomean"),
        ("2M NN25D + S2 (55:45) Geo",          {"NN25D": 0.55, "S2_TTA": 0.45}, "geomean"),
        ("2M NN25D + C25D (55:45) Geo",        {"NN25D": 0.55, "C25D_TTA": 0.45}, "geomean"),
        ("3M NN25D+S2+C25D (40:30:30) Geo",    {"NN25D": 0.40, "S2_TTA": 0.30, "C25D_TTA": 0.30}, "geomean"),
        ("3M NN25D+S2+C25D (50:25:25) Geo",    {"NN25D": 0.50, "S2_TTA": 0.25, "C25D_TTA": 0.25}, "geomean"),
        ("3M NN25D+M1+S2 (40:30:30) Geo",      {"NN25D": 0.40, "M1": 0.30, "S2_TTA": 0.30}, "geomean"),
        ("4M NN25D+M1+S2+C25D (35:15:25:25) Geo",   {"NN25D": 0.35, "M1": 0.15, "S2_TTA": 0.25, "C25D_TTA": 0.25}, "geomean"),
        ("4M NN25D+M1+S2+C25D (40:15:20:25) Geo",   {"NN25D": 0.40, "M1": 0.15, "S2_TTA": 0.20, "C25D_TTA": 0.25}, "geomean"),
        ("4M NN25D+M1+S2+C25D (45:10:25:20) Geo",   {"NN25D": 0.45, "M1": 0.10, "S2_TTA": 0.25, "C25D_TTA": 0.20}, "geomean"),
        ("4M NN25D+M1+S2+C25D (35:15:25:25) Arith", {"NN25D": 0.35, "M1": 0.15, "S2_TTA": 0.25, "C25D_TTA": 0.25}, "arithmetic"),
        ("4M NN25D+TM+S2+C25D (35:15:25:25) Geo",   {"NN25D": 0.35, "TM_TTA": 0.15, "S2_TTA": 0.25, "C25D_TTA": 0.25}, "geomean"),
        ("4M NN25D+TM+S2+C25D (40:15:25:20) Geo",   {"NN25D": 0.40, "TM_TTA": 0.15, "S2_TTA": 0.25, "C25D_TTA": 0.20}, "geomean"),
        ("5M All (20:10:20:20:30) Geo",        {"M1": 0.20, "TM_TTA": 0.10, "S2_TTA": 0.20, "C25D_TTA": 0.20, "NN25D": 0.30}, "geomean"),
        ("5M All (15:10:20:20:35) Geo",        {"M1": 0.15, "TM_TTA": 0.10, "S2_TTA": 0.20, "C25D_TTA": 0.20, "NN25D": 0.35}, "geomean"),
        ("5M All (15:10:15:20:40) Geo",        {"M1": 0.15, "TM_TTA": 0.10, "S2_TTA": 0.15, "C25D_TTA": 0.20, "NN25D": 0.40}, "geomean"),
        ("5M All (10:10:20:20:40) Geo",        {"M1": 0.10, "TM_TTA": 0.10, "S2_TTA": 0.20, "C25D_TTA": 0.20, "NN25D": 0.40}, "geomean"),
        ("5M All (10:10:15:15:50) Geo",        {"M1": 0.10, "TM_TTA": 0.10, "S2_TTA": 0.15, "C25D_TTA": 0.15, "NN25D": 0.50}, "geomean"),
        ("5M All (15:10:20:20:35) Arith",      {"M1": 0.15, "TM_TTA": 0.10, "S2_TTA": 0.20, "C25D_TTA": 0.20, "NN25D": 0.35}, "arithmetic"),
        ("5M All (15:10:15:20:40) Arith",      {"M1": 0.15, "TM_TTA": 0.10, "S2_TTA": 0.15, "C25D_TTA": 0.20, "NN25D": 0.40}, "arithmetic"),
        ("5M All (10:10:15:15:50) Arith",      {"M1": 0.10, "TM_TTA": 0.10, "S2_TTA": 0.15, "C25D_TTA": 0.15, "NN25D": 0.50}, "arithmetic"),
    ]

    print(f"\n[Final-Boss Sweep] Evaluating {len(candidates)} ensembles (v2 PP, N=400)...", flush=True)
    cand_lv: Dict[str, Dict[str, float]] = {}
    cand_means: List[Tuple[float, float, float, float, float, str]] = []
    cand_dict = {cname: (w, mode) for cname, w, mode in candidates}

    for idx, (cname, w, mode) in enumerate(candidates, start=1):
        lv_map: Dict[str, float] = {}
        for cid in val_cases:
            seg = fuse_case_seg(cid, prob_cache, roi_valid_masks, w, fusion_mode=mode, postprocess=True)
            lv_map[cid] = compute_dice(seg == 1, gt_lv_masks[cid])
        cand_lv[cname] = lv_map
        m_all = float(np.mean(list(lv_map.values())))
        m_4ch = float(np.mean([v for cid, v in lv_map.items() if parse_case_id(cid)[2] == "4CH"]))
        m_2ch = float(np.mean([v for cid, v in lv_map.items() if parse_case_id(cid)[2] == "2CH"]))
        m_ed = float(np.mean([v for cid, v in lv_map.items() if parse_case_id(cid)[3] == "ED"]))
        m_es = float(np.mean([v for cid, v in lv_map.items() if parse_case_id(cid)[3] == "ES"]))
        cand_means.append((m_all, m_4ch, m_2ch, m_ed, m_es, cname))
        if idx % 7 == 0 or idx == len(candidates):
            print(f"  Sweep progress: {idx:2d}/{len(candidates)} ({time.perf_counter() - t0:.1f}s)", flush=True)

    cand_means.sort(reverse=True)
    print("\n=== TOP 10 FINAL-BOSS ENSEMBLES (v2 PP, Fold 0, 0% Leakage) ===")
    print(f"{'Candidate':42s} | {'LV':>6s} | {'4CH':>6s} | {'2CH':>6s} | {'ED':>6s} | {'ES':>6s}")
    print("-" * 86)
    for m_all, m_4ch, m_2ch, m_ed, m_es, cname in cand_means[:10]:
        print(f"{cname:42s} | {m_all:.4f} | {m_4ch:.4f} | {m_2ch:.4f} | {m_ed:.4f} | {m_es:.4f}")

    # 3. Strict 5-Subfold Patient-Level Nested OOF CV
    val_pids = sorted({parse_case_id(c)[1] for c in val_cases})
    oof_global, oof_view = [], []
    oof_view_segs: Dict[str, np.ndarray] = {}
    chosen_global, chosen_view = [], []

    for f_idx in range(5):
        test_pids = set(val_pids[f_idx::5])
        tr_cids = [c for c in val_cases if parse_case_id(c)[1] not in test_pids]
        te_cids = [c for c in val_cases if parse_case_id(c)[1] in test_pids]

        best_g = max(cand_lv.keys(), key=lambda cn: float(np.mean([cand_lv[cn][c] for c in tr_cids])))
        chosen_global.append(best_g)
        oof_global.extend([cand_lv[best_g][c] for c in te_cids])

        cv_map = {}
        for v in ("4CH", "2CH"):
            tr_v = [c for c in tr_cids if parse_case_id(c)[2] == v]
            cv_map[v] = max(cand_lv.keys(), key=lambda cn: float(np.mean([cand_lv[cn][c] for c in tr_v])))
        chosen_view.append(cv_map)
        for c in te_cids:
            cn = cv_map[parse_case_id(c)[2]]
            oof_view.append(cand_lv[cn][c])
            w, mode = cand_dict[cn]
            oof_view_segs[c] = fuse_case_seg(c, prob_cache, roi_valid_masks, w, fusion_mode=mode, postprocess=True)

    # Full detailed metrics for Solo NN25D, Prev Champ, Top 2, and Nested OOF
    top1_name, top2_name = cand_means[0][5], cand_means[1][5]
    detailed: Dict[str, Any] = {
        "Solo NN25D (Raw 0% PP)": res_nn25d_raw,
        "Solo NN25D (v2 PP)": res_nn25d_v2,
    }
    for lbl, w, mode, pre_segs in [
        ("Prev Champ (4M Geo)", cand_dict["Prev Champ (4M Geo 30:15:25:30)"][0], "geomean", None),
        (f"FinalBoss #1: {top1_name}", cand_dict[top1_name][0], cand_dict[top1_name][1], None),
        (f"FinalBoss #2: {top2_name}", cand_dict[top2_name][0], cand_dict[top2_name][1], None),
        ("Nested OOF View-Adaptive", None, "oof", oof_view_segs),
    ]:
        segs = pre_segs if pre_segs is not None else {
            cid: fuse_case_seg(cid, prob_cache, roi_valid_masks, w, fusion_mode=mode, postprocess=True)
            for cid in val_cases
        }
        detailed[lbl] = evaluate_full_metrics(val_cases, gt_cache, quality_map, segs)

    best_lv = cand_means[0][0]
    oof_lv = float(np.mean(oof_global))
    print(f"\n{'='*90}")
    if best_lv >= 0.9500:
        print(f"  >>> 0.9500 WALL BROKEN!! BEST LV DICE = {best_lv:.4f} (Nested OOF = {oof_lv:.4f}) <<<")
    else:
        print(f"  >>> FINAL-BOSS RESULT: BEST LV DICE = {best_lv:.4f} (Nested OOF = {oof_lv:.4f}) <<<")
    print(f"{'='*90}")
    for lbl, r in detailed.items():
        ov, bq, ef = r["overall"], r["by_quality"], r["biplane_ef"]
        print(
            f"  {lbl:44s} | LV={ov['lv_dice']['mean']:.4f} Med={ov['lv_dice']['median']:.4f} "
            f"Good={bq['Good']['mean']:.4f} 4CH={r['by_view']['4CH']['mean']:.4f} 2CH={r['by_view']['2CH']['mean']:.4f} "
            f"EF={ef['mae']:.2f}p r={ef['r']:.3f} ESC={ef['esc_acc']*100:.0f}%"
        )

    out_payload = {
        "nn25d_val_dir": str(args.nn25d_val),
        "sweep_top15": [
            {"rank": i + 1, "name": cname, "lv": m_all, "4ch": m_4ch, "2ch": m_2ch, "ed": m_ed, "es": m_es}
            for i, (m_all, m_4ch, m_2ch, m_ed, m_es, cname) in enumerate(cand_means[:15])
        ],
        "nested_oof_cv": {
            "global_oof_lv": oof_lv,
            "view_adaptive_oof_lv": float(np.mean(oof_view)),
            "chosen_global": chosen_global,
            "chosen_view": chosen_view,
        },
        "detailed_results": detailed,
        "elapsed_sec": round(time.perf_counter() - t0, 1),
    }

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    out_json = OUTPUT_DIR / "eval_6model_finalboss_fold0.json"
    out_json.write_text(json.dumps(out_payload, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nSaved Final-Boss benchmark -> {out_json} ({time.perf_counter() - t0:.1f}s)")


if __name__ == "__main__":
    main()
