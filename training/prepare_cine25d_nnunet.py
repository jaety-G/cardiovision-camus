#!/usr/bin/env python3
"""Prepare Dataset002_CAMUS_Cine25D (7-Channel 2.5D Temporal nnU-Net v2, Fold 0, 0% Leakage).

Creates an isolated nnU-Net v2 dataset (ID=2) WITHOUT touching Dataset001_CAMUS or any
presentation deliverable:
  - Channels 0..4 : Sequence-normalized [I(t), I(t+8%), I(t+22%), I(t+52%), I(t_opp)]
  - Channel  5    : Sequence temporal mean mean_t(seq)  (speckle-denoised anatomy)
  - Channel  6    : Sequence temporal std  std_t(seq)   (moving LV wall & valve energy map)
  - Labels        : Exact official 2,000 doctor ED/ES masks copied from Dataset001_CAMUS
  - Split         : Exact verbatim copy of Dataset001_CAMUS/splits_final.json (0% leakage!)
  - Plans         : nnUNetPlannerResEncM (2d) with batch_size safely capped at 6 for 8GB VRAM

Run:
    source ~/venv_camus/bin/activate && python /home/ayu/bootcamp/training/prepare_cine25d_nnunet.py
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

os.environ.setdefault("nnUNet_raw", "/home/ayu/bootcamp/nnUNet_data/nnUNet_raw")
os.environ.setdefault("nnUNet_preprocessed", "/home/ayu/bootcamp/nnUNet_data/nnUNet_preprocessed")
os.environ.setdefault("nnUNet_results", "/home/ayu/bootcamp/nnUNet_data/nnUNet_results")

_TRAIN_DIR = Path(__file__).resolve().parent
_ROOT = _TRAIN_DIR.parent
_WEB_DIR = _ROOT / "web"
for _p in (str(_TRAIN_DIR), str(_WEB_DIR), str(_ROOT / "teammate_handoff")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import nibabel as nib
import numpy as np

from eval_team_ensemble import parse_case_id
from train_cine25d_roi import (
    CAMUS_NIFTI_DIR,
    compute_sequence_norm_stats,
    compute_temporal_summary_maps,
    find_exact_frame_index,
    load_half_sequence_display,
    normalize_frames_with_stats,
    read_camus_cfg,
    select_cine5_indices,
)
from train_stage2_roi import load_display_nifti

SRC_DS_NAME = "Dataset001_CAMUS"
DST_DS_ID = 2
DST_DS_NAME = "Dataset002_CAMUS_Cine25D"


def detect_nonorm_channel_tag() -> str:
    """Use nnU-Net's official 'noNorm' channel tag if available (preserves joint ED/ES scale)."""
    try:
        from nnunetv2.preprocessing.normalization.map_channel_name_to_normalization import (
            channel_name_to_normalization_mapping,
        )
        if "noNorm" in channel_name_to_normalization_mapping:
            return "noNorm"
        if "nonorm" in channel_name_to_normalization_mapping:
            return "nonorm"
    except Exception:
        pass
    return "ultrasound"


def save_2d_nifti(arr_hw_disp: np.ndarray, affine: np.ndarray, out_path: Path) -> None:
    """Save display-oriented (H, W) array back into exact (W, H, 1) nibabel NIfTI matching Dataset001."""
    arr_xy1 = np.ascontiguousarray(arr_hw_disp.T[..., np.newaxis], dtype=np.float32)
    img = nib.Nifti1Image(arr_xy1, affine)
    img.set_data_dtype(np.float32)
    nib.save(img, str(out_path))


def build_dataset002(camus_dir: Path, raw_root: Path, force: bool = False) -> Path:
    src_ds = raw_root / SRC_DS_NAME
    dst_ds = raw_root / DST_DS_NAME
    dst_img_tr = dst_ds / "imagesTr"
    dst_lbl_tr = dst_ds / "labelsTr"
    dst_img_tr.mkdir(parents=True, exist_ok=True)
    dst_lbl_tr.mkdir(parents=True, exist_ok=True)

    src_labels = sorted((src_ds / "labelsTr").glob("CAMUS_*.nii.gz"))
    assert len(src_labels) == 2000, f"Expected 2000 official cases in {src_ds}, got {len(src_labels)}"

    # Group cases by (pid, view) so each half_sequence is read only once (1000 clips total)
    pv_to_cids: Dict[Tuple[str, str], List[str]] = {}
    for lp in src_labels:
        cid = lp.name.replace(".nii.gz", "")
        _, pid, view, _ = parse_case_id(cid)
        pv_to_cids.setdefault((pid, view), []).append(cid)

    t0 = time.perf_counter()
    max_mae = 0.0
    built_cases = 0
    skipped_cases = 0
    verified_first = False

    print(f"[Dataset002] Building 7-channel 2.5D NIfTI for {len(src_labels)} cases ({len(pv_to_cids)} sequences)...", flush=True)

    for pv_idx, ((pid, view), cids) in enumerate(sorted(pv_to_cids.items()), start=1):
        # Fast resume check: skip if all 7 channels + label already exist for both ED & ES
        if not force and all(
            (dst_lbl_tr / f"{cid}.nii.gz").exists()
            and all((dst_img_tr / f"{cid}_{ch:04d}.nii.gz").exists() for ch in range(7))
            for cid in cids
        ):
            skipped_cases += len(cids)
            continue

        seq_path = camus_dir / pid / f"{pid}_{view}_half_sequence.nii.gz"
        if not seq_path.exists():
            raise FileNotFoundError(f"Missing half_sequence: {seq_path}")

        # STRICT 0% LEAKAGE: reads ONLY raw unlabeled half_sequence.nii.gz (never half_sequence_gt!)
        seq_thw = load_half_sequence_display(seq_path, is_mask=False)  # (T, H, W)
        T, H, W = seq_thw.shape
        stats = compute_sequence_norm_stats(seq_thw)
        summary_2ch = compute_temporal_summary_maps(seq_thw, stats)  # (2, H, W)
        cfg = read_camus_cfg(pid, view, camus_dir)

        for cid in sorted(cids):
            _, _, _, phase = parse_case_id(cid)
            src_img_p = src_ds / "imagesTr" / f"{cid}_0000.nii.gz"
            src_lbl_p = src_ds / "labelsTr" / f"{cid}.nii.gz"

            src_nii = nib.load(str(src_img_p))
            img_aff = src_nii.affine.copy()
            img_2d = load_display_nifti(src_img_p, is_mask=False)
            assert img_2d.shape == (H, W), f"Shape mismatch on {cid}: {img_2d.shape} vs {(H, W)}"

            hint = int(cfg[phase]) if phase in cfg and cfg[phase].isdigit() else None
            t_idx, mae = find_exact_frame_index(seq_thw, img_2d, cfg_hint_1based=hint)
            max_mae = max(max_mae, mae)
            if mae > 1.0:
                raise ValueError(f"Frame match error on {cid}: mae={mae:.4f}")

            t_indices = select_cine5_indices(t_idx, T, jitter=False)
            raw_5ch = np.stack([seq_thw[ti] for ti in t_indices], axis=0)
            imgs_5ch = normalize_frames_with_stats(raw_5ch, stats)
            imgs_7ch = np.concatenate([imgs_5ch, summary_2ch], axis=0)  # (7, H, W)

            for ch in range(7):
                save_2d_nifti(imgs_7ch[ch], img_aff, dst_img_tr / f"{cid}_{ch:04d}.nii.gz")

            shutil.copy2(src_lbl_p, dst_lbl_tr / f"{cid}.nii.gz")

            if not verified_first:
                # Verify round-trip orientation matches Dataset001 100% exactly
                reloaded_ch0 = load_display_nifti(dst_img_tr / f"{cid}_0000.nii.gz", is_mask=False)
                max_rt_err = float(np.max(np.abs(reloaded_ch0 - imgs_7ch[0])))
                assert max_rt_err < 1e-4, f"Round-trip mismatch: {max_rt_err}"
                print(f"  [Axis Check] Round-trip (W,H,1) verified exact on {cid} (err={max_rt_err:.2e})", flush=True)
                verified_first = True

            built_cases += 1

        if pv_idx % 200 == 0 or pv_idx == len(pv_to_cids):
            print(
                f"  [Dataset002] {pv_idx:4d}/{len(pv_to_cids)} sequences | "
                f"built={built_cases}, skipped={skipped_cases} | max_mae={max_mae:.4f} | "
                f"{time.perf_counter() - t0:.1f}s",
                flush=True,
            )

    ch_tag = detect_nonorm_channel_tag()
    dataset_json = {
        "channel_names": {str(i): ch_tag for i in range(7)},
        "labels": {"background": 0, "LV": 1, "MYO": 2, "LA": 3},
        "numTraining": len(src_labels),
        "file_ending": ".nii.gz",
    }
    (dst_ds / "dataset.json").write_text(json.dumps(dataset_json, indent=2), encoding="utf-8")
    print(f"[Dataset002] Saved dataset.json (channel_norm='{ch_tag}', numTraining={len(src_labels)}) -> {dst_ds}")
    return dst_ds


def run_plan_and_preprocess(prep_root: Path, batch_cap: int = 6, force: bool = False) -> None:
    dst_prep = prep_root / DST_DS_NAME
    plans_path = dst_prep / "nnUNetResEncUNetMPlans.json"
    dst_splits = dst_prep / "splits_final.json"
    src_splits = prep_root / SRC_DS_NAME / "splits_final.json"
    assert src_splits.exists(), f"Missing official Fold 0 split: {src_splits}"

    if not force and plans_path.exists() and (dst_prep / "nnUNetPlans_2d").exists():
        print(f"[Preprocess] Existing plans found at {plans_path}; skipping plan_and_preprocess.")
    else:
        cmd = [
            "nnUNetv2_plan_and_preprocess",
            "-d", str(DST_DS_ID),
            "-c", "2d",
            "-pl", "nnUNetPlannerResEncM",
            "--verify_dataset_integrity",
        ]
        print("[Preprocess] Running:", " ".join(cmd), flush=True)
        subprocess.run(cmd, check=True)

    # 1. Copy exact Dataset001 splits_final.json (guarantees 100% identical Fold 0 & 0% leakage!)
    shutil.copy2(src_splits, dst_splits)
    s0 = json.loads(dst_splits.read_text(encoding="utf-8"))[0]
    tr_pids = {parse_case_id(c)[1] for c in s0["train"]}
    va_pids = {parse_case_id(c)[1] for c in s0["val"]}
    assert len(tr_pids & va_pids) == 0, "Patient leakage detected!"
    print(
        f"[Split Sync] Copied exact Dataset001 splits_final.json -> {dst_splits} "
        f"(Train={len(s0['train'])} / Val={len(s0['val'])} / Overlap=0)"
    )

    # 2. Cap 2D batch_size safely for 8GB RTX 4060 VRAM (7 channels -> keep batch_size <= 6)
    plans = json.loads(plans_path.read_text(encoding="utf-8"))
    cfg_2d = plans["configurations"]["2d"]
    orig_bs = int(cfg_2d["batch_size"])
    if orig_bs > batch_cap:
        cfg_2d["batch_size"] = batch_cap
        plans_path.write_text(json.dumps(plans, indent=4), encoding="utf-8")
        print(f"[VRAM Safe] Capped Dataset002 2d batch_size: {orig_bs} -> {batch_cap} in {plans_path.name}")
    else:
        print(f"[VRAM Safe] Dataset002 2d batch_size={orig_bs} (<= {batch_cap}, OK)")
    print(f"[Plans Summary] patch_size={cfg_2d.get('patch_size')} | batch_size={cfg_2d.get('batch_size')}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Build & preprocess Dataset002_CAMUS_Cine25D for nnU-Net v2.")
    parser.add_argument("--camus-dir", type=Path, default=CAMUS_NIFTI_DIR)
    parser.add_argument("--batch-cap", type=int, default=6, help="Max 2D batch size for 8GB RTX 4060 (default: 6)")
    parser.add_argument("--force", action="store_true", help="Rebuild NIfTI & rerun preprocessing from scratch")
    parser.add_argument("--skip-preprocess", action="store_true")
    args = parser.parse_args()

    raw_root = Path(os.environ["nnUNet_raw"])
    prep_root = Path(os.environ["nnUNet_preprocessed"])
    build_dataset002(args.camus_dir, raw_root, force=args.force)
    if not args.skip_preprocess:
        run_plan_and_preprocess(prep_root, batch_cap=args.batch_cap, force=args.force)
    print("\n[READY] Dataset002_CAMUS_Cine25D is 100% ready for 250-epoch nnU-Net v2 training!")


if __name__ == "__main__":
    main()
