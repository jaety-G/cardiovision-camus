"""7-Channel 2.5D Cine-Context Heart-ROI Segmentation Model (CAMUS Fold 0, 0% Leakage).

Designed specifically to smash through the static 2D ceiling (0.9464, bottlenecked by
blurry ES=0.9386 and 2CH=0.9436 frames) by fusing 7 physics-informed temporal channels
from each patient's raw unlabeled `half_sequence` clip inside a steady ED|ES Heart-ROI:
    - Ch 0: Target frame I(t)                     [0%   - exact frame to segment]
    - Ch 1: Immediate neighbor I(t_1)             [~8%  - speckle denoising + micro-motion]
    - Ch 2: Short-range motion I(t_2)             [~22% - endocardial sweep]
    - Ch 3: Mid-cycle motion I(t_3)               [~52% - wall contraction trajectory]
    - Ch 4: Opposite cardiac extreme I(t_opp)     [100% - crystal-clear ED anchor when segmenting ES!]
    - Ch 5: Temporal Mean mean_t(seq)             [ALL T frames - speckle-free anatomy]
    - Ch 6: Temporal Motion Energy std_t(seq)     [ALL T frames - moving LV wall & valve silhouette!]

Key Engineering Choices (Strict 0% Leakage on splits_final.json Fold 0):
    1. 10x Training Diversity + ES-Focused 2-Phase Curriculum:
       - Train ONLY on the 400 Fold-0 train patients (0 overlap with 100 Fold-0 val patients).
       - Phase 1 (Ep 1..20): ALL 1,600 pure doctor ED/ES frames (ED=1.0, ES=1.30!) +
         1,000 freshly sampled intermediate half_sequence frames/epoch (weight=0.70)
         cycling across all ~14,000 real cardiac ultrasound frames -> eliminates early overfitting.
       - Phase 2 (Ep 21..28): 100% pure doctor ED/ES fine-tuning (low LR cosine cooldown)
         so boundary contours sharpen onto exact cardiologist ED/ES tracings.
    2. Architecture & Speed (RTX 4060 8GB, ~38-45 min total):
       - `tu-convnext_small.fb_in22k_ft_in1k_384` (IN22k->IN1k @ 384, ~2x faster than MaxViT)
         + UNet++ (fallback UNet) + scSE attention + Training-only Anatomical MTL (3-KP + LV SDF)
         + Target-anchored 7-channel stem initialization + ModelEMA.
    3. 100% Leak-Free Validation & 7-View Cardiac-Safe 2.5D ROI TTA:
       - Val uses ONLY raw unlabeled half_sequence frames + leak-free Stage-1 ED|ES union ROI box.
       - Automatic 7-View ROI TTA + Full 5-Model Benchmark (`M1 + M3 + TM_TTA + S2_ROI + C25D_ROI`)
         with Biplane Simpson EF & 5-Subfold Unbiased Nested Patient CV.

Run inside WSL:
    source ~/venv_camus/bin/activate && python /home/ayu/bootcamp/training/train_cine25d_roi.py
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import random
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

import nibabel as nib
import numpy as np
import scipy.ndimage as ndi
import SimpleITK as sitk
import torch
if not hasattr(torch.jit, "interface"):
    torch.jit.interface = lambda x: x
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
import segmentation_models_pytorch as smp

from eval_team_ensemble import (
    DEFAULT_M1_VAL,
    DEFAULT_M3_VAL,
    RAW_DIR,
    SPLITS_PATH,
    OUTPUT_DIR,
    detect_orientation_mode,
    parse_case_id,
    summarize_values,
)
from eval_step1_tta_calib import (
    DEFAULT_TM_TTA_PROBS,
    _temp_scale_probs,
    preload_dataset,
)
from infer_fullfov_mtl import save_native_nifti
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
    ModelEMA,
    WorkerInitFn,
    build_anatomical_mtl_targets,
    build_leak_free_stage1_val_masks,
    compute_square_roi_box,
    load_display_nifti,
    project_roi_probs_to_native,
    rotate_tensor_2d,
    seed_everything,
)

CAMUS_NIFTI_DIR = Path("/home/ayu/data/camus/database_nifti")
DEFAULT_OUT_DIR = _ROOT / "cine25d_roi_fold0"
DEFAULT_C25D_SINGLE_DIR = DEFAULT_OUT_DIR / "val_probs_fold0_single"
DEFAULT_C25D_TTA_DIR = DEFAULT_OUT_DIR / "val_probs_fold0_tta7"
DEFAULT_SEQ_CACHE_DIR = DEFAULT_OUT_DIR / "seq_cache"

# (encoder_name, arch_name) priority list - fast & strong on 8GB RTX 4060
MODEL_CANDIDATES: List[Tuple[str, str]] = [
    ("tu-convnext_small.fb_in22k_ft_in1k_384", "UnetPlusPlus"),
    ("tu-convnext_small.fb_in22k_ft_in1k_384", "Unet"),
    ("tu-maxvit_tiny_tf_384.in1k", "UnetPlusPlus"),
]

# 7-View Cardiac-Safe Multi-Crop + Small-Rotation ROI TTA (NO flipping!)
ROI_TTA_VIEWS_7: List[Tuple[float, float]] = [
    (0.35, 0.0),   # Base Stage-2 ROI margin
    (0.35, -6.0),  # Slight CCW probe tilt
    (0.35, +6.0),  # Slight CW probe tilt
    (0.24, 0.0),   # Tighter zoom (sharper small ES cavity & apex)
    (0.46, 0.0),   # Wider context zoom (stabilizes LA/annulus border)
    (0.30, -3.0),  # Tight + subtle CCW tilt
    (0.30, +3.0),  # Tight + subtle CW tilt
]

# Target-anchored 7-channel stem prior (sums to 1.00 -> preserves ImageNet variance at step 0)
# [I(t), I(t1), I(t2), I(t3), I(t_opp), mean_t, std_t]
STEM_7CH_PRIOR = (0.48, 0.16, 0.10, 0.06, 0.08, 0.06, 0.06)
IN_CHANNELS = 7


# =============================================================================
# 1. Sequence Geometry, Multi-Channel ROI & Temporal Trajectory Helpers
# =============================================================================
def read_camus_cfg(pid: str, view: str, camus_dir: Path = CAMUS_NIFTI_DIR) -> Dict[str, str]:
    cfg_path = camus_dir / pid / f"Info_{view}.cfg"
    if not cfg_path.exists():
        return {}
    out: Dict[str, str] = {}
    for line in cfg_path.read_text(encoding="utf-8", errors="ignore").splitlines():
        if ":" not in line:
            continue
        k, v = [x.strip() for x in line.split(":", 1)]
        out[k] = v
    return out


def load_half_sequence_display(path: Path, is_mask: bool = False) -> np.ndarray:
    """Load 3D CAMUS half_sequence.nii.gz -> (T, H, W) matching nifti_slice_to_display()."""
    arr = nib.load(str(path)).get_fdata(dtype=np.float32)
    if arr.ndim == 2:
        arr = arr[..., np.newaxis]
    # nibabel (W, H, T) -> transpose (2, 1, 0) -> (T, H, W), identical to slice.T
    arr_thw = np.transpose(arr, (2, 1, 0))
    if is_mask:
        return np.rint(arr_thw).astype(np.uint8)
    return arr_thw.astype(np.float32)


def compute_sequence_norm_stats(seq_thw: np.ndarray) -> Tuple[float, float, float, float]:
    """Compute sequence-level (p1, p99, mean, std) on active (>0) ultrasound pixels."""
    nz = seq_thw[seq_thw > 0]
    if nz.size >= 64:
        step = max(1, nz.size // 200_000)
        sample = nz[::step]
        p1, p99 = np.percentile(sample, [1.0, 99.0])
        clipped = np.clip(sample, p1, p99)
        mean = float(clipped.mean())
        std = float(clipped.std())
    else:
        p1, p99 = float(seq_thw.min()), float(seq_thw.max())
        mean = float(seq_thw.mean())
        std = float(seq_thw.std())
    return float(p1), float(p99), mean, max(std, 1e-6)


def normalize_frames_with_stats(frames_chw: np.ndarray, stats: Tuple[float, float, float, float]) -> np.ndarray:
    p1, p99, mean, std = stats
    x = np.clip(frames_chw.astype(np.float32), p1, p99)
    return ((x - mean) / std).astype(np.float32)


def compute_temporal_summary_maps(
    seq_thw: np.ndarray, stats: Tuple[float, float, float, float]
) -> np.ndarray:
    """Compute 2 normalized full-sequence temporal summary maps -> (2, H, W) float32:
      - map[0]: temporal mean across ALL T frames (speckle-denoised anatomy)
      - map[1]: temporal std across ALL T frames (moving endocardium/valve energy map, z-scored)
    """
    seq_norm = normalize_frames_with_stats(seq_thw, stats)
    mean_t = seq_norm.mean(axis=0, dtype=np.float32)
    std_t = seq_norm.std(axis=0, dtype=np.float32)

    active = np.any(seq_thw > 0, axis=0)
    if int(np.count_nonzero(active)) >= 64:
        vals = std_t[active]
        s_hi = float(np.percentile(vals, 99.5))
        std_c = np.clip(std_t, 0.0, max(s_hi, 1e-4))
        s_mu = float(std_c[active].mean())
        s_sd = max(float(std_c[active].std()), 1e-5)
        std_norm = ((std_c - s_mu) / s_sd).astype(np.float32)
        std_norm[~active] = 0.0
    else:
        std_norm = ((std_t - float(std_t.mean())) / max(float(std_t.std()), 1e-5)).astype(np.float32)

    return np.stack([mean_t, std_norm], axis=0).astype(np.float32)


def find_exact_frame_index(
    seq_thw: np.ndarray,
    official_2d: np.ndarray,
    cfg_hint_1based: Optional[int] = None,
) -> Tuple[int, float]:
    """Locate the exact frame index t in seq_thw matching official 2D frame (0% GT used)."""
    T = seq_thw.shape[0]
    if cfg_hint_1based is not None:
        idx = int(cfg_hint_1based) - 1
        if 0 <= idx < T:
            mae = float(np.mean(np.abs(seq_thw[idx] - official_2d)))
            if mae < 0.05:
                return idx, mae
    maes = [float(np.mean(np.abs(seq_thw[t] - official_2d))) for t in range(T)]
    best_t = int(np.argmin(maes))
    return best_t, maes[best_t]


def select_cine5_indices(t: int, T: int, jitter: bool = False) -> List[int]:
    """Select 5 zero-duplicate physics-ordered temporal indices for target frame t in [0, T-1]."""
    if T <= 1:
        return [0, 0, 0, 0, 0]
    t = max(0, min(T - 1, int(t)))
    t_far = (T - 1) if (t <= (T - 1) * 0.5) else 0
    span = t_far - t
    sign = 1 if span >= 0 else -1
    dist = abs(span)

    o1 = max(1, int(round(0.08 * dist)))
    o2 = max(o1 + 1, int(round(0.22 * dist)))
    o3 = max(o2 + 1, int(round(0.52 * dist)))

    if jitter and dist >= 4:
        o1 = max(1, o1 + random.choice([-1, 0, 0, 1]))
        o2 = max(o1, o2 + random.choice([-1, 0, 1]))
        o3 = max(o2, o3 + random.choice([-2, -1, 0, 1, 2]))

    def _clip(idx: int) -> int:
        return max(0, min(T - 1, idx))

    return [t, _clip(t + sign * o1), _clip(t + sign * o2), _clip(t + sign * o3), t_far]


def extract_square_roi_multichannel(
    arr_chw: np.ndarray,
    box: Tuple[int, int, int, int],
    out_size: int = 384,
) -> np.ndarray:
    """Extract identical square ROI across C channels with zero-padding and resize to (C, S, S)."""
    C, H, W = arr_chw.shape
    sy1, sy2, sx1, sx2 = box
    side = sy2 - sy1
    crop = np.zeros((C, side, side), dtype=np.float32)

    ny1, ny2 = max(0, sy1), min(H, sy2)
    nx1, nx2 = max(0, sx1), min(W, sx2)
    if ny2 > ny1 and nx2 > nx1:
        dy1, dx1 = ny1 - sy1, nx1 - sx1
        crop[:, dy1 : dy1 + (ny2 - ny1), dx1 : dx1 + (nx2 - nx1)] = arr_chw[:, ny1:ny2, nx1:nx2]

    t = torch.from_numpy(crop)[None]
    r = F.interpolate(t, size=(out_size, out_size), mode="bilinear", align_corners=False)[0]
    return r.numpy().astype(np.float32)


def extract_square_roi_mask(
    mask_hw: np.ndarray,
    box: Tuple[int, int, int, int],
    out_size: int = 384,
) -> np.ndarray:
    H, W = mask_hw.shape
    sy1, sy2, sx1, sx2 = box
    side = sy2 - sy1
    crop = np.zeros((side, side), dtype=np.uint8)

    ny1, ny2 = max(0, sy1), min(H, sy2)
    nx1, nx2 = max(0, sx1), min(W, sx2)
    if ny2 > ny1 and nx2 > nx1:
        dy1, dx1 = ny1 - sy1, nx1 - sx1
        crop[dy1 : dy1 + (ny2 - ny1), dx1 : dx1 + (nx2 - nx1)] = mask_hw[ny1:ny2, nx1:nx2]

    t = torch.from_numpy(crop.astype(np.float32))[None, None]
    r = F.interpolate(t, size=(out_size, out_size), mode="nearest")[0, 0].numpy().astype(np.uint8)
    return r


# =============================================================================
# 2. Fast Uncompressed Train Sequence Cache Builder (Fold 0 Train ONLY!)
# =============================================================================
def build_or_load_train_seq_cache(
    train_cases: List[str],
    images_dir: Path,
    labels_dir: Path,
    camus_dir: Path,
    cache_dir: Path,
) -> List[Dict[str, Any]]:
    """Pre-extract Fold-0 train half_sequence volumes + temporal summary maps into fast .npy files."""
    index_path = cache_dir / "train_seq_index.json"
    if index_path.exists():
        meta = json.loads(index_path.read_text(encoding="utf-8"))
        if meta.get("version") == 2 and len(meta.get("sequences", [])) == 800:
            print(
                f"[Train Seq Cache] Reusing verified v2 cache ({len(meta['sequences'])} sequences, "
                f"{meta['total_frames']} frames, max_ed_es_mae={meta['max_match_mae']:.4f}) from {cache_dir}"
            )
            return meta["sequences"]

    cache_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()

    pv_pairs = sorted({(parse_case_id(c)[1], parse_case_id(c)[2]) for c in train_cases})
    assert len(pv_pairs) == 800, f"Expected 800 train (pid, view) pairs, got {len(pv_pairs)}"

    sequences: List[Dict[str, Any]] = []
    max_mae = 0.0
    total_frames = 0
    total_inter = 0

    for idx, (pid, view) in enumerate(pv_pairs, start=1):
        pdir = camus_dir / pid
        seq_img_path = pdir / f"{pid}_{view}_half_sequence.nii.gz"
        seq_gt_path = pdir / f"{pid}_{view}_half_sequence_gt.nii.gz"
        if not seq_img_path.exists() or not seq_gt_path.exists():
            raise FileNotFoundError(f"Missing half_sequence files for {pid}_{view} in {pdir}")

        seq_img = load_half_sequence_display(seq_img_path, is_mask=False)
        seq_gt = load_half_sequence_display(seq_gt_path, is_mask=True)
        T, H, W = seq_img.shape
        assert seq_gt.shape == seq_img.shape, f"Shape mismatch {pid}_{view}: {seq_img.shape} vs {seq_gt.shape}"

        ed_cid = f"CAMUS_{pid}_{view}_ED"
        es_cid = f"CAMUS_{pid}_{view}_ES"
        ed_img = load_display_nifti(images_dir / f"{ed_cid}_0000.nii.gz", is_mask=False)
        es_img = load_display_nifti(images_dir / f"{es_cid}_0000.nii.gz", is_mask=False)
        ed_gt = load_display_nifti(labels_dir / f"{ed_cid}.nii.gz", is_mask=True)
        es_gt = load_display_nifti(labels_dir / f"{es_cid}.nii.gz", is_mask=True)
        assert ed_img.shape == (H, W) and es_img.shape == (H, W), f"2D vs 3D shape mismatch {pid}_{view}"

        cfg = read_camus_cfg(pid, view, camus_dir)
        ed_hint = int(cfg["ED"]) if "ED" in cfg and cfg["ED"].isdigit() else None
        es_hint = int(cfg["ES"]) if "ES" in cfg and cfg["ES"].isdigit() else None

        t_ed, mae_ed = find_exact_frame_index(seq_img, ed_img, cfg_hint_1based=ed_hint)
        t_es, mae_es = find_exact_frame_index(seq_img, es_img, cfg_hint_1based=es_hint)
        max_mae = max(max_mae, mae_ed, mae_es)
        if mae_ed > 1.0 or mae_es > 1.0:
            raise ValueError(f"ED/ES pixel mismatch on {pid}_{view}: mae_ed={mae_ed:.3f}, mae_es={mae_es:.3f}")

        # Guarantee official ED/ES frames use 100% exact doctor GT masks
        seq_gt[t_ed] = ed_gt
        seq_gt[t_es] = es_gt

        stats = compute_sequence_norm_stats(seq_img)
        summary_2ch = compute_temporal_summary_maps(seq_img, stats)  # (2, H, W) float32

        is_u8 = (
            float(seq_img.min()) >= 0.0
            and float(seq_img.max()) <= 255.0
            and float(np.max(np.abs(seq_img - np.rint(seq_img)))) < 1e-3
        )
        img_out = cache_dir / f"{pid}_{view}_img.npy"
        gt_out = cache_dir / f"{pid}_{view}_gt.npy"
        union_out = cache_dir / f"{pid}_{view}_union.npy"
        summary_out = cache_dir / f"{pid}_{view}_summary.npy"

        np.save(str(img_out), np.rint(seq_img).astype(np.uint8) if is_u8 else seq_img.astype(np.float16))
        np.save(str(gt_out), seq_gt.astype(np.uint8))
        np.save(str(union_out), ((ed_gt > 0) | (es_gt > 0)).astype(np.uint8))
        np.save(str(summary_out), summary_2ch.astype(np.float16))

        inter_frames = [
            int(t) for t in range(T)
            if t not in (t_ed, t_es) and int(np.count_nonzero(seq_gt[t] == 1)) >= 50
        ]
        total_frames += T
        total_inter += len(inter_frames)

        sequences.append({
            "pid": pid,
            "view": view,
            "T": int(T),
            "H": int(H),
            "W": int(W),
            "t_ed": int(t_ed),
            "t_es": int(t_es),
            "inter_frames": inter_frames,
            "stats": list(stats),
            "img_npy": str(img_out),
            "gt_npy": str(gt_out),
            "union_npy": str(union_out),
            "summary_npy": str(summary_out),
        })

        if idx % 200 == 0 or idx == len(pv_pairs):
            print(
                f"  [Train Seq Cache] {idx:3d}/{len(pv_pairs)} sequences cached | "
                f"frames={total_frames} (inter={total_inter}) | max_mae={max_mae:.4f} | "
                f"{time.perf_counter() - t0:.1f}s",
                flush=True,
            )

    index_path.write_text(
        json.dumps(
            {
                "version": 2,
                "num_sequences": len(sequences),
                "total_frames": total_frames,
                "total_inter_frames": total_inter,
                "max_match_mae": max_mae,
                "sequences": sequences,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"[Train Seq Cache] Completed in {time.perf_counter() - t0:.1f}s -> {index_path}")
    return sequences


# =============================================================================
# 3. 7-Channel 2.5D Cine-ROI Dataset (ES-Focused 2-Phase Curriculum)
# =============================================================================
class Cine25DTrainDataset(Dataset):
    """Lightweight mmap-backed 7-channel 2.5D Cine-ROI dataset (Python 3.14 forkserver safe!).

    Per-sample loss weighting directly targets the ED (0.954) vs ES (0.938) gap:
      - ED official doctor frames : weight = 1.00
      - ES official doctor frames : weight = es_weight (default 1.30)
      - Intermediate half_seq     : weight = inter_weight (default 0.70)
    """

    def __init__(
        self,
        sequences: List[Dict[str, Any]],
        img_size: int = 384,
        inter_per_epoch: int = 1000,
        inter_weight: float = 0.70,
        es_weight: float = 1.30,
        phase2_finetune: bool = False,
        seed: int = 42,
    ):
        self.sequences = sequences
        self.img_size = img_size
        self.inter_per_epoch = inter_per_epoch
        self.inter_weight = inter_weight
        self.es_weight = es_weight
        self.phase2_finetune = phase2_finetune
        self.base_seed = seed

        self.ed_es_samples: List[Tuple[int, int, float]] = []
        self.all_inter_pool: List[Tuple[int, int, float]] = []
        for s_idx, seq in enumerate(sequences):
            self.ed_es_samples.append((s_idx, int(seq["t_ed"]), 1.0))
            self.ed_es_samples.append((s_idx, int(seq["t_es"]), float(es_weight)))
            for t_i in seq["inter_frames"]:
                self.all_inter_pool.append((s_idx, int(t_i), float(inter_weight)))

        self.epoch_samples: List[Tuple[int, int, float]] = []
        self.set_epoch(1, phase2_finetune=phase2_finetune)

    def set_epoch(self, epoch: int, phase2_finetune: bool = False) -> None:
        self.phase2_finetune = phase2_finetune
        rng = random.Random(self.base_seed + epoch * 9973)
        if phase2_finetune or self.inter_per_epoch <= 0:
            self.epoch_samples = list(self.ed_es_samples)
        else:
            k = min(self.inter_per_epoch, len(self.all_inter_pool))
            inter_sub = rng.sample(self.all_inter_pool, k)
            self.epoch_samples = list(self.ed_es_samples) + inter_sub
        rng.shuffle(self.epoch_samples)

    def __len__(self) -> int:
        return len(self.epoch_samples)

    def _augment_cine_roi(
        self, imgs_7ch: np.ndarray, mask: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Cardiac-safe 7-ch 2.5D augmentations: shared geometry/shadow, per-frame speckle, NO flip."""
        C, H, W = imgs_7ch.shape
        x = imgs_7ch.copy()
        m = mask.copy()

        # 1. Shared probe-tilt rotation across ALL 7 channels (NO horizontal/vertical flip!)
        p_rot = 0.70 if self.phase2_finetune else 0.85
        max_deg = 14.0 if self.phase2_finetune else 20.0
        if random.random() < p_rot:
            angle = random.uniform(-max_deg, max_deg)
            xt = torch.from_numpy(x)[None]  # (1, 7, H, W)
            mt = torch.from_numpy(m.astype(np.float32))[None, None]
            x = rotate_tensor_2d(xt, angle, mode="bilinear")[0].numpy()
            m = rotate_tensor_2d(mt, angle, mode="nearest")[0, 0].numpy().astype(np.uint8)

        # 2. Shared overall ultrasound gain / contrast shift on intensity channels (0..5: 5 frames + mean_t)
        if random.random() < 0.75:
            scale = random.uniform(0.84, 1.16)
            shift = random.uniform(-0.18, 0.18)
            x[:6] = x[:6] * scale + shift
            # Motion energy (Ch 6) scales mildly with gain
            x[6] = x[6] * random.uniform(0.88, 1.12)

        # 3. Shared non-inverted gamma on intensity channels (NEVER inverted polarity!)
        if random.random() < 0.50:
            lo = float(np.percentile(x[:6], 1.0))
            hi = float(np.percentile(x[:6], 99.5))
            span = max(hi - lo, 1e-5)
            gamma = random.uniform(0.75, 1.35)
            u = np.clip((x[:6] - lo) / span, 0.0, 1.0)
            x[:6] = (u ** gamma) * span + lo

        # 4. Shared stationary acoustic rib/drop-out shadow across ALL 7 channels
        p_shadow = 0.30 if self.phase2_finetune else 0.45
        if random.random() < p_shadow:
            n_sh = random.randint(1, 2)
            yy = np.arange(H, dtype=np.float32)[:, None]
            xx = np.arange(W, dtype=np.float32)[None, :]
            for _ in range(n_sh):
                cy = random.uniform(0.05 * H, 0.95 * H)
                cx = random.uniform(0.05 * W, 0.95 * W)
                ry = random.uniform(0.10 * H, 0.28 * H)
                rx = random.uniform(0.08 * W, 0.24 * W)
                strength = random.uniform(0.25, 0.65)
                dist2 = ((yy - cy) / ry) ** 2 + ((xx - cx) / rx) ** 2
                atten = 1.0 - strength * np.exp(-0.5 * dist2)
                x = x * atten[None, :, :]

        # 5. Shared mild probe defocus / low-res simulation
        if random.random() < (0.20 if self.phase2_finetune else 0.32):
            if random.random() < 0.5:
                sigma = random.uniform(0.4, 1.1)
                for c in range(C):
                    x[c] = ndi.gaussian_filter(x[c], sigma=sigma)
            else:
                sf = random.uniform(0.55, 0.85)
                sh, sw = max(64, int(round(H * sf))), max(64, int(round(W * sf)))
                xt = torch.from_numpy(x)[None]
                xt = F.interpolate(xt, size=(sh, sw), mode="bilinear", align_corners=False)
                x = F.interpolate(xt, size=(H, W), mode="bilinear", align_corners=False)[0].numpy()

        # 6. Per-frame independent ultrasound speckle on discrete frames (0..4) + slight noise on summary maps
        if random.random() < 0.65:
            sigma = random.uniform(0.02, 0.08)
            x[:5] = x[:5] + np.random.normal(0.0, sigma, size=x[:5].shape).astype(np.float32)
            x[5:] = x[5:] + np.random.normal(0.0, sigma * 0.35, size=x[5:].shape).astype(np.float32)

        # 7. Mild auxiliary context dropout (keeps model firmly anchored to Ch 0!)
        p_tdrop = 0.08 if self.phase2_finetune else 0.15
        if random.random() < p_tdrop:
            r = random.random()
            if r < 0.34:
                x[4] = x[3]
            elif r < 0.67:
                x[6] = 0.0
            else:
                x[5] = x[0]

        return x.astype(np.float32), m

    def __getitem__(self, idx: int):
        s_idx, t_target, sample_weight = self.epoch_samples[idx]
        seq = self.sequences[s_idx]
        T = seq["T"]
        stats = tuple(seq["stats"])

        # Instant zero-copy mmap slice of ONLY the 5 required frames + precomputed (mean_t, std_t)
        img_mm = np.load(seq["img_npy"], mmap_mode="r")
        gt_mm = np.load(seq["gt_npy"], mmap_mode="r")
        union_fg = np.load(seq["union_npy"]).astype(bool)
        summary_2ch = np.load(seq["summary_npy"]).astype(np.float32)

        t_indices = select_cine5_indices(t_target, T, jitter=(not self.phase2_finetune))
        raw_5ch = np.stack([img_mm[ti] for ti in t_indices], axis=0)
        imgs_5ch = normalize_frames_with_stats(raw_5ch, stats)
        imgs_7ch = np.concatenate([imgs_5ch, summary_2ch], axis=0)  # (7, H, W)
        mask_nat = np.array(gt_mm[t_target], dtype=np.uint8, copy=True)

        if self.phase2_finetune:
            m_low, m_high, sh_lim = 0.24, 0.48, 0.05
        else:
            m_low, m_high, sh_lim = 0.18, 0.56, 0.08

        if random.random() < 0.45:
            m = random.uniform(m_low, m_high)
            m_top = m_bot = m_left = m_right = m
        else:
            m_top = random.uniform(m_low, m_high)
            m_bot = random.uniform(m_low, m_high)
            m_left = random.uniform(m_low, m_high)
            m_right = random.uniform(m_low, m_high)
        sy_shift = random.uniform(-sh_lim, sh_lim)
        sx_shift = random.uniform(-sh_lim, sh_lim)

        box = compute_square_roi_box(union_fg, m_top, m_bot, m_left, m_right, sy_shift, sx_shift)
        roi_7ch = extract_square_roi_multichannel(imgs_7ch, box, out_size=self.img_size)
        roi_msk = extract_square_roi_mask(mask_nat, box, out_size=self.img_size)

        roi_7ch, roi_msk = self._augment_cine_roi(roi_7ch, roi_msk)
        kp_hm, sdf = build_anatomical_mtl_targets(roi_msk)

        return (
            torch.from_numpy(roi_7ch.copy()),
            torch.from_numpy(roi_msk.astype(np.int64)),
            torch.from_numpy(kp_hm),
            torch.from_numpy(sdf),
            torch.tensor(sample_weight, dtype=torch.float32),
        )


# =============================================================================
# 4. 7-Channel 2.5D Hybrid MTL Network (Target-Anchored Stem Initialization)
# =============================================================================
class Cine25DHybridMTLNet(nn.Module):
    def __init__(
        self,
        encoder_name: str,
        arch_name: str = "UnetPlusPlus",
        in_channels: int = IN_CHANNELS,
        pretrained: bool = True,
        use_mtl: bool = True,
    ):
        super().__init__()
        self.encoder_name = encoder_name
        self.arch_name = arch_name
        self.in_channels = in_channels
        self.use_mtl = use_mtl

        enc_weights: Any = True if pretrained else None
        arch_cls = smp.UnetPlusPlus if arch_name == "UnetPlusPlus" else smp.Unet
        dec_ch = (256, 128, 64, 32, 16) if arch_name == "UnetPlusPlus" else (256, 128, 64, 32, 32)

        try:
            self.seg_model = arch_cls(
                encoder_name=encoder_name,
                encoder_weights=enc_weights,
                in_channels=in_channels,
                classes=4,
                decoder_channels=dec_ch,
                decoder_attention_type="scse",
            )
        except Exception:
            self.seg_model = arch_cls(
                encoder_name=encoder_name,
                encoder_weights="imagenet" if pretrained else None,
                in_channels=in_channels,
                classes=4,
                decoder_channels=dec_ch,
                decoder_attention_type="scse",
            )

        if pretrained and in_channels == 7:
            self._apply_target_anchored_7ch_init()

        if use_mtl:
            dec_out = self.seg_model.segmentation_head[0].in_channels
            self.aux_kp_head = nn.Sequential(
                nn.Conv2d(dec_out, dec_out, kernel_size=3, padding=1, bias=False),
                nn.BatchNorm2d(dec_out),
                nn.SiLU(inplace=True),
                nn.Conv2d(dec_out, 3, kernel_size=1),
            )
            self.aux_sdf_head = nn.Sequential(
                nn.Conv2d(dec_out, dec_out, kernel_size=3, padding=1, bias=False),
                nn.BatchNorm2d(dec_out),
                nn.SiLU(inplace=True),
                nn.Conv2d(dec_out, 1, kernel_size=1),
            )

    def _apply_target_anchored_7ch_init(self) -> None:
        """Re-weight first 7-channel stem Conv2d so Ch 0 carries 48% anchor weight at step 0."""
        for m in self.seg_model.encoder.modules():
            if isinstance(m, nn.Conv2d) and m.in_channels == 7:
                with torch.no_grad():
                    w_sum = m.weight.data.sum(dim=1, keepdim=True)
                    prior = torch.tensor(
                        STEM_7CH_PRIOR, device=w_sum.device, dtype=w_sum.dtype
                    ).view(1, 7, 1, 1)
                    m.weight.data.copy_(w_sum * prior)
                break

    def enable_grad_checkpointing(self) -> bool:
        enc = getattr(self.seg_model, "encoder", None)
        inner = getattr(enc, "model", enc)
        if inner is not None and hasattr(inner, "set_grad_checkpointing"):
            inner.set_grad_checkpointing(True)
            return True
        return False

    def forward(self, x: torch.Tensor):
        feats = self.seg_model.encoder(x)
        dec = self.seg_model.decoder(feats)
        logits = self.seg_model.segmentation_head(dec)
        if self.training and self.use_mtl:
            pred_kp = torch.sigmoid(self.aux_kp_head(dec))
            pred_sdf = torch.tanh(self.aux_sdf_head(dec))
            return logits, pred_kp, pred_sdf
        return logits


def build_verified_cine25d_model(
    preferred_encoder: Optional[str],
    preferred_arch: Optional[str],
    img_size: int,
    device: torch.device,
    test_batch_size: int = 4,
) -> Tuple[Cine25DHybridMTLNet, str, str, bool]:
    """Instantiate best 7-ch 2.5D encoder+decoder and dry-run verify VRAM & shapes."""
    candidates: List[Tuple[str, str]] = []
    if preferred_encoder:
        if preferred_arch:
            candidates.append((preferred_encoder, preferred_arch))
        else:
            candidates.append((preferred_encoder, "UnetPlusPlus"))
            candidates.append((preferred_encoder, "Unet"))
    for pair in MODEL_CANDIDATES:
        if pair not in candidates:
            candidates.append(pair)

    last_err: Optional[Exception] = None
    for enc_name, arch_name in candidates:
        print(f"[Model Init] Trying 7-ch 2.5D: {enc_name} + {arch_name} + scSE + MTL ...")
        try:
            model = Cine25DHybridMTLNet(
                encoder_name=enc_name,
                arch_name=arch_name,
                in_channels=IN_CHANNELS,
                pretrained=True,
                use_mtl=True,
            ).to(device)
            n_params = sum(p.numel() for p in model.parameters()) / 1e6

            used_gc = False
            for attempt in range(2):
                try:
                    model.train()
                    if device.type == "cuda":
                        torch.cuda.empty_cache()
                        torch.cuda.reset_peak_memory_stats()
                    x_dummy = torch.randn(test_batch_size, IN_CHANNELS, img_size, img_size, device=device)
                    with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
                        lg, kp, sdf = model(x_dummy)
                        loss = lg.mean() + kp.mean() + sdf.mean()
                    loss.backward()
                    model.zero_grad(set_to_none=True)
                    assert lg.shape == (test_batch_size, 4, img_size, img_size), f"Bad logit shape {lg.shape}"
                    assert kp.shape == (test_batch_size, 3, img_size, img_size)
                    assert sdf.shape == (test_batch_size, 1, img_size, img_size)
                    peak_gb = (torch.cuda.max_memory_allocated() / (1024 ** 3)) if device.type == "cuda" else 0.0
                    del x_dummy, lg, kp, sdf, loss
                    if device.type == "cuda":
                        torch.cuda.empty_cache()
                    if device.type == "cuda" and attempt == 0 and peak_gb > 4.8:
                        if model.enable_grad_checkpointing():
                            used_gc = True
                            print(
                                f"  [VRAM Guard] Dry-run peak {peak_gb:.2f} GB > 4.80 GB. "
                                f"Enabling gradient checkpointing..."
                            )
                            continue
                    print(
                        f"  [OK] {enc_name} + {arch_name} verified! Params={n_params:.1f}M | "
                        f"Peak dry-run VRAM(bs={test_batch_size})={peak_gb:.2f} GB | grad_ckpt={used_gc}"
                    )
                    return model, enc_name, arch_name, used_gc
                except torch.cuda.OutOfMemoryError:
                    model.zero_grad(set_to_none=True)
                    torch.cuda.empty_cache()
                    if attempt == 0 and model.enable_grad_checkpointing():
                        used_gc = True
                        print("  [VRAM] OOM on dry-run; enabling gradient checkpointing...")
                        continue
                    raise
        except Exception as exc:
            last_err = exc
            print(f"  [Skip] {enc_name} + {arch_name} failed: {type(exc).__name__}: {exc}")
            if device.type == "cuda":
                torch.cuda.empty_cache()

    raise RuntimeError(f"All 2.5D model candidates failed! Last error: {last_err}")


# =============================================================================
# 5. Sample-Weighted Composite Loss (CE + ES-Emphasized Sample/Batch Dice + MTL)
# =============================================================================
class WeightedCineCompositeLoss(nn.Module):
    """Per-sample weighted CE + 0.65*SampleFgDice + 0.35*BatchFgDice + KP + LV SDF."""

    def __init__(self, lv_weight: float = 1.45, kp_weight: float = 0.40, sdf_weight: float = 0.28):
        super().__init__()
        self.register_buffer("ce_weights", torch.tensor([0.75, lv_weight, 1.0, 1.0], dtype=torch.float32))
        self.register_buffer("dice_weights", torch.tensor([lv_weight, 1.0, 1.0], dtype=torch.float32))
        self.kp_weight = kp_weight
        self.sdf_weight = sdf_weight

    def forward(
        self,
        logits: torch.Tensor,
        targets: torch.Tensor,
        pred_kp: torch.Tensor,
        gt_kp: torch.Tensor,
        pred_sdf: torch.Tensor,
        gt_sdf: torch.Tensor,
        sample_weights: torch.Tensor,
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        logits_f = logits.float()
        pred_kp_f = pred_kp.float()
        pred_sdf_f = pred_sdf.float()
        sw = sample_weights.float()
        sw_norm = sw / sw.mean().clamp(min=1e-6)

        ce_per = F.cross_entropy(logits_f, targets, weight=self.ce_weights, reduction="none").mean(dim=(1, 2))
        ce = (ce_per * sw_norm).mean()

        probs = F.softmax(logits_f, dim=1)[:, 1:]  # (B, 3, H, W)
        onehot = F.one_hot(targets, num_classes=4).permute(0, 3, 1, 2)[:, 1:].float()

        eps = 1e-5
        inter_s = (probs * onehot).sum(dim=(2, 3))
        denom_s = probs.sum(dim=(2, 3)) + onehot.sum(dim=(2, 3))
        dice_s = (2.0 * inter_s + eps) / (denom_s + eps)
        loss_dice_s_per = 1.0 - (dice_s * self.dice_weights[None, :]).sum(dim=1) / self.dice_weights.sum()
        loss_dice_s = (loss_dice_s_per * sw_norm).mean()

        sw_b = sw_norm.view(-1, 1, 1, 1)
        inter_b = (probs * onehot * sw_b).sum(dim=(0, 2, 3))
        denom_b = ((probs + onehot) * sw_b).sum(dim=(0, 2, 3))
        dice_b = (2.0 * inter_b + eps) / (denom_b + eps)
        loss_dice_b = 1.0 - (dice_b * self.dice_weights).sum() / self.dice_weights.sum()

        # Higher weight on sample-level Dice protects small ES cavities directly!
        loss_dice = 0.65 * loss_dice_s + 0.35 * loss_dice_b

        kp_w = 1.0 + 15.0 * gt_kp
        loss_kp = ((kp_w * (pred_kp_f - gt_kp) ** 2).mean(dim=(1, 2, 3)) * sw_norm).mean()
        loss_sdf = (F.smooth_l1_loss(pred_sdf_f, gt_sdf, beta=0.1, reduction="none").mean(dim=(1, 2, 3)) * sw_norm).mean()

        total = ce + loss_dice + self.kp_weight * loss_kp + self.sdf_weight * loss_sdf
        return total, {
            "ce": float(ce.item()),
            "dice": float(loss_dice.item()),
            "kp": float(loss_kp.item()),
            "sdf": float(loss_sdf.item()),
        }


# =============================================================================
# 6. Leak-Free Validation Loader, Fast Epoch Val & 7-View Safe 2.5D ROI TTA
# =============================================================================
def build_leak_free_val_cine_samples(
    val_cases: List[str],
    images_dir: Path,
    labels_dir: Path,
    camus_dir: Path,
    stage1_val_fg: Dict[str, np.ndarray],
    val_margin: float = 0.35,
) -> List[Dict[str, Any]]:
    """Load 400 official Fold-0 val cases with 7-ch unlabeled cine frames + leak-free ED|ES union ROI.

    STRICT 0% LEAKAGE:
      - Never reads half_sequence_gt.nii.gz for val patients!
      - t_ed / t_es found strictly by matching raw unlabeled 2D image vs raw unlabeled half_sequence.
      - Union ROI box built strictly from cached Stage-1 predicted masks (stage1_val_fg[ED] | [ES]).
    """
    t0 = time.perf_counter()
    pv_to_cids: Dict[Tuple[str, str], List[str]] = {}
    for cid in val_cases:
        _, pid, view, _ = parse_case_id(cid)
        pv_to_cids.setdefault((pid, view), []).append(cid)

    val_samples_by_cid: Dict[str, Dict[str, Any]] = {}
    max_mae = 0.0
    coverages: List[float] = []
    lv_coverages: List[float] = []

    for (pid, view), cids in sorted(pv_to_cids.items()):
        pdir = camus_dir / pid
        seq_img = load_half_sequence_display(pdir / f"{pid}_{view}_half_sequence.nii.gz", is_mask=False)
        T, H, W = seq_img.shape
        stats = compute_sequence_norm_stats(seq_img)
        summary_2ch = compute_temporal_summary_maps(seq_img, stats)  # (2, H, W)
        cfg = read_camus_cfg(pid, view, camus_dir)

        union_fg = np.zeros((H, W), dtype=bool)
        for cid in cids:
            union_fg |= stage1_val_fg[cid].astype(bool)

        box_base = compute_square_roi_box(union_fg, val_margin, val_margin, val_margin, val_margin)

        for cid in cids:
            _, _, _, phase = parse_case_id(cid)
            img_2d = load_display_nifti(images_dir / f"{cid}_0000.nii.gz", is_mask=False)
            gt_2d = load_display_nifti(labels_dir / f"{cid}.nii.gz", is_mask=True)
            hint = int(cfg[phase]) if phase in cfg and cfg[phase].isdigit() else None
            t_idx, mae = find_exact_frame_index(seq_img, img_2d, cfg_hint_1based=hint)
            max_mae = max(max_mae, mae)
            if mae > 1.0:
                raise ValueError(f"Val pixel mismatch on {cid}: mae={mae:.3f}")

            t_indices = select_cine5_indices(t_idx, T, jitter=False)
            raw_5ch = np.stack([seq_img[ti] for ti in t_indices], axis=0)
            imgs_5ch_norm = normalize_frames_with_stats(raw_5ch, stats)
            imgs_7ch_norm = np.concatenate([imgs_5ch_norm, summary_2ch], axis=0)

            sy1, sy2, sx1, sx2 = box_base
            in_roi = np.zeros((H, W), dtype=bool)
            in_roi[max(0, sy1) : min(H, sy2), max(0, sx1) : min(W, sx2)] = True
            gt_fg = gt_2d > 0
            gt_lv = gt_2d == 1
            coverages.append(float(np.count_nonzero(gt_fg & in_roi)) / max(1, int(np.count_nonzero(gt_fg))))
            lv_coverages.append(float(np.count_nonzero(gt_lv & in_roi)) / max(1, int(np.count_nonzero(gt_lv))))

            val_samples_by_cid[cid] = {
                "cid": cid,
                "pid": pid,
                "view": view,
                "phase": phase,
                "t_idx": t_idx,
                "T": T,
                "imgs_7ch_norm": imgs_7ch_norm.astype(np.float16),
                "gt_2d": gt_2d,
                "union_fg": union_fg,
                "val_box": box_base,
            }

    val_samples = [val_samples_by_cid[cid] for cid in val_cases]
    n_below = sum(1 for c in coverages if c < 0.9999)
    n_lv_below = sum(1 for c in lv_coverages if c < 0.9999)
    print(
        f"[Val Cine Preload] 400 val 7-ch frames loaded in {time.perf_counter() - t0:.1f}s | max_match_mae={max_mae:.4f}\n"
        f"[Stage-1 Union Val ROI Check (margin={val_margin:.2f}, 0% GT used)]\n"
        f"  GT 3-Class Coverage: mean={np.mean(coverages)*100:.3f}%, min={np.min(coverages)*100:.2f}%, <100%={n_below}/400\n"
        f"  GT LV Coverage     : mean={np.mean(lv_coverages)*100:.3f}%, min={np.min(lv_coverages)*100:.2f}%, <100%={n_lv_below}/400"
    )
    return val_samples


@torch.no_grad()
def evaluate_native_fast_cine25d(
    model: nn.Module,
    device: torch.device,
    val_samples: List[Dict[str, Any]],
    val_crops_7ch_fp16: np.ndarray,
    batch_size: int = 4,
) -> Dict[str, float]:
    """Fast native-resolution validation using pre-cropped RAM 7-ch ROIs + GPU argmax."""
    model.eval()
    if device.type == "cuda":
        torch.cuda.empty_cache()

    lv_dices: List[float] = []
    myo_dices: List[float] = []
    la_dices: List[float] = []
    es_lvs: List[float] = []
    ch2_lvs: List[float] = []

    N = len(val_samples)
    for start in range(0, N, batch_size):
        end = min(N, start + batch_size)
        x = torch.from_numpy(val_crops_7ch_fp16[start:end].astype(np.float32)).to(device, non_blocking=True)
        with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
            logits = model(x)
        logits_f = logits.float()

        for b_i, idx in enumerate(range(start, end)):
            item = val_samples[idx]
            gt_2d = item["gt_2d"]
            H, W = gt_2d.shape
            sy1, sy2, sx1, sx2 = item["val_box"]
            side = sy2 - sy1

            lg_sq = F.interpolate(
                logits_f[b_i : b_i + 1], size=(side, side), mode="bilinear", align_corners=False
            )[0]
            pred_sq = lg_sq.argmax(dim=0).cpu().numpy().astype(np.uint8)

            seg_2d = np.zeros((H, W), dtype=np.uint8)
            ny1, ny2 = max(0, sy1), min(H, sy2)
            nx1, nx2 = max(0, sx1), min(W, sx2)
            if ny2 > ny1 and nx2 > nx1:
                dy1, dx1 = ny1 - sy1, nx1 - sx1
                seg_2d[ny1:ny2, nx1:nx2] = pred_sq[dy1 : dy1 + (ny2 - ny1), dx1 : dx1 + (nx2 - nx1)]

            lv_d = compute_dice(seg_2d == 1, gt_2d == 1)
            myo_d = compute_dice(seg_2d == 2, gt_2d == 2)
            la_d = compute_dice(seg_2d == 3, gt_2d == 3)
            lv_dices.append(lv_d)
            myo_dices.append(myo_d)
            la_dices.append(la_d)
            if item["phase"] == "ES":
                es_lvs.append(lv_d)
            if item["view"] == "2CH":
                ch2_lvs.append(lv_d)

        del x, logits, logits_f

    if device.type == "cuda":
        torch.cuda.empty_cache()

    lv_m = float(np.mean(lv_dices))
    myo_m = float(np.mean(myo_dices))
    la_m = float(np.mean(la_dices))
    m3 = (lv_m + myo_m + la_m) / 3.0
    return {
        "lv": lv_m,
        "myo": myo_m,
        "la": la_m,
        "mean3": m3,
        "es_lv": float(np.mean(es_lvs)),
        "ch2_lv": float(np.mean(ch2_lvs)),
        "score": 0.70 * lv_m + 0.30 * m3,
    }


@torch.no_grad()
def predict_single_and_tta7_cine25d(
    model: nn.Module,
    device: torch.device,
    imgs_7ch_norm: np.ndarray,
    union_fg: np.ndarray,
    img_size: int = 384,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Run Single-View and 7-View Cardiac-Safe 7-ch 2.5D ROI TTA (NO flipping!)."""
    _, H, W = imgs_7ch_norm.shape
    acc_tta = np.zeros((4, H, W), dtype=np.float32)
    single_probs: Optional[np.ndarray] = None
    valid_union = np.zeros((H, W), dtype=bool)

    imgs_f32 = imgs_7ch_norm.astype(np.float32)
    for v_idx, (margin, angle_deg) in enumerate(ROI_TTA_VIEWS_7):
        box = compute_square_roi_box(union_fg, margin, margin, margin, margin)
        roi_7ch = extract_square_roi_multichannel(imgs_f32, box, out_size=img_size)
        x = torch.from_numpy(roi_7ch)[None].to(device)  # (1, 7, S, S)
        if abs(angle_deg) > 1e-6:
            x = rotate_tensor_2d(x, angle_deg, mode="bilinear")
        with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
            logits = model(x).float()
        probs = F.softmax(logits, dim=1)
        if abs(angle_deg) > 1e-6:
            probs = rotate_tensor_2d(probs, -angle_deg, mode="bilinear", padding_mode="border")
            probs = probs.clamp(min=0.0)
            probs = probs / probs.sum(dim=1, keepdim=True).clamp(min=1e-7)

        full_p, vmask = project_roi_probs_to_native(probs[0], box, (H, W))
        if v_idx == 0:
            single_probs = full_p
        acc_tta += full_p
        valid_union |= vmask

    tta_probs = acc_tta / float(len(ROI_TTA_VIEWS_7))
    tta_probs = tta_probs / np.maximum(tta_probs.sum(axis=0, keepdims=True), 1e-7)
    assert single_probs is not None
    return single_probs, tta_probs, valid_union


def export_cine25d_val_predictions(
    model: nn.Module,
    device: torch.device,
    val_samples: List[Dict[str, Any]],
    images_dir: Path,
    single_dir: Path,
    tta_dir: Path,
    img_size: int = 384,
) -> Dict[str, np.ndarray]:
    """Export 7-ch 2.5D Cine-ROI single-view & 7-view TTA val probability maps (.npz + .nii.gz)."""
    single_dir.mkdir(parents=True, exist_ok=True)
    tta_dir.mkdir(parents=True, exist_ok=True)
    model.eval()
    roi_valid_masks: Dict[str, np.ndarray] = {}

    t0 = time.perf_counter()
    for idx, item in enumerate(val_samples, start=1):
        cid = item["cid"]
        p_single, p_tta, vmask = predict_single_and_tta7_cine25d(
            model, device, item["imgs_7ch_norm"], item["union_fg"], img_size=img_size
        )
        roi_valid_masks[cid] = vmask
        ref_sitk = sitk.ReadImage(str(images_dir / f"{cid}_0000.nii.gz"))

        np.savez_compressed(str(single_dir / f"{cid}.npz"), probabilities=p_single.astype(np.float16))
        save_native_nifti(np.argmax(p_single, axis=0).astype(np.uint8), ref_sitk, str(single_dir / f"{cid}.nii.gz"))

        np.savez_compressed(str(tta_dir / f"{cid}.npz"), probabilities=p_tta.astype(np.float16))
        save_native_nifti(np.argmax(p_tta, axis=0).astype(np.uint8), ref_sitk, str(tta_dir / f"{cid}.nii.gz"))

        if idx % 100 == 0 or idx == len(val_samples):
            print(f"  [2.5D Cine Val 7-TTA Export] {idx:3d}/{len(val_samples)} ({time.perf_counter() - t0:.1f}s)", flush=True)

    return roi_valid_masks


# =============================================================================
# 7. Comprehensive 5-Model Benchmark (2D + 2.5D) + 5-Subfold Nested Patient CV
# =============================================================================
def evaluate_ensemble_combo(
    val_cases: List[str],
    gt_cache: Dict[str, Dict[str, Any]],
    prob_cache: Dict[str, Dict[str, np.ndarray]],
    weights: Dict[str, float],
    roi_valid_masks: Optional[Dict[str, np.ndarray]] = None,
    fusion_mode: str = "arithmetic",
    temps: Optional[Dict[str, float]] = None,
    postprocess: bool = True,
) -> Dict[str, Any]:
    temps = temps or {}
    active = [(k, float(w)) for k, w in weights.items() if float(w) > 0.0]
    w_sum = sum(w for _, w in active)
    active = [(k, w / w_sum) for k, w in active]

    roi_models = {"S2_TTA", "C25D_Single", "C25D_TTA"}
    fullfov_active = [(k, w) for k, w in active if k not in roi_models]
    has_mixed_roi = bool(roi_valid_masks) and bool(fullfov_active) and any(k in roi_models for k, _ in active)
    ff_sum = sum(w for _, w in fullfov_active) if fullfov_active else 1.0

    rows: List[Dict[str, Any]] = []
    by_pv_pred: Dict[Tuple[str, str], Dict[str, Any]] = {}
    by_pv_gt: Dict[Tuple[str, str], Dict[str, Any]] = {}
    multi_cc_count = 0

    for cid in val_cases:
        meta = gt_cache[cid]
        gt_2d = meta["gt_2d"]
        sp_yx = meta["sp_yx"]

        if fusion_mode == "geomean":
            acc = None
            for mname, w in active:
                pm = prob_cache[mname][cid].astype(np.float32)
                lp = np.log(np.clip(pm, 1e-6, 1.0)) / float(temps.get(mname, 1.0))
                acc = (w * lp) if acc is None else (acc + w * lp)
            if has_mixed_roi:
                outside = ~roi_valid_masks[cid]
                if np.any(outside):
                    acc_ff = None
                    for mname, w in fullfov_active:
                        pm = prob_cache[mname][cid].astype(np.float32)
                        lp = np.log(np.clip(pm, 1e-6, 1.0)) / float(temps.get(mname, 1.0))
                        wn = w / ff_sum
                        acc_ff = (wn * lp) if acc_ff is None else (acc_ff + wn * lp)
                    acc[:, outside] = acc_ff[:, outside]
            seg_2d = np.argmax(acc, axis=0).astype(np.uint8)
        else:
            acc = None
            for mname, w in active:
                pm = _temp_scale_probs(prob_cache[mname][cid].astype(np.float32), temps.get(mname, 1.0))
                acc = (w * pm) if acc is None else (acc + w * pm)
            if has_mixed_roi:
                outside = ~roi_valid_masks[cid]
                if np.any(outside):
                    acc_ff = None
                    for mname, w in fullfov_active:
                        pm = _temp_scale_probs(prob_cache[mname][cid].astype(np.float32), temps.get(mname, 1.0))
                        wn = w / ff_sum
                        acc_ff = (wn * pm) if acc_ff is None else (acc_ff + wn * pm)
                    acc[:, outside] = acc_ff[:, outside]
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
        rows.append({
            "case_id": cid, "patient_id": pid, "view": view, "phase": phase,
            "lv_dice": lv_d, "myo_dice": myo_d, "la_dice": la_d,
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
        "worst5": sorted(rows, key=lambda r: r["lv_dice"])[:5],
        "_rows": rows,
    }


def run_5model_benchmark(
    val_cases: List[str],
    labels_dir: Path,
    c25d_single_dir: Path,
    c25d_tta_dir: Path,
    roi_valid_masks: Optional[Dict[str, np.ndarray]],
    meta_info: Dict[str, Any],
) -> None:
    model_dirs = {
        "M1": DEFAULT_M1_VAL,
        "M3": DEFAULT_M3_VAL,
        "TM_TTA": DEFAULT_TM_TTA_PROBS,
        "S2_TTA": DEFAULT_S2_TTA_DIR,
        "C25D_Single": c25d_single_dir,
        "C25D_TTA": c25d_tta_dir,
    }
    orient_modes = {k: detect_orientation_mode(d, val_cases[0], labels_dir, k) for k, d in model_dirs.items()}
    gt_cache, prob_cache = preload_dataset(val_cases, model_dirs, orient_modes, labels_dir)

    configs: List[Tuple[str, Dict[str, float], str, Dict[str, float]]] = [
        ("M1 Only (nnU-Net Std 2D)", {"M1": 1.0}, "arithmetic", {}),
        ("TM_TTA Only (ConvNeXt-S 2D)", {"TM_TTA": 1.0}, "arithmetic", {}),
        ("S2_TTA Only (MaxViT-ROI 2D)", {"S2_TTA": 1.0}, "arithmetic", {}),
        ("C25D_ROI Only (Single-View 2.5D)", {"C25D_Single": 1.0}, "arithmetic", {}),
        ("C25D_ROI Only (7-View TTA 2.5D)", {"C25D_TTA": 1.0}, "arithmetic", {}),
        ("Prev 2D Champion (M1+TM+S2 Eq)", {"M1": 1/3, "TM_TTA": 1/3, "S2_TTA": 1/3}, "arithmetic", {}),
        ("Prev 2D 4-Model (25:15:30:30)", {"M1": 0.25, "M3": 0.15, "TM_TTA": 0.30, "S2_TTA": 0.30}, "arithmetic", {"M3": 1.8}),
        ("2-Model M1 + C25D_TTA (50:50)", {"M1": 0.50, "C25D_TTA": 0.50}, "arithmetic", {}),
        ("2-Model S2_TTA + C25D_TTA (50:50)", {"S2_TTA": 0.50, "C25D_TTA": 0.50}, "arithmetic", {}),
        ("3-Model M1+S2+C25D (Eq)", {"M1": 1/3, "S2_TTA": 1/3, "C25D_TTA": 1/3}, "arithmetic", {}),
        ("4-Model Clean Eq (M1+TM+S2+C25D)", {"M1": 0.25, "TM_TTA": 0.25, "S2_TTA": 0.25, "C25D_TTA": 0.25}, "arithmetic", {}),
        ("4-Model Cine-Boost (20:20:20:40)", {"M1": 0.20, "TM_TTA": 0.20, "S2_TTA": 0.20, "C25D_TTA": 0.40}, "arithmetic", {}),
        ("4-Model Cine-Strong (15:15:20:50)", {"M1": 0.15, "TM_TTA": 0.15, "S2_TTA": 0.20, "C25D_TTA": 0.50}, "arithmetic", {}),
        ("4-Model Cine-Dom (15:10:15:60)", {"M1": 0.15, "TM_TTA": 0.10, "S2_TTA": 0.15, "C25D_TTA": 0.60}, "arithmetic", {}),
        ("4-Model Clean GeoMean (20:20:20:40)", {"M1": 0.20, "TM_TTA": 0.20, "S2_TTA": 0.20, "C25D_TTA": 0.40}, "geomean", {}),
        ("5-Model Balanced (20:10:20:20:30)", {"M1": 0.20, "M3": 0.10, "TM_TTA": 0.20, "S2_TTA": 0.20, "C25D_TTA": 0.30}, "arithmetic", {"M3": 1.8}),
        ("5-Model Cine-Boost (15:10:15:20:40)", {"M1": 0.15, "M3": 0.10, "TM_TTA": 0.15, "S2_TTA": 0.20, "C25D_TTA": 0.40}, "arithmetic", {"M3": 1.8}),
        ("5-Model Cine-Strong (15:5:15:15:50)", {"M1": 0.15, "M3": 0.05, "TM_TTA": 0.15, "S2_TTA": 0.15, "C25D_TTA": 0.50}, "arithmetic", {"M3": 1.8}),
        ("5-Model Cine-Boost GeoMean", {"M1": 0.15, "M3": 0.10, "TM_TTA": 0.15, "S2_TTA": 0.20, "C25D_TTA": 0.40}, "geomean", {"M3": 1.8}),
    ]

    out_all: Dict[str, Any] = {
        "cine25d_meta": meta_info,
        "raw_no_postprocess": {},
        "v2_postprocess": {},
        "nested_cv_check": {},
    }

    for pp_flag, sec_key in [(False, "raw_no_postprocess"), (True, "v2_postprocess")]:
        print(f"\n{'='*122}\n  5-MODEL 2D+2.5D BENCHMARK (Fold 0, N=400, 0% Leakage) | Postprocess={pp_flag}\n{'='*122}")
        print(f"{'Configuration':38s} | {'LV':>6s} | {'Med':>6s} | {'W10%':>6s} | {'MYO':>6s} | {'LA':>6s} | {'Mean3':>6s} | {'4CH':>6s} | {'2CH':>6s} | {'ES':>6s} | {'EF MAE':>6s} | {'ESC':>4s}")
        print("-" * 122)

        per_cfg_rows: Dict[str, List[Dict[str, Any]]] = {}
        for name, w, mode, temps in configs:
            res = evaluate_ensemble_combo(
                val_cases, gt_cache, prob_cache, w,
                roi_valid_masks=roi_valid_masks,
                fusion_mode=mode, temps=temps, postprocess=pp_flag,
            )
            per_cfg_rows[name] = res.pop("_rows")
            out_all[sec_key][name] = res
            ov = res["overall"]
            ef = res["biplane_ef"]
            print(
                f"{name:38s} | {ov['lv_dice']['mean']:.4f} | {ov['lv_dice']['median']:.4f} | "
                f"{ov['worst10_lv_dice']:.4f} | {ov['myo_dice']['mean']:.4f} | {ov['la_dice']['mean']:.4f} | "
                f"{ov['mean3_dice']:.4f} | {res['by_view']['4CH']['mean']:.4f} | {res['by_view']['2CH']['mean']:.4f} | "
                f"{res['by_phase']['ES']['mean']:.4f} | {ef['mae']:5.2f}p | {ef['esc_acc']*100:3.0f}%"
            )

        ens_names = [
            n for n, _, _, _ in configs
            if n.startswith(("2-Model", "3-Model", "4-Model", "5-Model"))
        ]
        val_pids = sorted({parse_case_id(c)[1] for c in val_cases})
        oof_scores: List[float] = []
        chosen_per_fold: List[str] = []
        for f_idx in range(5):
            test_pids = set(val_pids[f_idx::5])
            best_n, best_tr = None, -1.0
            for n in ens_names:
                tr_vals = [r["lv_dice"] for r in per_cfg_rows[n] if r["patient_id"] not in test_pids]
                m_tr = float(np.mean(tr_vals))
                if m_tr > best_tr:
                    best_tr = m_tr
                    best_n = n
            assert best_n is not None
            chosen_per_fold.append(best_n)
            oof_scores.extend([r["lv_dice"] for r in per_cfg_rows[best_n] if r["patient_id"] in test_pids])
        oof_mean = float(np.mean(oof_scores))
        out_all["nested_cv_check"][sec_key] = {
            "oof_lv_dice": oof_mean,
            "chosen_per_subfold": chosen_per_fold,
        }
        print(f"  [Nested 5-Subfold Patient CV ({sec_key})] Unbiased OOF LV Dice = {oof_mean:.4f} | chosen={chosen_per_fold}")

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    out_json = OUTPUT_DIR / "eval_5model_cine25d_fold0.json"
    out_json.write_text(json.dumps(out_all, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nSaved full 5-model 2.5D benchmark -> {out_json}")


# =============================================================================
# 8. Main Training & Evaluation Orchestrator
# =============================================================================
def main() -> None:
    parser = argparse.ArgumentParser(description="Train & evaluate 7-ch 2.5D Cine-Context Heart-ROI model on CAMUS Fold 0.")
    parser.add_argument("--encoder", type=str, default=None, help="Override encoder tag")
    parser.add_argument("--arch", type=str, default=None, choices=["UnetPlusPlus", "Unet"], help="Override decoder arch")
    parser.add_argument("--phase1-epochs", type=int, default=20, help="Phase 1 epochs (ED/ES + intermediate half_sequence)")
    parser.add_argument("--phase2-epochs", type=int, default=8, help="Phase 2 epochs (100%% pure doctor ED/ES fine-tuning)")
    parser.add_argument("--inter-per-epoch", type=int, default=1000, help="Intermediate half_sequence frames sampled per Phase-1 epoch")
    parser.add_argument("--inter-weight", type=float, default=0.70, help="Loss weight for intermediate frames")
    parser.add_argument("--es-weight", type=float, default=1.30, help="Loss weight for ES frames vs 1.0 for ED")
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--grad-accum", type=int, default=2)
    parser.add_argument("--img-size", type=int, default=384)
    parser.add_argument("--val-margin", type=float, default=0.35)
    parser.add_argument("--lr-enc", type=float, default=1.0e-4)
    parser.add_argument("--lr-dec", type=float, default=4.0e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-2)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--camus-dir", type=Path, default=CAMUS_NIFTI_DIR)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--eval-only", action="store_true", help="Skip training and evaluate best checkpoint")
    args = parser.parse_args()

    total_epochs = args.phase1_epochs + args.phase2_epochs
    seed_everything(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"=== 7-Ch 2.5D Cine-Context Heart-ROI Model (Fold 0, 0% Leakage) | Device: {device} ===")
    if device.type == "cuda":
        print(f"    GPU: {torch.cuda.get_device_name(0)} ({torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB)")

    args.out_dir.mkdir(parents=True, exist_ok=True)
    c25d_single_dir = args.out_dir / "val_probs_fold0_single"
    c25d_tta_dir = args.out_dir / "val_probs_fold0_tta7"
    best_ckpt_path = args.out_dir / "best_cine25d_roi_fold0.pth"
    last_ckpt_path = args.out_dir / "last_cine25d_roi_fold0.pth"
    log_csv_path = args.out_dir / "train_log.csv"
    seq_cache_dir = args.out_dir / "seq_cache"

    # 1. Load & Verify Fold 0 Split (strictly splits_final.json!)
    splits = json.loads(SPLITS_PATH.read_text(encoding="utf-8"))
    train_cases: List[str] = sorted(splits[0]["train"])
    val_cases: List[str] = sorted(splits[0]["val"])
    train_pids = {parse_case_id(c)[1] for c in train_cases}
    val_pids = {parse_case_id(c)[1] for c in val_cases}
    assert len(train_pids & val_pids) == 0, "Patient leakage detected!"
    print(f"[Split Check] Train: {len(train_cases)} ED/ES ({len(train_pids)} pts) | Val: {len(val_cases)} ED/ES ({len(val_pids)} pts) | Overlap: 0")

    images_dir = RAW_DIR / "imagesTr"
    labels_dir = RAW_DIR / "labelsTr"

    # 2. Load 100% Leak-Free Stage-1 Val ROI foreground masks
    s1_fg_cache_path = STAGE2_OUT_DIR / "stage1_val_fg_cache.npz"
    if s1_fg_cache_path.exists():
        with np.load(str(s1_fg_cache_path)) as zf:
            stage1_val_fg = {cid: zf[cid].astype(bool) for cid in val_cases}
        print(f"[Stage-1 Val ROI] Reusing leak-free Stage-1 masks ({len(stage1_val_fg)} cases) from {s1_fg_cache_path}")
    else:
        s1_dirs = {"M1": DEFAULT_M1_VAL, "M3": DEFAULT_M3_VAL, "TM_TTA": DEFAULT_TM_TTA_PROBS}
        s1_orients = {k: detect_orientation_mode(d, val_cases[0], labels_dir, k) for k, d in s1_dirs.items()}
        gt_cache_val, prob_cache_s1 = preload_dataset(val_cases, s1_dirs, s1_orients, labels_dir)
        stage1_val_fg = build_leak_free_stage1_val_masks(val_cases, prob_cache_s1, gt_cache_val, val_margin=args.val_margin)
        del prob_cache_s1

    # 3. Preload 400 Val 7-Ch Cine Samples (strictly unlabeled half_sequence + Stage-1 union ROI)
    val_samples = build_leak_free_val_cine_samples(
        val_cases, images_dir, labels_dir, args.camus_dir, stage1_val_fg, val_margin=args.val_margin
    )

    meta_info: Dict[str, Any] = {}

    if not args.eval_only:
        # 4. Build / Load Fast Uncompressed Fold-0 Train Half-Sequence Cache
        train_sequences = build_or_load_train_seq_cache(
            train_cases, images_dir, labels_dir, args.camus_dir, seq_cache_dir
        )

        # Pre-crop all 400 val 7-ch ROIs once into RAM (~825 MB fp16) -> ~3s epoch validation!
        val_crops_7ch_fp16 = np.stack(
            [
                extract_square_roi_multichannel(
                    item["imgs_7ch_norm"].astype(np.float32), item["val_box"], out_size=args.img_size
                ).astype(np.float16)
                for item in val_samples
            ],
            axis=0,
        )
        print(f"[Val Crops RAM] Pre-cropped {val_crops_7ch_fp16.shape} fp16 ({val_crops_7ch_fp16.nbytes / 1e6:.0f} MB)")

        train_ds = Cine25DTrainDataset(
            sequences=train_sequences,
            img_size=args.img_size,
            inter_per_epoch=args.inter_per_epoch,
            inter_weight=args.inter_weight,
            es_weight=args.es_weight,
            phase2_finetune=False,
            seed=args.seed,
        )

        # 5. Build & Dry-Run Verify 7-Ch 2.5D Model
        model, encoder_name, arch_name, used_gc = build_verified_cine25d_model(
            preferred_encoder=args.encoder,
            preferred_arch=args.arch,
            img_size=args.img_size,
            device=device,
            test_batch_size=args.batch_size,
        )
        ema_helper = ModelEMA(model, decay=0.994)
        criterion = WeightedCineCompositeLoss(lv_weight=1.45, kp_weight=0.40, sdf_weight=0.28).to(device)

        enc_params, dec_params = [], []
        for pname, param in model.named_parameters():
            if not param.requires_grad:
                continue
            if "seg_model.encoder" in pname:
                enc_params.append(param)
            else:
                dec_params.append(param)
        optimizer = torch.optim.AdamW(
            [
                {"params": enc_params, "lr": args.lr_enc},
                {"params": dec_params, "lr": args.lr_dec},
            ],
            weight_decay=args.weight_decay,
        )
        scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda"))

        def set_epoch_lr(ep: int) -> float:
            warmup = 2
            if ep <= warmup:
                scale = float(ep) / float(warmup)
            else:
                prog = float(ep - warmup) / float(max(1, total_epochs - warmup))
                scale = 0.01 + 0.99 * 0.5 * (1.0 + math.cos(math.pi * prog))
            optimizer.param_groups[0]["lr"] = args.lr_enc * scale
            optimizer.param_groups[1]["lr"] = args.lr_dec * scale
            return optimizer.param_groups[0]["lr"]

        best_lv = -1.0
        best_score = -1.0
        best_ep = 0
        best_is_ema = False

        print(
            f"\n[Training Start] 7-Ch 2.5D Cine-ROI: {encoder_name} + {arch_name} | "
            f"Phase1={args.phase1_epochs}ep (1600 ED/ES + {args.inter_per_epoch} inter, ES_w={args.es_weight}) + "
            f"Phase2={args.phase2_epochs}ep (1600 pure ED/ES) | bs={args.batch_size} x accum={args.grad_accum}",
            flush=True,
        )
        t_train_start = time.perf_counter()

        with log_csv_path.open("w", newline="", encoding="utf-8") as f_csv:
            writer = csv.writer(f_csv)
            writer.writerow([
                "epoch", "phase", "n_samples", "lr_enc", "loss_total", "loss_ce", "loss_dice",
                "loss_kp", "loss_sdf", "val_lv", "val_myo", "val_la", "val_mean3",
                "val_es_lv", "val_2ch_lv", "ema_lv", "ema_mean3", "best_lv", "sec",
            ])

            for epoch in range(1, total_epochs + 1):
                t_ep = time.perf_counter()
                is_p2 = epoch > args.phase1_epochs
                train_ds.set_epoch(epoch, phase2_finetune=is_p2)

                train_loader = DataLoader(
                    train_ds,
                    batch_size=args.batch_size,
                    shuffle=False,
                    num_workers=args.workers,
                    pin_memory=(device.type == "cuda"),
                    drop_last=True,
                    worker_init_fn=WorkerInitFn(args.seed + epoch * 101),
                )

                lr_now = set_epoch_lr(epoch)
                model.train()
                optimizer.zero_grad(set_to_none=True)

                sum_tot = sum_ce = sum_dice = sum_kp = sum_sdf = 0.0
                n_steps = len(train_loader)

                for step, (imgs, msks, kps, sdfs, sws) in enumerate(train_loader, start=1):
                    imgs = imgs.to(device, non_blocking=True)
                    msks = msks.to(device, non_blocking=True)
                    kps = kps.to(device, non_blocking=True)
                    sdfs = sdfs.to(device, non_blocking=True)
                    sws = sws.to(device, non_blocking=True)

                    with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
                        logits, pred_kp, pred_sdf = model(imgs)
                        loss, parts = criterion(logits, msks, pred_kp, kps, pred_sdf, sdfs, sws)
                        loss_scaled = loss / float(args.grad_accum)

                    scaler.scale(loss_scaled).backward()
                    if step % args.grad_accum == 0 or step == n_steps:
                        scaler.unscale_(optimizer)
                        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=2.0)
                        scaler.step(optimizer)
                        scaler.update()
                        optimizer.zero_grad(set_to_none=True)
                        ema_helper.update(model)

                    sum_tot += float(loss.item())
                    sum_ce += parts["ce"]
                    sum_dice += parts["dice"]
                    sum_kp += parts["kp"]
                    sum_sdf += parts["sdf"]

                    if epoch <= 2 and (step in (20, 150, 300, 450, 600) or step == n_steps):
                        cur_vram = (torch.cuda.max_memory_allocated() / (1024 ** 3)) if device.type == "cuda" else 0.0
                        print(
                            f"  [Ep {epoch:02d}] step {step:3d}/{n_steps} | loss={sum_tot/step:.4f} | "
                            f"{time.perf_counter() - t_ep:.1f}s | peakVRAM={cur_vram:.2f}GB",
                            flush=True,
                        )

                eval_ema = epoch >= 4
                eval_raw = (not eval_ema) or (epoch % 4 == 0) or is_p2 or (epoch == total_epochs)

                val_raw = (
                    evaluate_native_fast_cine25d(model, device, val_samples, val_crops_7ch_fp16, batch_size=4)
                    if eval_raw
                    else {"lv": 0.0, "myo": 0.0, "la": 0.0, "mean3": 0.0, "es_lv": 0.0, "ch2_lv": 0.0, "score": -1.0}
                )
                val_ema = (
                    evaluate_native_fast_cine25d(ema_helper.ema, device, val_samples, val_crops_7ch_fp16, batch_size=4)
                    if eval_ema
                    else {"lv": 0.0, "myo": 0.0, "la": 0.0, "mean3": 0.0, "es_lv": 0.0, "ch2_lv": 0.0, "score": -1.0}
                )

                if val_ema["score"] >= val_raw["score"] and eval_ema:
                    cand_metrics = val_ema
                    cand_state = ema_helper.ema.state_dict()
                    cand_is_ema = True
                else:
                    cand_metrics = val_raw
                    cand_state = model.state_dict()
                    cand_is_ema = False

                marker = ""
                if cand_metrics["lv"] > best_lv + 1e-6 or (
                    abs(cand_metrics["lv"] - best_lv) <= 1e-6 and cand_metrics["score"] > best_score
                ):
                    best_lv = cand_metrics["lv"]
                    best_score = cand_metrics["score"]
                    best_ep = epoch
                    best_is_ema = cand_is_ema
                    torch.save(
                        {
                            "state_dict": cand_state,
                            "encoder_name": encoder_name,
                            "arch_name": arch_name,
                            "in_channels": IN_CHANNELS,
                            "img_size": args.img_size,
                            "val_margin": args.val_margin,
                            "epoch": epoch,
                            "is_ema": cand_is_ema,
                            "val_metrics": cand_metrics,
                        },
                        best_ckpt_path,
                    )
                    marker = f" *BEST({'EMA' if cand_is_ema else 'RAW'})*"

                if epoch == total_epochs:
                    torch.save(
                        {
                            "state_dict": ema_helper.ema.state_dict(),
                            "encoder_name": encoder_name,
                            "arch_name": arch_name,
                            "in_channels": IN_CHANNELS,
                            "img_size": args.img_size,
                            "val_margin": args.val_margin,
                            "epoch": epoch,
                            "is_ema": True,
                            "val_metrics": val_ema,
                        },
                        last_ckpt_path,
                    )

                ep_sec = time.perf_counter() - t_ep
                disp = val_ema if eval_ema else val_raw
                writer.writerow([
                    epoch, "P2_EDES" if is_p2 else "P1_SEQ", len(train_ds), f"{lr_now:.6e}",
                    f"{sum_tot/n_steps:.4f}", f"{sum_ce/n_steps:.4f}", f"{sum_dice/n_steps:.4f}",
                    f"{sum_kp/n_steps:.4f}", f"{sum_sdf/n_steps:.4f}",
                    f"{val_raw['lv']:.5f}", f"{val_raw['myo']:.5f}", f"{val_raw['la']:.5f}",
                    f"{val_raw['mean3']:.5f}", f"{disp['es_lv']:.5f}", f"{disp['ch2_lv']:.5f}",
                    f"{val_ema['lv']:.5f}", f"{val_ema['mean3']:.5f}", f"{best_lv:.5f}", f"{ep_sec:.1f}",
                ])
                f_csv.flush()

                eta_min = ((total_epochs - epoch) * ((time.perf_counter() - t_train_start) / epoch)) / 60.0
                tag = "P2" if is_p2 else "P1"
                print(
                    f"Ep {epoch:02d}/{total_epochs:02d} [{tag}] | loss={sum_tot/n_steps:.4f} | "
                    f"Raw LV={val_raw['lv']:.4f} | EMA LV={val_ema['lv']:.4f} M3={val_ema['mean3']:.4f} "
                    f"(ES={disp['es_lv']:.4f}, 2CH={disp['ch2_lv']:.4f}) | "
                    f"{ep_sec:.1f}s (ETA {eta_min:.1f}m){marker}",
                    flush=True,
                )

        total_min = (time.perf_counter() - t_train_start) / 60.0
        print(f"\n[Training Complete] Total {total_min:.1f} min | Best Ep {best_ep} ({'EMA' if best_is_ema else 'RAW'}) LV={best_lv:.4f}")
        meta_info = {
            "encoder_name": encoder_name,
            "arch_name": arch_name,
            "in_channels": IN_CHANNELS,
            "img_size": args.img_size,
            "val_margin": args.val_margin,
            "phase1_epochs": args.phase1_epochs,
            "phase2_epochs": args.phase2_epochs,
            "inter_per_epoch": args.inter_per_epoch,
            "es_weight": args.es_weight,
            "best_epoch": best_ep,
            "best_is_ema": best_is_ema,
            "best_single_lv": best_lv,
            "train_minutes": round(total_min, 2),
            "grad_checkpointing": used_gc,
        }
        del train_sequences, train_ds, val_crops_7ch_fp16, model, ema_helper, optimizer
        if device.type == "cuda":
            torch.cuda.empty_cache()

    # 6. Load Best Checkpoint -> Run 7-View Safe 2.5D ROI TTA -> Run Full 5-Model Benchmark
    if not best_ckpt_path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {best_ckpt_path}")

    ckpt = torch.load(str(best_ckpt_path), map_location=device, weights_only=False)
    enc_ckpt = ckpt["encoder_name"]
    arch_ckpt = ckpt.get("arch_name", "UnetPlusPlus")
    in_ch_ckpt = int(ckpt.get("in_channels", IN_CHANNELS))
    img_size_ckpt = int(ckpt.get("img_size", args.img_size))
    if not meta_info:
        meta_info = {
            "encoder_name": enc_ckpt,
            "arch_name": arch_ckpt,
            "in_channels": in_ch_ckpt,
            "img_size": img_size_ckpt,
            "best_epoch": ckpt.get("epoch"),
            "best_is_ema": ckpt.get("is_ema"),
            "val_metrics": ckpt.get("val_metrics"),
        }

    eval_model = Cine25DHybridMTLNet(
        encoder_name=enc_ckpt,
        arch_name=arch_ckpt,
        in_channels=in_ch_ckpt,
        pretrained=False,
        use_mtl=True,
    ).to(device)
    eval_model.load_state_dict(ckpt["state_dict"], strict=True)
    eval_model.eval()
    print(f"\n[Loaded Best Checkpoint] {best_ckpt_path.name} ({enc_ckpt} + {arch_ckpt}, {in_ch_ckpt}ch, ep={ckpt.get('epoch')}, ema={ckpt.get('is_ema')})")

    roi_valid_masks = export_cine25d_val_predictions(
        eval_model, device, val_samples, images_dir, c25d_single_dir, c25d_tta_dir, img_size=img_size_ckpt
    )
    del eval_model, val_samples
    if device.type == "cuda":
        torch.cuda.empty_cache()

    run_5model_benchmark(val_cases, labels_dir, c25d_single_dir, c25d_tta_dir, roi_valid_masks, meta_info)


if __name__ == "__main__":
    main()
