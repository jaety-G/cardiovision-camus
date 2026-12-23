#!/usr/bin/env python3
"""4th Heterogeneous Model: 2-Stage Heart-ROI Crop (384x384, ~2.5x Zoom)
CoAtNet-2 (Hybrid Conv + Relative Self-Attention) + UNet++ + scSE + Anatomical MTL.

100% Leak-Free Fold 0 Pipeline (same splits_final.json: 1,600 train / 400 val):
  1. Stage-1 Val ROI BBox is computed EXCLUSIVELY from cached Stage-1 Fold 0 ensemble
     predictions (M1 + M3 + TM_TTA, Calib T_M3=1.8, 35:25:40, v2 postproc) — ZERO GT used!
  2. Training ROI BBox uses GT foreground (LV+MYO+LA) + strong independent 4-side margin
     jitter [0.18, 0.58] + center shift +/-8% to eliminate train/val crop distribution shift.
  3. Z-score normalization is applied on the FULL image BEFORE cropping (crop-invariant scale).
  4. Cardiac-safe augmentations ONLY (STRICTLY NO horizontal/vertical flip, NO inverted gamma).
  5. Hybrid Conv+Transformer encoder (tu-coatnet_rmlp_2_rw_384.sw_in12k_ft_in1k, auto-fallback
     to tu-maxvit_small_tf_384.in1k -> tu-convnext_small.fb_in22k_ft_in1k_384) + UNet++ + scSE
     + Training-only Anatomical MTL heads (3-Keypoint Heatmap + LV Signed Distance Field).
  6. Trains 60 epochs (~45 min on RTX 4060 8GB, FP16 AMP, bs=4 x accum=2, Model EMA),
     validating every epoch at native full resolution using the leak-free Stage-1 Val ROI.
  7. Automatically runs 5-View Multi-Crop/Multi-Angle Cardiac-Safe ROI TTA on all 400 Fold 0
     val cases, saves float16 .npz + .nii.gz, and runs the full 4-Model Ensemble Benchmark
     (including Raw 0% PP, v2 PP, Biplane Simpson EF, and 5-subfold nested CV check).

Usage (inside WSL with ~/venv_camus activated):
    source ~/venv_camus/bin/activate
    python /home/ayu/bootcamp/training/train_stage2_roi.py

Re-run TTA + 4-Model Benchmark only (after training):
    python /home/ayu/bootcamp/training/train_stage2_roi.py --eval-only
"""

from __future__ import annotations

import argparse
import copy
import csv
import json
import math
import os
import random
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import torch

# Python 3.14 / PyTorch 2.16 compatibility guard (must precede smp / timm imports)
if not hasattr(torch.jit, "interface"):
    torch.jit.interface = lambda x: x

import nibabel as nib
import numpy as np
import segmentation_models_pytorch as smp
import SimpleITK as sitk
import torch.nn as nn
import torch.nn.functional as F
from scipy import ndimage as ndi
from torch.utils.data import DataLoader, Dataset

_HERE = Path(__file__).resolve().parent
_ROOT = _HERE.parent
_WEB_DIR = _ROOT / "web"
_TM_DIR = _ROOT / "teammate_handoff"
for _p in (_HERE, _WEB_DIR, _TM_DIR):
    if _p.is_dir() and str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from eval_lv import parse_case_id, summarize_values
from eval_step1_tta_calib import DEFAULT_TM_TTA_PROBS, _temp_scale_probs
from eval_team_ensemble import (
    DEFAULT_M1_VAL,
    DEFAULT_M3_VAL,
    OUTPUT_DIR,
    RAW_DIR,
    SPLITS_PATH,
    detect_orientation_mode,
    preload_dataset,
)
from infer_fullfov_mtl import save_native_nifti
from lv_metrics import (
    classify_ef_esc2021,
    compute_biplane_ef,
    compute_dice,
    compute_lv_frame_metrics,
    nifti_slice_to_display,
    postprocess_lv_segmentation,
)

DEFAULT_OUT_DIR = _ROOT / "stage2_roi_fold0"
DEFAULT_S2_SINGLE_DIR = DEFAULT_OUT_DIR / "val_probs_fold0_single"
DEFAULT_S2_TTA_DIR = DEFAULT_OUT_DIR / "val_probs_fold0_tta5"

ENCODER_CANDIDATES: List[str] = [
    "tu-maxvit_tiny_tf_384.in1k",
    "tu-maxvit_small_tf_384.in1k",
    "tu-convnext_small.fb_in22k_ft_in1k_384",
    "tu-coatnet_rmlp_2_rw_384.sw_in12k_ft_in1k",
]

# 5-View Cardiac-Safe Multi-Crop + Small-Rotation ROI TTA (all 384x384, NO flip!)
ROI_TTA_VIEWS: List[Tuple[float, float]] = [
    (0.35, 0.0),   # Base Stage-2 ROI margin
    (0.35, -5.0),  # Slight CCW probe tilt
    (0.35, +5.0),  # Slight CW probe tilt
    (0.25, 0.0),   # Tighter 2.8x zoom (sharper ES/apex detail)
    (0.45, 0.0),   # Wider context zoom (stabilizes LA/annulus boundary)
]


# =============================================================================
# 1. Reproducibility & Geometry Helpers
# =============================================================================
def seed_everything(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    if torch.cuda.is_available():
        torch.backends.cudnn.benchmark = True
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        if hasattr(torch, "set_float32_matmul_precision"):
            torch.set_float32_matmul_precision("high")


def load_display_nifti(path: Path, is_mask: bool = False) -> np.ndarray:
    nii = nib.load(str(path))
    raw = nii.get_fdata()
    sl = raw[..., 0] if raw.ndim == 3 else raw
    disp = nifti_slice_to_display(sl)
    if is_mask:
        return np.ascontiguousarray(np.rint(disp), dtype=np.uint8)
    return np.ascontiguousarray(disp, dtype=np.float32)


def normalize_full_image(img_2d: np.ndarray) -> np.ndarray:
    """Z-score normalize on the FULL ultrasound frame BEFORE ROI cropping."""
    im = img_2d.astype(np.float32, copy=False)
    return (im - float(im.mean())) / (float(im.std()) + 1e-8)


def compute_square_roi_box(
    fg_mask: np.ndarray,
    margin_top: float,
    margin_bot: float,
    margin_left: float,
    margin_right: float,
    shift_y_frac: float = 0.0,
    shift_x_frac: float = 0.0,
) -> Tuple[int, int, int, int]:
    """Compute aspect-preserving square ROI box (sy1, sy2, sx1, sx2) around foreground mask.

    Coordinates may extend slightly outside [0, H) or [0, W); extract_square_roi() pads
    cleanly with zeros and project_roi_probs_to_native() inverts the exact valid overlap.
    """
    H, W = fg_mask.shape
    ys, xs = np.where(fg_mask)
    if ys.size < 10:
        side = max(H, W)
        sy1 = (H - side) // 2
        sx1 = (W - side) // 2
        return sy1, sy1 + side, sx1, sx1 + side

    by1, by2 = int(ys.min()), int(ys.max()) + 1
    bx1, bx2 = int(xs.min()), int(xs.max()) + 1
    bh = max(16.0, float(by2 - by1))
    bw = max(16.0, float(bx2 - bx1))

    dy = shift_y_frac * bh
    dx = shift_x_frac * bw

    ry1 = by1 - margin_top * bh + dy
    ry2 = by2 + margin_bot * bh + dy
    rx1 = bx1 - margin_left * bw + dx
    rx2 = bx2 + margin_right * bw + dx

    cy = 0.5 * (ry1 + ry2)
    cx = 0.5 * (rx1 + rx2)
    side = max(ry2 - ry1, rx2 - rx1, 64.0)
    side = min(side, float(max(H, W)) * 1.15)
    side_int = max(32, int(round(side)))

    sy1 = int(round(cy - side_int / 2.0))
    sx1 = int(round(cx - side_int / 2.0))
    return sy1, sy1 + side_int, sx1, sx1 + side_int


def extract_square_roi(
    arr_2d: np.ndarray,
    box: Tuple[int, int, int, int],
    out_size: int = 384,
    is_mask: bool = False,
) -> np.ndarray:
    """Extract square ROI with zero-padding outside frame bounds and resize to (out_size, out_size)."""
    H, W = arr_2d.shape
    sy1, sy2, sx1, sx2 = box
    side = sy2 - sy1
    crop = np.zeros((side, side), dtype=arr_2d.dtype)

    ny1, ny2 = max(0, sy1), min(H, sy2)
    nx1, nx2 = max(0, sx1), min(W, sx2)
    if ny2 > ny1 and nx2 > nx1:
        dy1, dx1 = ny1 - sy1, nx1 - sx1
        crop[dy1 : dy1 + (ny2 - ny1), dx1 : dx1 + (nx2 - nx1)] = arr_2d[ny1:ny2, nx1:nx2]

    t = torch.from_numpy(crop.astype(np.float32))[None, None]
    if is_mask:
        r = F.interpolate(t, size=(out_size, out_size), mode="nearest")[0, 0].numpy().astype(np.uint8)
    else:
        r = F.interpolate(t, size=(out_size, out_size), mode="bilinear", align_corners=False)[0, 0].numpy().astype(np.float32)
    return r


def project_roi_probs_to_native(
    probs_roi: torch.Tensor,
    box: Tuple[int, int, int, int],
    native_hw: Tuple[int, int],
) -> Tuple[np.ndarray, np.ndarray]:
    """Project (4, S, S) ROI Softmax probabilities back onto native (4, H, W) canvas.

    Returns:
        full_probs: (4, H, W) float32 (background=[1,0,0,0] outside ROI)
        valid_mask: (H, W) bool indicating pixels inside the Stage-2 ROI box
    """
    H, W = native_hw
    sy1, sy2, sx1, sx2 = box
    side = sy2 - sy1

    p_sq = F.interpolate(
        probs_roi[None].float(), size=(side, side), mode="bilinear", align_corners=False
    )[0].cpu().numpy().astype(np.float32)

    full_probs = np.zeros((4, H, W), dtype=np.float32)
    full_probs[0] = 1.0
    valid_mask = np.zeros((H, W), dtype=bool)

    ny1, ny2 = max(0, sy1), min(H, sy2)
    nx1, nx2 = max(0, sx1), min(W, sx2)
    if ny2 > ny1 and nx2 > nx1:
        dy1, dx1 = ny1 - sy1, nx1 - sx1
        p_patch = p_sq[:, dy1 : dy1 + (ny2 - ny1), dx1 : dx1 + (nx2 - nx1)]
        p_patch = np.clip(p_patch, 0.0, 1.0)
        p_sum = np.maximum(p_patch.sum(axis=0, keepdims=True), 1e-7)
        full_probs[:, ny1:ny2, nx1:nx2] = p_patch / p_sum
        valid_mask[ny1:ny2, nx1:nx2] = True

    return full_probs, valid_mask


def rotate_tensor_2d(
    x: torch.Tensor,
    angle_deg: float,
    mode: str = "bilinear",
    padding_mode: str = "zeros",
) -> torch.Tensor:
    """Rotate (B, C, H, W) tensor around center by angle_deg."""
    if abs(angle_deg) < 1e-6:
        return x
    rad = math.radians(angle_deg)
    c, s = math.cos(rad), math.sin(rad)
    theta = torch.tensor(
        [[[c, -s, 0.0], [s, c, 0.0]]], dtype=x.dtype, device=x.device
    ).expand(x.shape[0], -1, -1)
    grid = F.affine_grid(theta, size=x.size(), align_corners=False)
    return F.grid_sample(x, grid, mode=mode, padding_mode=padding_mode, align_corners=False)


# =============================================================================
# 2. Anatomical MTL Targets (3-Keypoint Heatmap + LV Signed Distance Field)
# =============================================================================
def _gaussian_heatmap(H: int, W: int, cy: float, cx: float, sigma: float = 7.0) -> np.ndarray:
    yy = np.arange(H, dtype=np.float32)[:, None]
    xx = np.arange(W, dtype=np.float32)[None, :]
    d2 = (yy - cy) ** 2 + (xx - cx) ** 2
    return np.exp(-d2 / (2.0 * sigma * sigma)).astype(np.float32)


def build_anatomical_mtl_targets(mask_2d: np.ndarray, kp_sigma: float = 7.0, sdf_outer_clip: float = 40.0) -> Tuple[np.ndarray, np.ndarray]:
    """Generate (3, H, W) keypoint heatmaps [Apex, Mitral-L, Mitral-R] and (1, H, W) LV SDF in [-1, 1]."""
    H, W = mask_2d.shape
    lv = mask_2d == 1
    la = mask_2d == 3

    heatmaps = np.zeros((3, H, W), dtype=np.float32)
    sdf = np.full((1, H, W), -1.0, dtype=np.float32)

    lv_ys, lv_xs = np.where(lv)
    if lv_ys.size < 15:
        return heatmaps, sdf

    # 1. Mitral Annulus Endpoints (LV-LA interface preferred; bottom LV fallback)
    la_dil = ndi.binary_dilation(la, iterations=2) if np.any(la) else np.zeros_like(lv)
    inter = lv & la_dil
    iy, ix = np.where(inter)
    if iy.size < 4:
        y_cut = float(np.percentile(lv_ys, 85))
        bot = lv_ys >= y_cut
        iy, ix = lv_ys[bot], lv_xs[bot]

    if iy.size >= 2:
        order = np.argsort(ix)
        k_end = max(1, min(5, iy.size // 5))
        ml_y, ml_x = float(np.mean(iy[order[:k_end]])), float(np.mean(ix[order[:k_end]]))
        mr_y, mr_x = float(np.mean(iy[order[-k_end:]])), float(np.mean(ix[order[-k_end:]]))
    else:
        ml_y = mr_y = float(np.mean(lv_ys))
        ml_x = mr_x = float(np.mean(lv_xs))

    mc_y = 0.5 * (ml_y + mr_y)
    mc_x = 0.5 * (ml_x + mr_x)

    # 2. Apex: LV pixel farthest from Mitral center
    dists2 = (lv_ys.astype(np.float32) - mc_y) ** 2 + (lv_xs.astype(np.float32) - mc_x) ** 2
    top_k = max(1, min(8, lv_ys.size // 20))
    far_idx = np.argpartition(dists2, -top_k)[-top_k:]
    ap_y = float(np.mean(lv_ys[far_idx]))
    ap_x = float(np.mean(lv_xs[far_idx]))

    heatmaps[0] = _gaussian_heatmap(H, W, ap_y, ap_x, sigma=kp_sigma)
    heatmaps[1] = _gaussian_heatmap(H, W, ml_y, ml_x, sigma=kp_sigma)
    heatmaps[2] = _gaussian_heatmap(H, W, mr_y, mr_x, sigma=kp_sigma)

    # 3. Signed Distance Field for LV cavity: +inside (0..+1], -outside [-1..0]
    d_in = ndi.distance_transform_edt(lv).astype(np.float32)
    d_out = ndi.distance_transform_edt(~lv).astype(np.float32)
    max_in = max(float(d_in.max()), 1.0)
    sdf_2d = np.where(lv, d_in / max_in, -np.clip(d_out / sdf_outer_clip, 0.0, 1.0))
    sdf[0] = sdf_2d.astype(np.float32)
    return heatmaps, sdf


# =============================================================================
# 3. Cardiac-Safe Ultrasound ROI Dataset
# =============================================================================
class WorkerInitFn:
    """Top-level pickleable DataLoader worker initializer (Python 3.14 forkserver safe)."""

    def __init__(self, base_seed: int = 42):
        self.base_seed = int(base_seed)

    def __call__(self, worker_id: int) -> None:
        s = self.base_seed + int(worker_id) * 1009
        random.seed(s)
        np.random.seed(s)
        torch.set_num_threads(1)


class Stage2CardiacROIDataset(Dataset):
    """Lightweight path-based dataset (avoids multi-GB pickle overhead under Python 3.14 forkserver)."""

    def __init__(
        self,
        entries: List[Dict[str, Any]],
        img_size: int = 384,
        is_train: bool = True,
    ):
        self.entries = entries
        self.img_size = img_size
        self.is_train = is_train

    def __len__(self) -> int:
        return len(self.entries)

    def _augment_roi(self, img: np.ndarray, mask: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Cardiac-safe ultrasound augmentations: STRICTLY NO flip, NO inverted gamma."""
        # 1. Rotation (+/- 20 deg, p=0.75)
        if random.random() < 0.75:
            angle = random.uniform(-20.0, 20.0)
            img_t = torch.from_numpy(img)[None, None]
            msk_t = torch.from_numpy(mask.astype(np.float32))[None, None]
            img = rotate_tensor_2d(img_t, angle, mode="bilinear", padding_mode="zeros")[0, 0].numpy()
            mask = np.rint(
                rotate_tensor_2d(msk_t, angle, mode="nearest", padding_mode="zeros")[0, 0].numpy()
            ).astype(np.uint8)

        # 2. Brightness & Contrast (p=0.55)
        if random.random() < 0.55:
            scale = random.uniform(0.75, 1.30)
            shift = random.uniform(-0.18, 0.18)
            img = img * scale + shift

        # 3. Non-inverted Gamma (p=0.35) — preserves dark cavity / bright myocardium polarity
        if random.random() < 0.35:
            lo, hi = float(img.min()), float(img.max())
            if hi - lo > 1e-4:
                gamma = random.uniform(0.72, 1.38)
                u = np.clip((img - lo) / (hi - lo), 0.0, 1.0)
                img = (u ** gamma) * (hi - lo) + lo

        # 4. Ultrasound Acoustic Shadow / Soft Attenuation Patch (p=0.20)
        if random.random() < 0.20:
            H, W = img.shape
            ph = random.randint(H // 8, H // 3)
            pw = random.randint(W // 8, W // 3)
            py = random.randint(0, H - ph)
            px = random.randint(0, W - pw)
            atten = random.uniform(0.40, 0.75)
            # Soft cosine window to avoid hard artificial edges
            wy = np.sin(np.linspace(0.0, math.pi, ph, dtype=np.float32))[:, None]
            wx = np.sin(np.linspace(0.0, math.pi, pw, dtype=np.float32))[None, :]
            blend = 1.0 - (1.0 - atten) * (wy * wx)
            img = img.copy()
            img[py : py + ph, px : px + pw] *= blend

        # 5. Mild Gaussian Blur (p=0.25)
        if random.random() < 0.25:
            sigma = random.uniform(0.4, 1.05)
            img = ndi.gaussian_filter(img, sigma=sigma).astype(np.float32)

        # 6. Low-Resolution Probe Simulation (p=0.25)
        if random.random() < 0.25:
            factor = random.uniform(0.50, 0.85)
            sh = max(32, int(round(self.img_size * factor)))
            t = torch.from_numpy(img)[None, None]
            t = F.interpolate(t, size=(sh, sh), mode="bilinear", align_corners=False)
            t = F.interpolate(t, size=(self.img_size, self.img_size), mode="bilinear", align_corners=False)
            img = t[0, 0].numpy()

        # 7. Ultrasound Speckle (multiplicative) + Additive Gaussian Noise (p=0.35)
        if random.random() < 0.35:
            s_mul = random.uniform(0.0, 0.10)
            s_add = random.uniform(0.0, 0.12)
            noise_mul = np.random.normal(0.0, s_mul, size=img.shape).astype(np.float32)
            noise_add = np.random.normal(0.0, s_add, size=img.shape).astype(np.float32)
            img = img + img * noise_mul + noise_add

        return img.astype(np.float32, copy=False), mask

    def __getitem__(self, idx: int):
        item = self.entries[idx]
        img_nat = load_display_nifti(Path(item["img_path"]), is_mask=False)
        img_norm = normalize_full_image(img_nat)

        if self.is_train:
            mask_nat = load_display_nifti(Path(item["gt_path"]), is_mask=True)
            if random.random() < 0.08:
                # Occasional wide zoom-out so model handles loose Stage-1 boxes gracefully
                m_top = random.uniform(0.55, 0.90)
                m_bot = random.uniform(0.55, 0.90)
                m_left = random.uniform(0.55, 0.90)
                m_right = random.uniform(0.55, 0.90)
            else:
                m_top = random.uniform(0.18, 0.58)
                m_bot = random.uniform(0.18, 0.58)
                m_left = random.uniform(0.18, 0.58)
                m_right = random.uniform(0.18, 0.58)
            sy_shift = random.uniform(-0.08, 0.08)
            sx_shift = random.uniform(-0.08, 0.08)
            box = compute_square_roi_box(
                mask_nat > 0, m_top, m_bot, m_left, m_right, sy_shift, sx_shift
            )
            img_roi = extract_square_roi(img_norm, box, out_size=self.img_size, is_mask=False)
            msk_roi = extract_square_roi(mask_nat, box, out_size=self.img_size, is_mask=True)
            img_roi, msk_roi = self._augment_roi(img_roi, msk_roi)
            kp_hm, sdf = build_anatomical_mtl_targets(msk_roi)
            return (
                torch.from_numpy(img_roi[None].copy()),
                torch.from_numpy(msk_roi.astype(np.int64)),
                torch.from_numpy(kp_hm),
                torch.from_numpy(sdf),
            )
        else:
            # Validation uses ONLY leak-free precomputed Stage-1 predicted ROI box!
            box = item["val_box"]
            img_roi = extract_square_roi(img_norm, box, out_size=self.img_size, is_mask=False)
            return (
                torch.from_numpy(img_roi[None].copy()),
                idx,
                torch.tensor(box, dtype=torch.int64),
            )


# =============================================================================
# 4. Hybrid Conv+Transformer UNet++ + scSE + Anatomical MTL Network
# =============================================================================
class Stage2HybridMTLNet(nn.Module):
    def __init__(
        self,
        encoder_name: str,
        pretrained: bool = True,
        use_mtl: bool = True,
    ):
        super().__init__()
        self.encoder_name = encoder_name
        self.use_mtl = use_mtl

        enc_weights: Any = True if pretrained else None
        try:
            self.seg_model = smp.UnetPlusPlus(
                encoder_name=encoder_name,
                encoder_weights=enc_weights,
                in_channels=1,
                classes=4,
                decoder_channels=(256, 128, 64, 32, 16),
                decoder_attention_type="scse",
            )
        except Exception:
            # Fallback for smp variants expecting "imagenet" string
            self.seg_model = smp.UnetPlusPlus(
                encoder_name=encoder_name,
                encoder_weights="imagenet" if pretrained else None,
                in_channels=1,
                classes=4,
                decoder_channels=(256, 128, 64, 32, 16),
                decoder_attention_type="scse",
            )

        if use_mtl:
            dec_ch = self.seg_model.segmentation_head[0].in_channels
            self.aux_kp_head = nn.Sequential(
                nn.Conv2d(dec_ch, dec_ch, kernel_size=3, padding=1, bias=False),
                nn.BatchNorm2d(dec_ch),
                nn.SiLU(inplace=True),
                nn.Conv2d(dec_ch, 3, kernel_size=1),
            )
            self.aux_sdf_head = nn.Sequential(
                nn.Conv2d(dec_ch, dec_ch, kernel_size=3, padding=1, bias=False),
                nn.BatchNorm2d(dec_ch),
                nn.SiLU(inplace=True),
                nn.Conv2d(dec_ch, 1, kernel_size=1),
            )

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


def build_verified_model(
    preferred_encoder: Optional[str],
    img_size: int,
    device: torch.device,
    test_batch_size: int = 4,
) -> Tuple[Stage2HybridMTLNet, str, bool]:
    """Instantiate best available Hybrid Conv+Transformer encoder and dry-run verify VRAM & shapes."""
    candidates = [preferred_encoder] + [c for c in ENCODER_CANDIDATES if c != preferred_encoder] if preferred_encoder else list(ENCODER_CANDIDATES)
    last_err: Optional[Exception] = None

    for enc_name in candidates:
        print(f"[Model Init] Trying encoder: {enc_name} + UNet++ + scSE + MTL ...")
        try:
            model = Stage2HybridMTLNet(encoder_name=enc_name, pretrained=True, use_mtl=True).to(device)
            n_params = sum(p.numel() for p in model.parameters()) / 1e6

            # Dry-run forward + backward with FP16 AMP to guarantee zero shape/VRAM surprises
            used_gc = False
            for attempt in range(2):
                try:
                    model.train()
                    if device.type == "cuda":
                        torch.cuda.empty_cache()
                        torch.cuda.reset_peak_memory_stats()
                    x_dummy = torch.randn(test_batch_size, 1, img_size, img_size, device=device)
                    with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
                        lg, kp, sdf = model(x_dummy)
                        loss = lg.mean() + kp.mean() + sdf.mean()
                    loss.backward()
                    model.zero_grad(set_to_none=True)
                    assert lg.shape == (test_batch_size, 4, img_size, img_size), f"Unexpected logit shape {lg.shape}"
                    assert kp.shape == (test_batch_size, 3, img_size, img_size)
                    assert sdf.shape == (test_batch_size, 1, img_size, img_size)
                    peak_gb = (torch.cuda.max_memory_allocated() / (1024 ** 3)) if device.type == "cuda" else 0.0
                    del x_dummy, lg, kp, sdf, loss
                    if device.type == "cuda":
                        torch.cuda.empty_cache()
                    # Guard against WSL2 WDDM silent Shared GPU Memory spill on 8GB GPUs!
                    # Real training adds ~1.1GB for AdamW moments + ModelEMA + loss tensors.
                    if device.type == "cuda" and attempt == 0 and peak_gb > 4.8:
                        if model.enable_grad_checkpointing():
                            used_gc = True
                            print(
                                f"  [VRAM Guard] Dry-run peak {peak_gb:.2f} GB > 4.80 GB (risks WSL2 shared-RAM slowdown). "
                                f"Enabling gradient checkpointing..."
                            )
                            continue
                    print(
                        f"  [OK] {enc_name} verified! Params={n_params:.1f}M | "
                        f"Peak dry-run VRAM(bs={test_batch_size})={peak_gb:.2f} GB | grad_ckpt={used_gc}"
                    )
                    return model, enc_name, used_gc
                except torch.cuda.OutOfMemoryError:
                    model.zero_grad(set_to_none=True)
                    torch.cuda.empty_cache()
                    if attempt == 0 and model.enable_grad_checkpointing():
                        used_gc = True
                        print("  [VRAM] Hit OOM on dry-run; enabling gradient checkpointing and retrying...")
                        continue
                    raise
        except Exception as exc:
            last_err = exc
            print(f"  [Skip] {enc_name} failed: {type(exc).__name__}: {exc}")
            if device.type == "cuda":
                torch.cuda.empty_cache()

    raise RuntimeError(f"All encoder candidates failed! Last error: {last_err}")


# =============================================================================
# 5. Composite Loss (CE + Hybrid Sample/Batch Fg-Dice + Anatomical MTL) & EMA
# =============================================================================
class Stage2CompositeLoss(nn.Module):
    """Balanced CE + 0.5*SampleFgDice + 0.5*BatchFgDice + Keypoint PosMSE + LV SDF SmoothL1.

    SampleFgDice equalizes gradient magnitude between small ES cavities and large ED cavities,
    while BatchFgDice stabilizes class-level convergence.
    """

    def __init__(self, lv_weight: float = 1.25, kp_weight: float = 0.40, sdf_weight: float = 0.25):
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
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        logits_f = logits.float()
        pred_kp_f = pred_kp.float()
        pred_sdf_f = pred_sdf.float()

        ce = F.cross_entropy(logits_f, targets, weight=self.ce_weights)

        probs = F.softmax(logits_f, dim=1)[:, 1:]  # (B, 3, H, W) foreground: LV, MYO, LA
        onehot = F.one_hot(targets, num_classes=4).permute(0, 3, 1, 2)[:, 1:].float()

        eps = 1e-5
        # Sample-level soft Dice (protects small ES frames!)
        inter_s = (probs * onehot).sum(dim=(2, 3))
        denom_s = probs.sum(dim=(2, 3)) + onehot.sum(dim=(2, 3))
        dice_s = (2.0 * inter_s + eps) / (denom_s + eps)  # (B, 3)
        loss_dice_s = 1.0 - (dice_s * self.dice_weights[None, :]).sum(dim=1) / self.dice_weights.sum()
        loss_dice_s = loss_dice_s.mean()

        # Batch-level soft Dice
        inter_b = (probs * onehot).sum(dim=(0, 2, 3))
        denom_b = probs.sum(dim=(0, 2, 3)) + onehot.sum(dim=(0, 2, 3))
        dice_b = (2.0 * inter_b + eps) / (denom_b + eps)  # (3,)
        loss_dice_b = 1.0 - (dice_b * self.dice_weights).sum() / self.dice_weights.sum()

        loss_dice = 0.5 * loss_dice_s + 0.5 * loss_dice_b

        # Keypoint Heatmap Positive-Weighted MSE
        kp_w = 1.0 + 15.0 * gt_kp
        loss_kp = (kp_w * (pred_kp_f - gt_kp) ** 2).mean()

        # LV Signed Distance Field SmoothL1
        loss_sdf = F.smooth_l1_loss(pred_sdf_f, gt_sdf, beta=0.1)

        total = ce + loss_dice + self.kp_weight * loss_kp + self.sdf_weight * loss_sdf
        return total, {
            "ce": float(ce.item()),
            "dice": float(loss_dice.item()),
            "kp": float(loss_kp.item()),
            "sdf": float(loss_sdf.item()),
        }


class ModelEMA:
    def __init__(self, model: nn.Module, decay: float = 0.995):
        self.ema = copy.deepcopy(model).eval()
        for p in self.ema.parameters():
            p.requires_grad_(False)
        self.decay = decay
        self.updates = 0

    @torch.no_grad()
    def update(self, model: nn.Module) -> None:
        self.updates += 1
        d = min(self.decay, (1.0 + self.updates) / (10.0 + self.updates))
        msd = model.state_dict()
        for k, v in self.ema.state_dict().items():
            if v.dtype.is_floating_point:
                v.mul_(d).add_(msd[k].detach(), alpha=1.0 - d)
            else:
                v.copy_(msd[k])


# =============================================================================
# 6. Leak-Free Stage-1 Val ROI Builder & Native Full-Res Validation / 5-View TTA
# =============================================================================
def build_leak_free_stage1_val_masks(
    val_cases: List[str],
    prob_cache: Dict[str, Dict[str, np.ndarray]],
    gt_cache: Dict[str, Dict[str, Any]],
    val_margin: float = 0.35,
) -> Dict[str, np.ndarray]:
    """Build Stage-1 Val foreground masks purely from cached Stage-1 predictions (0% GT leakage)."""
    stage1_fg: Dict[str, np.ndarray] = {}
    coverages: List[float] = []
    lv_coverages: List[float] = []

    for cid in val_cases:
        p_m1 = prob_cache["M1"][cid].astype(np.float32)
        p_m3 = _temp_scale_probs(prob_cache["M3"][cid].astype(np.float32), 1.8)
        p_tm = prob_cache["TM_TTA"][cid].astype(np.float32)
        p_s1 = 0.35 * p_m1 + 0.25 * p_m3 + 0.40 * p_tm
        seg_s1 = postprocess_lv_segmentation(np.argmax(p_s1, axis=0).astype(np.uint8))
        fg = seg_s1 > 0
        stage1_fg[cid] = fg

        # Diagnostic ONLY (never feeds back into box!): check GT coverage inside val_margin ROI
        gt_2d = gt_cache[cid]["gt_2d"]
        H, W = gt_2d.shape
        sy1, sy2, sx1, sx2 = compute_square_roi_box(fg, val_margin, val_margin, val_margin, val_margin)
        in_roi = np.zeros((H, W), dtype=bool)
        in_roi[max(0, sy1) : min(H, sy2), max(0, sx1) : min(W, sx2)] = True

        gt_fg = gt_2d > 0
        gt_lv = gt_2d == 1
        coverages.append(float(np.count_nonzero(gt_fg & in_roi)) / max(1, int(np.count_nonzero(gt_fg))))
        lv_coverages.append(float(np.count_nonzero(gt_lv & in_roi)) / max(1, int(np.count_nonzero(gt_lv))))

    n_below_100 = sum(1 for c in coverages if c < 0.9999)
    n_lv_below_100 = sum(1 for c in lv_coverages if c < 0.9999)
    print(
        f"[Stage-1 Val ROI Sanity Check (margin={val_margin:.2f}, 0% GT used)]\n"
        f"  GT 3-Class Coverage: mean={np.mean(coverages)*100:.3f}%, min={np.min(coverages)*100:.2f}%, <100%={n_below_100}/400\n"
        f"  GT LV Coverage     : mean={np.mean(lv_coverages)*100:.3f}%, min={np.min(lv_coverages)*100:.2f}%, <100%={n_lv_below_100}/400"
    )
    return stage1_fg


@torch.no_grad()
def evaluate_native_single_view(
    model: nn.Module,
    val_crops_384: np.ndarray,
    val_boxes: List[Tuple[int, int, int, int]],
    val_samples: List[Dict[str, Any]],
    device: torch.device,
    batch_size: int = 4,
) -> Dict[str, float]:
    """Fast GPU-projected native full-resolution validation using pre-cropped leak-free Stage-1 Val ROIs."""
    if device.type == "cuda":
        torch.cuda.empty_cache()
    model.eval()
    lv_dices, myo_dices, la_dices = [], [], []
    es_dices, ch2_dices = [], []
    n_val = len(val_samples)

    for start in range(0, n_val, batch_size):
        end = min(n_val, start + batch_size)
        x_roi = torch.from_numpy(val_crops_384[start:end])[:, None].to(device, non_blocking=True)
        with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
            logits = model(x_roi).float()
        probs_b = F.softmax(logits, dim=1)

        for b in range(end - start):
            idx = start + b
            item = val_samples[idx]
            sy1, sy2, sx1, sx2 = val_boxes[idx]
            side = sy2 - sy1
            gt_2d = item["gt_2d"]
            H, W = gt_2d.shape

            # Resize & argmax on GPU (transfers 1 uint8 channel instead of 4 float32 channels -> ~10x faster!)
            p_sq = F.interpolate(
                probs_b[b : b + 1], size=(side, side), mode="bilinear", align_corners=False
            )[0]
            pred_sq = p_sq.argmax(dim=0).to(torch.uint8).cpu().numpy()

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
                es_dices.append(lv_d)
            if item["view"] == "2CH":
                ch2_dices.append(lv_d)

    lv_m = float(np.mean(lv_dices))
    myo_m = float(np.mean(myo_dices))
    la_m = float(np.mean(la_dices))
    mean3 = (lv_m + myo_m + la_m) / 3.0
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return {
        "lv": lv_m,
        "myo": myo_m,
        "la": la_m,
        "mean3": mean3,
        "es_lv": float(np.mean(es_dices)),
        "ch2_lv": float(np.mean(ch2_dices)),
        "score": 0.70 * lv_m + 0.30 * mean3,
    }


@torch.no_grad()
def predict_stage2_roi_tta(
    model: nn.Module,
    device: torch.device,
    img_norm: np.ndarray,
    stage1_fg: np.ndarray,
    img_size: int = 384,
    views: List[Tuple[float, float]] = ROI_TTA_VIEWS,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Run batched Multi-Crop + Small-Rotation Cardiac-Safe ROI TTA (all 384x384, NO flip).

    Returns:
        mask_nat: (H, W) uint8
        probs_nat: (4, H, W) float32
        roi_valid_mask: (H, W) bool (union of Stage-2 ROI boxes across views)
    """
    H, W = img_norm.shape
    crops = []
    boxes = []
    angles = []
    for margin, angle_deg in views:
        box = compute_square_roi_box(stage1_fg, margin, margin, margin, margin)
        crop = extract_square_roi(img_norm, box, out_size=img_size, is_mask=False)
        crops.append(crop)
        boxes.append(box)
        angles.append(angle_deg)

    # Stack all views into one mini-batch of shape (V, 1, 384, 384)
    x_list = []
    for crop, angle_deg in zip(crops, angles):
        t = torch.from_numpy(crop)[None, None].to(device)
        if abs(angle_deg) > 1e-6:
            t = rotate_tensor_2d(t, angle_deg, mode="bilinear", padding_mode="zeros")
        x_list.append(t)
    x_batch = torch.cat(x_list, dim=0)

    with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
        logits = model(x_batch).float()
    probs_batch = F.softmax(logits, dim=1)

    probs_sum = np.zeros((4, H, W), dtype=np.float32)
    valid_count = np.zeros((H, W), dtype=np.float32)
    for v_idx, (box, angle_deg) in enumerate(zip(boxes, angles)):
        p_v = probs_batch[v_idx : v_idx + 1]
        if abs(angle_deg) > 1e-6:
            p_v = rotate_tensor_2d(p_v, -angle_deg, mode="bilinear", padding_mode="border")
        full_p, valid_v = project_roi_probs_to_native(p_v[0], box, (H, W))
        # Accumulate probabilities over views covering each pixel (outside all boxes -> pure BG)
        probs_sum += full_p * valid_v[None, :, :]
        valid_count += valid_v.astype(np.float32)

    probs_nat = np.zeros((4, H, W), dtype=np.float32)
    probs_nat[0] = 1.0
    covered = valid_count > 0
    probs_nat[:, covered] = probs_sum[:, covered] / valid_count[None, covered]
    probs_nat = probs_nat / np.maximum(probs_nat.sum(axis=0, keepdims=True), 1e-7)
    mask_nat = np.argmax(probs_nat, axis=0).astype(np.uint8)
    return mask_nat, probs_nat, covered


def export_stage2_val_predictions(
    model: nn.Module,
    device: torch.device,
    val_samples: List[Dict[str, Any]],
    images_dir: Path,
    out_single_dir: Path,
    out_tta_dir: Path,
    img_size: int = 384,
) -> Dict[str, np.ndarray]:
    """Export both Single-View and 5-View ROI TTA float16 .npz + .nii.gz for all 400 Fold 0 cases."""
    out_single_dir.mkdir(parents=True, exist_ok=True)
    out_tta_dir.mkdir(parents=True, exist_ok=True)
    model.eval()
    roi_valid_masks: Dict[str, np.ndarray] = {}

    print(f"\n[Stage-2 Export] Running Single-View + {len(ROI_TTA_VIEWS)}-View Safe ROI TTA on {len(val_samples)} Fold 0 val cases...")
    t0 = time.perf_counter()
    for idx, item in enumerate(val_samples, 1):
        cid = item["cid"]
        ref_sitk = sitk.ReadImage(str(images_dir / f"{cid}_0000.nii.gz"))

        # Single view (0.35, 0 deg)
        m1, p1, _ = predict_stage2_roi_tta(
            model, device, item["img_norm"], item["stage1_fg"], img_size=img_size, views=[(0.35, 0.0)]
        )
        save_native_nifti(m1, ref_sitk, out_single_dir / f"{cid}.nii.gz")
        np.savez_compressed(out_single_dir / f"{cid}.npz", probabilities=p1.astype(np.float16))

        # 5-View Multi-Crop + Small-Rotation Safe ROI TTA
        m5, p5, valid_cov = predict_stage2_roi_tta(
            model, device, item["img_norm"], item["stage1_fg"], img_size=img_size, views=ROI_TTA_VIEWS
        )
        save_native_nifti(m5, ref_sitk, out_tta_dir / f"{cid}.nii.gz")
        np.savez_compressed(out_tta_dir / f"{cid}.npz", probabilities=p5.astype(np.float16))
        roi_valid_masks[cid] = valid_cov

        if idx % 100 == 0 or idx == len(val_samples):
            el = time.perf_counter() - t0
            print(f"  [{idx}/{len(val_samples)}] elapsed {el:.1f}s ({el / idx * 1000:.1f} ms/img)")

    return roi_valid_masks


# =============================================================================
# 7. Full 4-Model Ensemble Benchmark (incl. ROI-Aware Fusion & Nested CV Check)
# =============================================================================
def evaluate_4model_fusion(
    val_cases: List[str],
    gt_cache: Dict[str, Dict[str, Any]],
    prob_cache: Dict[str, Dict[str, np.ndarray]],
    weights: Dict[str, float],
    fusion_mode: str = "arithmetic",
    temps: Optional[Dict[str, float]] = None,
    postprocess: bool = True,
    roi_valid_masks: Optional[Dict[str, np.ndarray]] = None,
    roi_models: Tuple[str, ...] = ("S2_Single", "S2_TTA"),
) -> Dict[str, Any]:
    active = [(k, w) for k, w in weights.items() if w > 0.0]
    w_sum = sum(w for _, w in active)
    active = [(k, w / w_sum) for k, w in active]
    temps = temps or {}

    fullfov_active = [(k, w) for k, w in active if k not in roi_models]
    ff_sum = sum(w for _, w in fullfov_active)
    has_mixed_roi = (roi_valid_masks is not None) and (len(fullfov_active) > 0) and (len(fullfov_active) < len(active))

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


def run_4model_benchmark(
    val_cases: List[str],
    labels_dir: Path,
    s2_single_dir: Path,
    s2_tta_dir: Path,
    roi_valid_masks: Optional[Dict[str, np.ndarray]],
    meta_info: Dict[str, Any],
) -> None:
    model_dirs = {
        "M1": DEFAULT_M1_VAL,
        "M3": DEFAULT_M3_VAL,
        "TM_TTA": DEFAULT_TM_TTA_PROBS,
        "S2_Single": s2_single_dir,
        "S2_TTA": s2_tta_dir,
    }
    orient_modes = {k: detect_orientation_mode(d, val_cases[0], labels_dir, k) for k, d in model_dirs.items()}
    gt_cache, prob_cache = preload_dataset(val_cases, model_dirs, orient_modes, labels_dir)

    experiments: List[Tuple[str, Dict[str, float], str, Dict[str, float]]] = [
        ("M1 Only (nnU-Net Std)", {"M1": 1.0}, "arithmetic", {}),
        ("TM_TTA Only (ConvNeXt-S 5TTA)", {"TM_TTA": 1.0}, "arithmetic", {}),
        ("S2_ROI Only (Single-View)", {"S2_Single": 1.0}, "arithmetic", {}),
        ("S2_ROI Only (5-View Safe TTA)", {"S2_TTA": 1.0}, "arithmetic", {}),
        ("Prev Champion 3-Model (35:25:40)", {"M1": 0.35, "M3": 0.25, "TM_TTA": 0.40}, "arithmetic", {"M3": 1.8}),
        ("2-Model M1 + S2_TTA (50:50)", {"M1": 0.50, "S2_TTA": 0.50}, "arithmetic", {}),
        ("2-Model TM_TTA + S2_TTA (50:50)", {"TM_TTA": 0.50, "S2_TTA": 0.50}, "arithmetic", {}),
        ("3-Model M1+TM_TTA+S2_TTA (Eq)", {"M1": 1.0, "TM_TTA": 1.0, "S2_TTA": 1.0}, "arithmetic", {}),
        ("4-Model Equal (25:25:25:25)", {"M1": 1.0, "M3": 1.0, "TM_TTA": 1.0, "S2_TTA": 1.0}, "arithmetic", {}),
        ("4-Model Equal GeoMean", {"M1": 1.0, "M3": 1.0, "TM_TTA": 1.0, "S2_TTA": 1.0}, "geometric", {}),
        ("4-Model Calib Eq (T_M3=1.8)", {"M1": 1.0, "M3": 1.0, "TM_TTA": 1.0, "S2_TTA": 1.0}, "arithmetic", {"M3": 1.8}),
        ("4-Model Balanced (25:15:30:30)", {"M1": 0.25, "M3": 0.15, "TM_TTA": 0.30, "S2_TTA": 0.30}, "arithmetic", {"M3": 1.8}),
        ("4-Model ROI-Boost (20:15:30:35)", {"M1": 0.20, "M3": 0.15, "TM_TTA": 0.30, "S2_TTA": 0.35}, "arithmetic", {"M3": 1.8}),
        ("4-Model ROI-Strong (20:10:30:40)", {"M1": 0.20, "M3": 0.10, "TM_TTA": 0.30, "S2_TTA": 0.40}, "arithmetic", {"M3": 1.8}),
        ("4-Model ROI-Boost GeoMean", {"M1": 0.20, "M3": 0.15, "TM_TTA": 0.30, "S2_TTA": 0.35}, "geometric", {"M3": 1.8}),
    ]

    out_all: Dict[str, Any] = {
        "stage2_meta": meta_info,
        "raw_no_postprocess": {},
        "v2_postprocess": {},
        "nested_cv_check": {},
    }

    for pp_flag, bkey, title in [
        (False, "raw_no_postprocess", "A. 후처리 0% (Raw 4-Model Soft-Voting)"),
        (True, "v2_postprocess", "B. v2 해부학 후처리 적용"),
    ]:
        print(f"\n### {title}")
        print("| Setting | LV Mean | LV Med | MYO | LA | Mean3 | W10% | 4CH | 2CH | ED | ES | BP EF MAE (r, ESC) |")
        print("| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")
        rows_by_lbl: Dict[str, List[Dict[str, Any]]] = {}
        for lbl, w, fm, tmps in experiments:
            res = evaluate_4model_fusion(
                val_cases, gt_cache, prob_cache, w,
                fusion_mode=fm, temps=tmps, postprocess=pp_flag,
                roi_valid_masks=roi_valid_masks,
            )
            rows_by_lbl[lbl] = res.pop("_rows")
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

        # Patient-level 5-subfold nested CV check across all ensemble candidates (verifies zero weight overfitting)
        ens_lbls = [lbl for lbl, _, _, _ in experiments if lbl.startswith(("2-Model", "3-Model", "4-Model", "Prev"))]
        pids_sorted = sorted({r["patient_id"] for r in rows_by_lbl[ens_lbls[0]]})
        oof_lv_scores: List[float] = []
        chosen_per_fold: List[str] = []
        for sf in range(5):
            test_pids = set(pids_sorted[sf::5])
            best_lbl = max(
                ens_lbls,
                key=lambda l: float(np.mean([r["lv_dice"] for r in rows_by_lbl[l] if r["patient_id"] not in test_pids])),
            )
            chosen_per_fold.append(best_lbl)
            oof_lv_scores.extend(r["lv_dice"] for r in rows_by_lbl[best_lbl] if r["patient_id"] in test_pids)
        oof_mean = float(np.mean(oof_lv_scores))
        out_all["nested_cv_check"][bkey] = {"oof_lv_dice": oof_mean, "chosen_per_subfold": chosen_per_fold}
        print(f"  [Nested 5-Subfold Patient CV ({bkey})] Unbiased OOF LV Dice = {oof_mean:.4f} | Picks: {chosen_per_fold}")

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    out_json = OUTPUT_DIR / "eval_4model_stage2_fold0.json"
    out_json.write_text(json.dumps(out_all, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nSaved full 4-model Stage-2 benchmark -> {out_json}")


# =============================================================================
# 8. Main Training & Evaluation Orchestrator
# =============================================================================
def main() -> None:
    parser = argparse.ArgumentParser(description="Train & evaluate 2-Stage ROI CoAtNet-2 UNet++ MTL on CAMUS Fold 0.")
    parser.add_argument("--encoder", type=str, default=None, help="Override encoder tag (default: auto CoAtNet-2 -> MaxViT -> ConvNeXt)")
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--grad-accum", type=int, default=2)
    parser.add_argument("--img-size", type=int, default=384)
    parser.add_argument("--val-margin", type=float, default=0.35)
    parser.add_argument("--lr-enc", type=float, default=1.2e-4)
    parser.add_argument("--lr-dec", type=float, default=5e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-2)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--eval-only", action="store_true", help="Skip training and evaluate best checkpoint")
    args = parser.parse_args()

    seed_everything(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"=== Stage-2 Heart-ROI Hybrid Model (Fold 0, 0% Leakage) | Device: {device} ===")
    if device.type == "cuda":
        print(f"    GPU: {torch.cuda.get_device_name(0)} ({torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB)")

    args.out_dir.mkdir(parents=True, exist_ok=True)
    s2_single_dir = args.out_dir / "val_probs_fold0_single"
    s2_tta_dir = args.out_dir / "val_probs_fold0_tta5"
    best_ckpt_path = args.out_dir / "best_stage2_roi_fold0.pth"
    last_ckpt_path = args.out_dir / "last_stage2_roi_fold0.pth"
    log_csv_path = args.out_dir / "train_log.csv"

    # 1. Load Fold 0 Split (strictly splits_final.json!)
    splits = json.loads(SPLITS_PATH.read_text(encoding="utf-8"))
    train_cases: List[str] = sorted(splits[0]["train"])
    val_cases: List[str] = sorted(splits[0]["val"])
    assert len(set(train_cases) & set(val_cases)) == 0, "Split overlap detected!"
    train_pids = {parse_case_id(c)[1] for c in train_cases}
    val_pids = {parse_case_id(c)[1] for c in val_cases}
    assert len(train_pids & val_pids) == 0, "Patient leakage detected!"
    print(f"[Split Check] Train: {len(train_cases)} imgs ({len(train_pids)} pts) | Val: {len(val_cases)} imgs ({len(val_pids)} pts) | Overlap: 0")

    images_dir = RAW_DIR / "imagesTr"
    labels_dir = RAW_DIR / "labelsTr"

    # Verify nibabel display orientation == SimpleITK squeeze orientation on first val case
    c0 = val_cases[0]
    gt_nib0 = load_display_nifti(labels_dir / f"{c0}.nii.gz", is_mask=True)
    gt_sitk0 = np.squeeze(sitk.GetArrayFromImage(sitk.ReadImage(str(labels_dir / f"{c0}.nii.gz")))).astype(np.uint8)
    assert np.array_equal(gt_nib0, gt_sitk0), f"Orientation mismatch nib vs sitk on {c0}!"
    print(f"[Axis Check] nibabel display == SimpleITK array verified 100% exact on {c0} (shape={gt_nib0.shape})")

    # 2. Load (or reuse cached) 100% leak-free Stage-1 Val ROI foreground masks
    s1_fg_cache_path = args.out_dir / "stage1_val_fg_cache.npz"
    if s1_fg_cache_path.exists():
        with np.load(str(s1_fg_cache_path)) as zf:
            stage1_val_fg = {cid: zf[cid].astype(bool) for cid in val_cases}
        print(f"[Stage-1 Val ROI] Loaded cached leak-free Stage-1 ROI masks ({len(stage1_val_fg)} cases) from {s1_fg_cache_path.name}")
        gt_cache_val = {
            cid: {"gt_2d": load_display_nifti(labels_dir / f"{cid}.nii.gz", is_mask=True)}
            for cid in val_cases
        }
    else:
        s1_dirs = {"M1": DEFAULT_M1_VAL, "M3": DEFAULT_M3_VAL, "TM_TTA": DEFAULT_TM_TTA_PROBS}
        s1_orients = {k: detect_orientation_mode(d, val_cases[0], labels_dir, k) for k, d in s1_dirs.items()}
        gt_cache_val, prob_cache_s1 = preload_dataset(val_cases, s1_dirs, s1_orients, labels_dir)
        stage1_val_fg = build_leak_free_stage1_val_masks(val_cases, prob_cache_s1, gt_cache_val, val_margin=args.val_margin)
        np.savez_compressed(str(s1_fg_cache_path), **{cid: stage1_val_fg[cid].astype(np.uint8) for cid in val_cases})
        del prob_cache_s1  # free RAM during training

    # 3. Preload val samples (and train samples if training)
    t_load = time.perf_counter()
    val_samples: List[Dict[str, Any]] = []
    for cid in val_cases:
        _, pid, view, phase = parse_case_id(cid)
        img_nat = load_display_nifti(images_dir / f"{cid}_0000.nii.gz", is_mask=False)
        val_samples.append({
            "cid": cid, "pid": pid, "view": view, "phase": phase,
            "img_norm": normalize_full_image(img_nat),
            "gt_2d": gt_cache_val[cid]["gt_2d"],
            "stage1_fg": stage1_val_fg[cid],
        })
    print(f"[Preload Val] {len(val_samples)} val frames loaded in {time.perf_counter() - t_load:.1f}s")

    meta_info: Dict[str, Any] = {}

    if not args.eval_only:
        train_entries: List[Dict[str, Any]] = [
            {
                "cid": cid,
                "img_path": str(images_dir / f"{cid}_0000.nii.gz"),
                "gt_path": str(labels_dir / f"{cid}.nii.gz"),
            }
            for cid in train_cases
        ]
        val_boxes: List[Tuple[int, int, int, int]] = [
            compute_square_roi_box(
                item["stage1_fg"],
                args.val_margin,
                args.val_margin,
                args.val_margin,
                args.val_margin,
            )
            for item in val_samples
        ]
        # Pre-crop all 400 leak-free val ROIs once into RAM (~230 MB) -> ~10x faster epoch validation!
        val_crops_384 = np.stack(
            [
                extract_square_roi(item["img_norm"], box, out_size=args.img_size, is_mask=False)
                for item, box in zip(val_samples, val_boxes)
            ],
            axis=0,
        ).astype(np.float32)

        train_ds = Stage2CardiacROIDataset(train_entries, img_size=args.img_size, is_train=True)

        train_loader = DataLoader(
            train_ds, batch_size=args.batch_size, shuffle=True,
            num_workers=args.workers, pin_memory=(device.type == "cuda"),
            drop_last=True, persistent_workers=(args.workers > 0),
            worker_init_fn=WorkerInitFn(args.seed),
        )

        # 4. Build & Verify Hybrid Conv+Transformer Model
        model, encoder_name, used_gc = build_verified_model(
            args.encoder, args.img_size, device, test_batch_size=args.batch_size
        )
        ema_helper = ModelEMA(model, decay=0.993)
        criterion = Stage2CompositeLoss(lv_weight=1.25, kp_weight=0.40, sdf_weight=0.25).to(device)

        # Differential LR: pretrained encoder lower, randomly initialized UNet++ decoder + MTL heads higher
        enc_params = list(model.seg_model.encoder.parameters())
        enc_ids = {id(p) for p in enc_params}
        dec_params = [p for p in model.parameters() if id(p) not in enc_ids]

        optimizer = torch.optim.AdamW(
            [
                {"params": enc_params, "lr": args.lr_enc},
                {"params": dec_params, "lr": args.lr_dec},
            ],
            weight_decay=args.weight_decay,
        )

        warmup_epochs = 2
        def _lr_lambda(ep: int) -> float:
            if ep < warmup_epochs:
                return float(ep + 1) / float(warmup_epochs)
            progress = float(ep - warmup_epochs) / float(max(1, args.epochs - warmup_epochs))
            return 0.01 + 0.99 * 0.5 * (1.0 + math.cos(math.pi * progress))

        scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=_lr_lambda)
        scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda"))

        best_score = -1.0
        best_lv = -1.0
        best_ep = 0
        best_is_ema = False

        with log_csv_path.open("w", newline="", encoding="utf-8") as f_csv:
            writer = csv.writer(f_csv)
            writer.writerow([
                "epoch", "lr_enc", "loss_total", "loss_ce", "loss_dice", "loss_kp", "loss_sdf",
                "val_lv", "val_myo", "val_la", "val_mean3", "val_es_lv", "val_2ch_lv",
                "ema_lv", "ema_mean3", "best_lv", "sec",
            ])
            f_csv.flush()

            t_train_start = time.perf_counter()
            print(
                f"\n[Training Start] {encoder_name} | {args.epochs} epochs | "
                f"bs={args.batch_size} x accum={args.grad_accum} (eff={args.batch_size * args.grad_accum}) | "
                f"lr_enc={args.lr_enc}, lr_dec={args.lr_dec}",
                flush=True,
            )

            total_steps = len(train_loader)
            log_interval = max(1, total_steps // 4)

            for epoch in range(1, args.epochs + 1):
                t_ep = time.perf_counter()
                if device.type == "cuda":
                    torch.cuda.reset_peak_memory_stats()
                model.train()
                optimizer.zero_grad(set_to_none=True)

                sum_tot = sum_ce = sum_dice = sum_kp = sum_sdf = 0.0
                n_steps = 0

                for step, (x_b, y_b, kp_b, sdf_b) in enumerate(train_loader, 1):
                    x_b = x_b.to(device, non_blocking=True)
                    y_b = y_b.to(device, non_blocking=True)
                    kp_b = kp_b.to(device, non_blocking=True)
                    sdf_b = sdf_b.to(device, non_blocking=True)

                    with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
                        logits, pred_kp, pred_sdf = model(x_b)
                        loss, parts = criterion(logits, y_b, pred_kp, kp_b, pred_sdf, sdf_b)
                        loss_scaled = loss / float(args.grad_accum)

                    scaler.scale(loss_scaled).backward()

                    if step % args.grad_accum == 0 or step == total_steps:
                        scaler.unscale_(optimizer)
                        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                        scaler.step(optimizer)
                        scaler.update()
                        optimizer.zero_grad(set_to_none=True)
                        ema_helper.update(model)

                    sum_tot += float(loss.item())
                    sum_ce += parts["ce"]
                    sum_dice += parts["dice"]
                    sum_kp += parts["kp"]
                    sum_sdf += parts["sdf"]
                    n_steps += 1

                    if (epoch == 1 and step in (20, 100)) or (step % log_interval == 0 and step < total_steps):
                        vram_gb = (torch.cuda.max_memory_allocated() / (1024 ** 3)) if device.type == "cuda" else 0.0
                        print(
                            f"  [Ep {epoch:02d}] step {step:3d}/{total_steps} | "
                            f"loss={sum_tot/n_steps:.4f} | {time.perf_counter()-t_ep:.1f}s | peakVRAM={vram_gb:.2f}GB",
                            flush=True,
                        )

                lr_now = optimizer.param_groups[0]["lr"]
                scheduler.step()

                # Fast GPU-projected native full-resolution validation on pre-cropped Stage-1 Val ROIs
                run_raw_val = (epoch < 10) or (epoch % 5 == 0) or (epoch == args.epochs)
                run_ema_val = (epoch >= 6)
                if run_raw_val:
                    val_raw = evaluate_native_single_view(model, val_crops_384, val_boxes, val_samples, device)
                else:
                    val_raw = {"lv": 0.0, "myo": 0.0, "la": 0.0, "mean3": 0.0, "es_lv": 0.0, "ch2_lv": 0.0, "score": -1.0}
                if run_ema_val:
                    val_ema = evaluate_native_single_view(ema_helper.ema, val_crops_384, val_boxes, val_samples, device)
                else:
                    val_ema = {"lv": 0.0, "myo": 0.0, "la": 0.0, "mean3": 0.0, "es_lv": 0.0, "ch2_lv": 0.0, "score": -1.0}

                cand_is_ema = val_ema["score"] > val_raw["score"]
                cand_metrics = val_ema if cand_is_ema else val_raw
                cand_state = ema_helper.ema.state_dict() if cand_is_ema else model.state_dict()
                disp_m = val_ema if (run_ema_val and not run_raw_val) else val_raw

                marker = ""
                if cand_metrics["score"] > best_score:
                    best_score = cand_metrics["score"]
                    best_lv = cand_metrics["lv"]
                    best_ep = epoch
                    best_is_ema = cand_is_ema
                    torch.save(
                        {
                            "state_dict": cand_state,
                            "encoder_name": encoder_name,
                            "img_size": args.img_size,
                            "val_margin": args.val_margin,
                            "epoch": epoch,
                            "is_ema": cand_is_ema,
                            "val_metrics": cand_metrics,
                        },
                        best_ckpt_path,
                    )
                    marker = f" *BEST({'EMA' if cand_is_ema else 'RAW'})*"

                if epoch == args.epochs:
                    torch.save(
                        {
                            "state_dict": ema_helper.ema.state_dict(),
                            "encoder_name": encoder_name,
                            "img_size": args.img_size,
                            "val_margin": args.val_margin,
                            "epoch": epoch,
                            "is_ema": True,
                            "val_metrics": val_ema,
                        },
                        last_ckpt_path,
                    )

                ep_sec = time.perf_counter() - t_ep
                writer.writerow([
                    epoch, f"{lr_now:.6e}", f"{sum_tot/n_steps:.4f}", f"{sum_ce/n_steps:.4f}",
                    f"{sum_dice/n_steps:.4f}", f"{sum_kp/n_steps:.4f}", f"{sum_sdf/n_steps:.4f}",
                    f"{val_raw['lv']:.5f}", f"{val_raw['myo']:.5f}", f"{val_raw['la']:.5f}",
                    f"{val_raw['mean3']:.5f}", f"{val_raw['es_lv']:.5f}", f"{val_raw['ch2_lv']:.5f}",
                    f"{val_ema['lv']:.5f}", f"{val_ema['mean3']:.5f}", f"{best_lv:.5f}", f"{ep_sec:.1f}",
                ])
                f_csv.flush()

                eta_min = ((args.epochs - epoch) * ((time.perf_counter() - t_train_start) / epoch)) / 60.0
                print(
                    f"Ep {epoch:02d}/{args.epochs:02d} | loss={sum_tot/n_steps:.4f} | "
                    f"Raw LV={val_raw['lv']:.4f} M3={val_raw['mean3']:.4f} | "
                    f"EMA LV={val_ema['lv']:.4f} M3={val_ema['mean3']:.4f} "
                    f"(ES={disp_m['es_lv']:.4f}, 2CH={disp_m['ch2_lv']:.4f}) | "
                    f"{ep_sec:.1f}s (ETA {eta_min:.1f}m){marker}",
                    flush=True,
                )

        total_min = (time.perf_counter() - t_train_start) / 60.0
        print(f"\n[Training Complete] Total {total_min:.1f} min | Best Ep {best_ep} ({'EMA' if best_is_ema else 'RAW'}) LV={best_lv:.4f}")
        meta_info = {
            "encoder_name": encoder_name,
            "img_size": args.img_size,
            "val_margin": args.val_margin,
            "epochs": args.epochs,
            "best_epoch": best_ep,
            "best_is_ema": best_is_ema,
            "best_single_lv": best_lv,
            "train_minutes": round(total_min, 2),
            "grad_checkpointing": used_gc,
        }
        del train_entries, train_loader, val_crops_384, model, ema_helper, optimizer
        if device.type == "cuda":
            torch.cuda.empty_cache()

    # 5. Load Best Checkpoint -> Run 5-View Safe ROI TTA -> Run Full 4-Model Ensemble Benchmark
    if not best_ckpt_path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {best_ckpt_path}")

    ckpt = torch.load(str(best_ckpt_path), map_location=device, weights_only=False)
    enc_ckpt = ckpt["encoder_name"]
    img_size_ckpt = int(ckpt.get("img_size", args.img_size))
    if not meta_info:
        meta_info = {
            "encoder_name": enc_ckpt,
            "img_size": img_size_ckpt,
            "best_epoch": ckpt.get("epoch"),
            "best_is_ema": ckpt.get("is_ema"),
            "val_metrics": ckpt.get("val_metrics"),
        }

    eval_model = Stage2HybridMTLNet(encoder_name=enc_ckpt, pretrained=False, use_mtl=True).to(device)
    eval_model.load_state_dict(ckpt["state_dict"], strict=True)
    eval_model.eval()
    print(f"\n[Loaded Best Checkpoint] {best_ckpt_path.name} (encoder={enc_ckpt}, ep={ckpt.get('epoch')}, ema={ckpt.get('is_ema')})")

    roi_valid_masks = export_stage2_val_predictions(
        eval_model, device, val_samples, images_dir, s2_single_dir, s2_tta_dir, img_size=img_size_ckpt
    )
    del eval_model
    if device.type == "cuda":
        torch.cuda.empty_cache()

    run_4model_benchmark(val_cases, labels_dir, s2_single_dir, s2_tta_dir, roi_valid_masks, meta_info)


if __name__ == "__main__":
    main()
