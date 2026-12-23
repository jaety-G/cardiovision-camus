"""Live Inference Engine for CardioVision Final Heterogeneous Ensemble (Fold 0, 0% Leakage).

Supports two live inference modes (both strictly use_mirroring=False, NO flipping):
  1. 3-Model 2D Heterogeneous Trio (M1 nnU-Net + TM ConvNeXt-S + S2 MaxViT Heart-ROI)
     - Used for standalone 2D uploaded .nii.gz images (LV Dice 0.9464, ESC 86%).
  2. 4-Model 2D+2.5D Champion GeoMean (M1 30% + TM 15% + S2 25% + C25D 7-ch 2.5D 30%)
     - Used whenever a cardiac half_sequence clip is available (local patients & Tab 2 videos)
       (LV Dice 0.9471, Median 0.9560, Good 0.9548, 4CH 0.9498, EF MAE 3.35%p, r=0.930).
"""

from __future__ import annotations

import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

_WEB_DIR = Path(__file__).resolve().parent
_ROOT = _WEB_DIR.parent
for _p in (str(_WEB_DIR), str(_ROOT / "training"), str(_ROOT / "teammate_handoff")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import numpy as np
import torch
if not hasattr(torch.jit, "interface"):
    torch.jit.interface = lambda x: x
import torch.nn.functional as F

from hf_bootstrap import resolve_local_or_cache
from lv_metrics import postprocess_lv_segmentation

TM_CKPT_PATH = resolve_local_or_cache(
    _ROOT / "teammate_handoff" / "best_fullfov_mtl_fold0.pth",
    "teammate_handoff/best_fullfov_mtl_fold0.pth",
)
S2_CKPT_PATH = resolve_local_or_cache(
    _ROOT / "stage2_roi_fold0" / "best_stage2_roi_fold0.pth",
    "stage2_roi_fold0/best_stage2_roi_fold0.pth",
)
C25D_CKPT_PATH = resolve_local_or_cache(
    _ROOT / "cine25d_roi_fold0" / "best_cine25d_roi_fold0.pth",
    "cine25d_roi_fold0/best_cine25d_roi_fold0.pth",
)

CHAMPION_4M_WEIGHTS: Dict[str, float] = {
    "M1": 0.30,
    "TM": 0.15,
    "S2": 0.25,
    "C25D": 0.30,
}

TRIO_2D_WEIGHTS: Dict[str, float] = {
    "M1": 1.0 / 3.0,
    "TM": 1.0 / 3.0,
    "S2": 1.0 / 3.0,
}

# Cardiac-safe TTA configs (NO horizontal/vertical flipping!)
TM_TTA_VIEWS: List[Tuple[int, float]] = [
    (448, 0.0),
    (448, -5.0),
    (448, +5.0),
    (512, 0.0),
    (416, 0.0),
]

S2_TTA_VIEWS: List[Tuple[float, float]] = [
    (0.35, 0.0),
    (0.35, -5.0),
    (0.35, +5.0),
    (0.25, 0.0),
    (0.45, 0.0),
]

C25D_TTA_VIEWS: List[Tuple[float, float]] = [
    (0.35, 0.0),
    (0.35, -6.0),
    (0.35, +6.0),
    (0.24, 0.0),
    (0.46, 0.0),
    (0.30, -3.0),
    (0.30, +3.0),
]


def ensemble_checkpoints_status() -> Dict[str, bool]:
    return {
        "TM": TM_CKPT_PATH.exists(),
        "S2": S2_CKPT_PATH.exists(),
        "C25D": C25D_CKPT_PATH.exists(),
    }


def load_tm_convnext(device_str: str):
    from infer_fullfov_mtl import load_model

    model, dev = load_model(str(TM_CKPT_PATH), device=device_str)
    model.eval()
    return model, dev


def load_s2_maxvit(device_str: str):
    from train_stage2_roi import Stage2HybridMTLNet

    dev = torch.device(device_str)
    ckpt = torch.load(str(S2_CKPT_PATH), map_location=dev, weights_only=False)
    enc = ckpt["encoder_name"]
    img_size = int(ckpt.get("img_size", 384))
    model = Stage2HybridMTLNet(encoder_name=enc, pretrained=False, use_mtl=True).to(dev)
    model.load_state_dict(ckpt["state_dict"], strict=True)
    model.eval()
    return model, dev, img_size


def load_c25d_cine(device_str: str):
    from train_cine25d_roi import Cine25DHybridMTLNet

    dev = torch.device(device_str)
    ckpt = torch.load(str(C25D_CKPT_PATH), map_location=dev, weights_only=False)
    enc = ckpt["encoder_name"]
    arch = ckpt.get("arch_name", "UnetPlusPlus")
    in_ch = int(ckpt.get("in_channels", 7))
    img_size = int(ckpt.get("img_size", 384))
    model = Cine25DHybridMTLNet(
        encoder_name=enc, arch_name=arch, in_channels=in_ch, pretrained=False, use_mtl=True
    ).to(dev)
    model.load_state_dict(ckpt["state_dict"], strict=True)
    model.eval()
    return model, dev, img_size


@torch.no_grad()
def predict_tm_probs(
    model: Any,
    device: torch.device,
    img_disp: np.ndarray,
    use_tta: bool = True,
) -> np.ndarray:
    """Predict native (4, H, W) probabilities using Full-FOV ConvNeXt-S (NO flip)."""
    from infer_fullfov_mtl import letterbox_2d
    from train_stage2_roi import rotate_tensor_2d

    views = TM_TTA_VIEWS if use_tta else [(448, 0.0)]
    H, W = img_disp.shape
    acc = np.zeros((4, H, W), dtype=np.float32)

    for size, angle in views:
        img_pad, (top, left, nh, nw, _, _) = letterbox_2d(img_disp, size=size)
        x = torch.from_numpy(img_pad)[None, None].to(device)
        if abs(angle) > 1e-6:
            x = rotate_tensor_2d(x, angle, mode="bilinear")
        with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
            logits = model(x).float()
        probs = F.softmax(logits, dim=1)
        if abs(angle) > 1e-6:
            probs = rotate_tensor_2d(probs, -angle, mode="bilinear", padding_mode="border")
            probs = probs.clamp(min=0.0)
            probs = probs / probs.sum(dim=1, keepdim=True).clamp(min=1e-7)
        p_crop = probs[:, :, top : top + nh, left : left + nw]
        p_nat = F.interpolate(p_crop, size=(H, W), mode="bilinear", align_corners=False)[0]
        acc += p_nat.cpu().numpy().astype(np.float32)

    acc /= float(len(views))
    acc /= np.maximum(acc.sum(axis=0, keepdims=True), 1e-7)
    return acc


@torch.no_grad()
def predict_s2_probs(
    model: Any,
    device: torch.device,
    img_disp: np.ndarray,
    stage1_fg: np.ndarray,
    img_size: int = 384,
    use_tta: bool = True,
) -> Tuple[np.ndarray, np.ndarray]:
    """Predict native (4, H, W) probabilities using 2D Heart-ROI MaxViT-Tiny (NO flip)."""
    from train_stage2_roi import (
        compute_square_roi_box,
        extract_square_roi,
        normalize_full_image,
        project_roi_probs_to_native,
        rotate_tensor_2d,
    )

    H, W = img_disp.shape
    img_norm = normalize_full_image(img_disp)
    views = S2_TTA_VIEWS if use_tta else [(0.35, 0.0)]
    acc = np.zeros((4, H, W), dtype=np.float32)
    valid_union = np.zeros((H, W), dtype=bool)

    for margin, angle in views:
        box = compute_square_roi_box(stage1_fg, margin, margin, margin, margin)
        roi = extract_square_roi(img_norm, box, out_size=img_size, is_mask=False)
        x = torch.from_numpy(roi)[None, None].to(device)
        if abs(angle) > 1e-6:
            x = rotate_tensor_2d(x, angle, mode="bilinear")
        with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
            logits = model(x).float()
        probs = F.softmax(logits, dim=1)
        if abs(angle) > 1e-6:
            probs = rotate_tensor_2d(probs, -angle, mode="bilinear", padding_mode="border")
            probs = probs.clamp(min=0.0)
            probs = probs / probs.sum(dim=1, keepdim=True).clamp(min=1e-7)
        full_p, vmask = project_roi_probs_to_native(probs[0], box, (H, W))
        acc += full_p
        valid_union |= vmask

    acc /= float(len(views))
    acc /= np.maximum(acc.sum(axis=0, keepdims=True), 1e-7)
    return acc, valid_union


@torch.no_grad()
def predict_c25d_probs(
    model: Any,
    device: torch.device,
    seq_thw: np.ndarray,
    t_idx: int,
    union_fg: np.ndarray,
    stats: Tuple[float, float, float, float],
    summary_2ch: np.ndarray,
    img_size: int = 384,
    use_tta: bool = True,
) -> Tuple[np.ndarray, np.ndarray]:
    """Predict native (4, H, W) probabilities using 7-ch 2.5D Cine-ROI ConvNeXt-S (NO flip)."""
    from train_stage2_roi import (
        compute_square_roi_box,
        project_roi_probs_to_native,
        rotate_tensor_2d,
    )
    from train_cine25d_roi import (
        extract_square_roi_multichannel,
        normalize_frames_with_stats,
        select_cine5_indices,
    )

    T, H, W = seq_thw.shape
    t_indices = select_cine5_indices(t_idx, T, jitter=False)
    raw_5ch = np.stack([seq_thw[ti] for ti in t_indices], axis=0)
    imgs_5ch = normalize_frames_with_stats(raw_5ch, stats)
    imgs_7ch = np.concatenate([imgs_5ch, summary_2ch], axis=0)

    views = C25D_TTA_VIEWS if use_tta else [(0.35, 0.0)]
    acc = np.zeros((4, H, W), dtype=np.float32)
    valid_union = np.zeros((H, W), dtype=bool)

    for margin, angle in views:
        box = compute_square_roi_box(union_fg, margin, margin, margin, margin)
        roi_7ch = extract_square_roi_multichannel(imgs_7ch, box, out_size=img_size)
        x = torch.from_numpy(roi_7ch)[None].to(device)
        if abs(angle) > 1e-6:
            x = rotate_tensor_2d(x, angle, mode="bilinear")
        with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
            logits = model(x).float()
        probs = F.softmax(logits, dim=1)
        if abs(angle) > 1e-6:
            probs = rotate_tensor_2d(probs, -angle, mode="bilinear", padding_mode="border")
            probs = probs.clamp(min=0.0)
            probs = probs / probs.sum(dim=1, keepdim=True).clamp(min=1e-7)
        full_p, vmask = project_roi_probs_to_native(probs[0], box, (H, W))
        acc += full_p
        valid_union |= vmask

    acc /= float(len(views))
    acc /= np.maximum(acc.sum(axis=0, keepdims=True), 1e-7)
    return acc, valid_union


def fuse_ensemble_probs(
    prob_dict: Dict[str, np.ndarray],
    weights: Dict[str, float],
    fusion_mode: str = "geomean",
    roi_valid_mask: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """ROI-aware probability fusion -> (postprocessed_seg_uint8, fused_probs_float16)."""
    roi_keys = {"S2", "C25D"}
    active = [(k, float(w)) for k, w in weights.items() if k in prob_dict and float(w) > 0.0]
    w_sum = sum(w for _, w in active)
    active = [(k, w / w_sum) for k, w in active]

    fullfov_active = [(k, w) for k, w in active if k not in roi_keys]
    has_mixed_roi = (
        roi_valid_mask is not None
        and bool(fullfov_active)
        and any(k in roi_keys for k, _ in active)
    )
    ff_sum = sum(w for _, w in fullfov_active) if fullfov_active else 1.0

    if fusion_mode == "geomean":
        acc = None
        for k, w in active:
            lp = np.log(np.clip(prob_dict[k].astype(np.float32), 1e-6, 1.0))
            acc = (w * lp) if acc is None else (acc + w * lp)
        if has_mixed_roi:
            outside = ~roi_valid_mask
            if np.any(outside):
                acc_ff = None
                for k, w in fullfov_active:
                    wn = w / ff_sum
                    lp = np.log(np.clip(prob_dict[k].astype(np.float32), 1e-6, 1.0))
                    acc_ff = (wn * lp) if acc_ff is None else (acc_ff + wn * lp)
                acc[:, outside] = acc_ff[:, outside]
        # Convert fused log-probs back to normalized probabilities for downstream smoothing
        acc_shift = acc - acc.max(axis=0, keepdims=True)
        exp_p = np.exp(acc_shift)
        probs_fused = exp_p / np.maximum(exp_p.sum(axis=0, keepdims=True), 1e-7)
    else:
        probs_fused = None
        for k, w in active:
            pm = prob_dict[k].astype(np.float32)
            probs_fused = (w * pm) if probs_fused is None else (probs_fused + w * pm)
        if has_mixed_roi:
            outside = ~roi_valid_mask
            if np.any(outside):
                acc_ff = None
                for k, w in fullfov_active:
                    wn = w / ff_sum
                    pm = prob_dict[k].astype(np.float32)
                    acc_ff = (wn * pm) if acc_ff is None else (acc_ff + wn * pm)
                probs_fused[:, outside] = acc_ff[:, outside]
        probs_fused /= np.maximum(probs_fused.sum(axis=0, keepdims=True), 1e-7)

    seg_raw = np.argmax(probs_fused, axis=0).astype(np.uint8)
    seg_pp = postprocess_lv_segmentation(seg_raw)
    return seg_pp, probs_fused.astype(np.float16)


def prepare_sequence_context(seq_data_xyt: np.ndarray) -> Tuple[np.ndarray, Tuple[float, float, float, float], np.ndarray]:
    """Convert nibabel (W, H, T) sequence -> display (T, H, W) + norm stats + (mean_t, std_t)."""
    from train_cine25d_roi import compute_sequence_norm_stats, compute_temporal_summary_maps

    arr = seq_data_xyt.astype(np.float32)
    if arr.ndim == 2:
        arr = arr[..., np.newaxis]
    seq_thw = np.transpose(arr, (2, 1, 0))
    stats = compute_sequence_norm_stats(seq_thw)
    summary_2ch = compute_temporal_summary_maps(seq_thw, stats)
    return seq_thw, stats, summary_2ch


def match_frame_in_sequence(seq_thw: np.ndarray, img_disp: np.ndarray) -> Optional[int]:
    """Locate matching frame index t in seq_thw for a 2D display frame (0% GT used)."""
    if seq_thw.shape[1:] != img_disp.shape:
        return None
    maes = [float(np.mean(np.abs(seq_thw[t] - img_disp))) for t in range(seq_thw.shape[0])]
    best_t = int(np.argmin(maes))
    return best_t if maes[best_t] < 2.0 else None
