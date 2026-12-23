#!/usr/bin/env python3
"""Baseline 2D LV segmentation trainer: smp.Unet("resnet34", in_channels=1, classes=2).

Supports BOTH data directory layouts automatically:
  1. nnU-Net raw layout:   <data-dir>/imagesTr/CAMUS_patient0001_4CH_ED_0000.nii.gz
                           <data-dir>/labelsTr/CAMUS_patient0001_4CH_ED.nii.gz
  2. Original CAMUS layout: <data-dir>/patient0001/patient0001_4CH_ED.nii.gz
                            <data-dir>/patient0001/patient0001_4CH_ED_gt.nii.gz

Uses the exact same Fold 0 patient split (splits_final.json: 1,600 train / 400 val) as nnU-Net v2.
Includes cardiac-safe ultrasound augmentations matching the bootcamp guide (NO horizontal flip!):
  - Rotation within +-15 deg + mild scale/shift
  - Brightness / contrast jitter
  - Gaussian blur (poor image quality simulation) + mild Gaussian noise

Usage:
    # Local / WSL (with nnUNet_raw):
    python train_baseline_unet.py --epochs 40 --batch-size 16

    # Teammate PC / Google Colab (with original CAMUS database_nifti + splits_final.json):
    python train_baseline_unet.py \
        --data-dir /path/to/database_nifti \
        --splits-file ./splits_final.json \
        --epochs 40 --batch-size 16
"""

from __future__ import annotations

import argparse
import json
import os
import random
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import nibabel as nib
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

_HERE = Path(__file__).resolve().parent
_WEB_DIR = _HERE.parent / "web"
for _p in (_HERE, _WEB_DIR):
    if _p.is_dir() and str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from eval_lv import parse_case_id, print_comparison_table, summarize_values
from lv_metrics import compute_dice

DEFAULT_RAW_DIR = Path(
    os.environ.get("nnUNet_raw", "/home/ayu/bootcamp/nnUNet_data/nnUNet_raw")
) / "Dataset001_CAMUS"
DEFAULT_SPLITS_FILE = Path(
    os.environ.get("nnUNet_preprocessed", "/home/ayu/bootcamp/nnUNet_data/nnUNet_preprocessed")
) / "Dataset001_CAMUS" / "splits_final.json"
DEFAULT_OUTPUT_DIR = Path("./eval_outputs")
DEFAULT_CKPT_DIR = Path("./baseline_unet_fold0")


def seed_everything(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def zscore_normalize(img: np.ndarray) -> np.ndarray:
    mean = float(img.mean())
    std = float(img.std())
    if std < 1e-6:
        return img - mean
    return (img - mean) / std


def resize_2d_tensor(arr: np.ndarray, size: int, is_mask: bool) -> torch.Tensor:
    """Resize 2D array (H, W) to (1, size, size) or (size, size) using torch interpolate."""
    t = torch.from_numpy(arr.astype(np.float32))[None, None, :, :]
    mode = "nearest" if is_mask else "bilinear"
    kwargs = {} if is_mask else {"align_corners": False}
    resized = F.interpolate(t, size=(size, size), mode=mode, **kwargs)
    if is_mask:
        return resized[0, 0].long()
    return resized[0]  # (1, size, size)


def _gaussian_blur_2d(img: torch.Tensor, sigma: float) -> torch.Tensor:
    """Apply separable 2D Gaussian blur to a (1, H, W) tensor using pure PyTorch."""
    radius = max(1, int(round(2.5 * sigma)))
    coords = torch.arange(-radius, radius + 1, dtype=img.dtype, device=img.device)
    kernel_1d = torch.exp(-(coords ** 2) / (2.0 * sigma * sigma))
    kernel_1d = kernel_1d / kernel_1d.sum()

    x = img.unsqueeze(0)  # (1, 1, H, W)
    k_h = kernel_1d.view(1, 1, 1, -1)
    k_v = kernel_1d.view(1, 1, -1, 1)
    x = F.pad(x, (radius, radius, 0, 0), mode="reflect")
    x = F.conv2d(x, k_h)
    x = F.pad(x, (0, 0, radius, radius), mode="reflect")
    x = F.conv2d(x, k_v)
    return x[0]


def apply_safe_ultrasound_aug(img: torch.Tensor, mask: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """Cardiac-safe 2D augmentations (NO horizontal flip to avoid LV/RV swap)."""
    # 1. Rotation within +-15 deg + mild scale (0.9..1.1) + shift (-5%..5%)
    if random.random() < 0.5:
        angle = random.uniform(-15.0, 15.0) * (np.pi / 180.0)
        scale = random.uniform(0.90, 1.10)
        tx = random.uniform(-0.05, 0.05)
        ty = random.uniform(-0.05, 0.05)

        cos_a = float(np.cos(angle)) / scale
        sin_a = float(np.sin(angle)) / scale
        theta = torch.tensor(
            [[[cos_a, -sin_a, tx], [sin_a, cos_a, ty]]],
            dtype=torch.float32,
        )
        grid = F.affine_grid(theta, size=(1, 1, img.shape[1], img.shape[2]), align_corners=False)
        img = F.grid_sample(img.unsqueeze(0), grid, mode="bilinear", padding_mode="zeros", align_corners=False)[0]
        mask_f = mask.float().unsqueeze(0).unsqueeze(0)
        mask = F.grid_sample(mask_f, grid, mode="nearest", padding_mode="zeros", align_corners=False)[0, 0].long()

    # 2. Brightness / contrast jitter (mimics ultrasound machine gain differences)
    if random.random() < 0.5:
        alpha = random.uniform(0.80, 1.20)
        beta = random.uniform(-0.15, 0.15)
        img = img * alpha + beta

    # 3. Gaussian blur (mimics poor acoustic window / blurry ultrasound quality)
    if random.random() < 0.35:
        sigma = random.uniform(0.6, 1.5)
        img = _gaussian_blur_2d(img, sigma=sigma)

    # 4. Mild Gaussian noise
    if random.random() < 0.25:
        sigma = random.uniform(0.02, 0.08)
        img = img + torch.randn_like(img) * sigma

    return img, mask


def resolve_case_paths(data_dir: Path, case_id: str) -> Tuple[Path, Path]:
    """Resolve image and GT paths for either nnUNet_raw or original CAMUS database_nifti."""
    if (data_dir / "imagesTr").is_dir() and (data_dir / "labelsTr").is_dir():
        return (
            data_dir / "imagesTr" / f"{case_id}_0000.nii.gz",
            data_dir / "labelsTr" / f"{case_id}.nii.gz",
        )
    # Original CAMUS layout: <data_dir>/patient0001/patient0001_4CH_ED.nii.gz
    _, pid, view, phase = parse_case_id(case_id)
    stem = f"{pid}_{view}_{phase}"
    return (
        data_dir / pid / f"{stem}.nii.gz",
        data_dir / pid / f"{stem}_gt.nii.gz",
    )


class CAMUSFold0Dataset(Dataset):
    def __init__(
        self,
        case_ids: List[str],
        data_dir: Path,
        img_size: int = 256,
        num_classes: int = 2,
        augment: bool = False,
        return_orig_gt: bool = False,
    ) -> None:
        self.case_ids = case_ids
        self.data_dir = data_dir
        self.img_size = img_size
        self.num_classes = num_classes
        self.augment = augment
        self.return_orig_gt = return_orig_gt

    def __len__(self) -> int:
        return len(self.case_ids)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        cid = self.case_ids[idx]
        img_path, lbl_path = resolve_case_paths(self.data_dir, cid)

        img_raw = nib.load(str(img_path)).get_fdata(dtype=np.float32)
        lbl_raw = np.rint(nib.load(str(lbl_path)).get_fdata()).astype(np.uint8)

        img_2d = (img_raw[..., 0] if img_raw.ndim == 3 else img_raw).T
        lbl_full = (lbl_raw[..., 0] if lbl_raw.ndim == 3 else lbl_raw).T
        if self.num_classes == 2:
            mask_2d = (lbl_full == 1).astype(np.uint8)
        else:
            mask_2d = np.clip(lbl_full, 0, self.num_classes - 1).astype(np.uint8)

        img_norm = zscore_normalize(img_2d)
        img_t = resize_2d_tensor(img_norm, self.img_size, is_mask=False)
        mask_t = resize_2d_tensor(mask_2d, self.img_size, is_mask=True)

        if self.augment:
            img_t, mask_t = apply_safe_ultrasound_aug(img_t, mask_t)

        item: Dict[str, Any] = {
            "case_id": cid,
            "image": img_t,
            "mask": mask_t,
            "orig_h": int(lbl_full.shape[0]),
            "orig_w": int(lbl_full.shape[1]),
        }
        if self.return_orig_gt:
            item["orig_gt_lv"] = (lbl_full == 1).astype(np.uint8)
        return item


class MultiClassDiceCELoss(nn.Module):
    def __init__(self, num_classes: int = 2, smooth: float = 1e-5) -> None:
        super().__init__()
        self.num_classes = num_classes
        self.ce = nn.CrossEntropyLoss()
        self.smooth = smooth

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        ce_loss = self.ce(logits, targets)
        probs = torch.softmax(logits, dim=1)
        dice_losses = []
        for cls_idx in range(1, self.num_classes):
            p_c = probs[:, cls_idx]
            t_c = (targets == cls_idx).float()
            inter = (p_c * t_c).sum(dim=(1, 2))
            denom = p_c.sum(dim=(1, 2)) + t_c.sum(dim=(1, 2))
            dice_losses.append(1.0 - ((2.0 * inter + self.smooth) / (denom + self.smooth)).mean())
        dice_loss = sum(dice_losses) / len(dice_losses)
        return 0.5 * ce_loss + 0.5 * dice_loss


def build_model(encoder_name: str, encoder_weights: str | None, num_classes: int) -> nn.Module:
    import segmentation_models_pytorch as smp

    weights = None if (encoder_weights is None or encoder_weights.lower() == "none") else encoder_weights
    return smp.Unet(
        encoder_name=encoder_name,
        encoder_weights=weights,
        in_channels=1,
        classes=num_classes,
    )


@torch.no_grad()
def evaluate_validation(
    model: nn.Module,
    val_ds: CAMUSFold0Dataset,
    device: torch.device,
) -> Tuple[List[Dict[str, Any]], float]:
    """Evaluate LV (label=1) Dice at both original resolution (fair vs nnU-Net) and 256x256."""
    model.eval()
    rows: List[Dict[str, Any]] = []
    infer_times_ms: List[float] = []

    if len(val_ds) > 0:
        sample = val_ds[0]["image"].unsqueeze(0).to(device)
        for _ in range(3):
            _ = model(sample)
        if device.type == "cuda":
            torch.cuda.synchronize()

    for idx in range(len(val_ds)):
        item = val_ds[idx]
        x = item["image"].unsqueeze(0).to(device)
        gt_256 = item["mask"].numpy()
        orig_gt_lv = item["orig_gt_lv"]
        orig_h, orig_w = item["orig_h"], item["orig_w"]

        if device.type == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        logits = model(x)
        if device.type == "cuda":
            torch.cuda.synchronize()
        infer_times_ms.append((time.perf_counter() - t0) * 1000.0)

        pred_256 = torch.argmax(logits, dim=1)[0].cpu().numpy()
        logits_orig = F.interpolate(logits, size=(orig_h, orig_w), mode="bilinear", align_corners=False)
        pred_orig = torch.argmax(logits_orig, dim=1)[0].cpu().numpy()

        cid = item["case_id"]
        _, pid, view, phase = parse_case_id(cid)
        rows.append(
            {
                "case_id": cid,
                "patient_id": pid,
                "view": view,
                "phase": phase,
                "lv_dice": compute_dice(pred_orig == 1, orig_gt_lv == 1),
                "lv_dice_256": compute_dice(pred_256 == 1, gt_256 == 1),
            }
        )

    mean_ms = float(np.mean(infer_times_ms)) if infer_times_ms else 0.0
    return rows, mean_ms


def main() -> None:
    parser = argparse.ArgumentParser(description="Train baseline smp.Unet(resnet34) on CAMUS Fold 0.")
    parser.add_argument("--data-dir", "--raw-dir", dest="data_dir", type=Path, default=DEFAULT_RAW_DIR,
                        help="Path to Dataset001_CAMUS OR original CAMUS database_nifti directory.")
    parser.add_argument("--splits-file", type=Path, default=DEFAULT_SPLITS_FILE)
    parser.add_argument("--ckpt-dir", type=Path, default=DEFAULT_CKPT_DIR)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--run-name", type=str, default="eval_baseline_fold0",
                        help="Output JSON basename (without .json).")
    parser.add_argument("--encoder", type=str, default="resnet34")
    parser.add_argument("--classes", type=int, default=2, choices=[2, 4],
                        help="2 = binary LV (guide baseline), 4 = 3-structure multi-class (BG/LV/MYO/LA).")
    parser.add_argument("--img-size", type=int, default=256)
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--encoder-weights", type=str, default="imagenet", help="'imagenet' or 'none'")
    parser.add_argument("--no-aug", action="store_true", help="Disable data augmentation (for ablation study).")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", type=str, default="auto", choices=["auto", "cuda", "cpu"])
    parser.add_argument("--eval-only", action="store_true", help="Skip training and evaluate saved best checkpoint.")
    args = parser.parse_args()

    seed_everything(args.seed)
    device = torch.device(
        ("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else args.device
    )
    use_aug = not args.no_aug
    print(
        f"[Baseline U-Net] encoder={args.encoder}, classes={args.classes}, img_size={args.img_size}, "
        f"epochs={args.epochs}, bs={args.batch_size}, aug={use_aug}, device={device}"
    )

    splits = json.loads(args.splits_file.read_text(encoding="utf-8"))
    train_ids: List[str] = splits[0]["train"]
    val_ids: List[str] = splits[0]["val"]
    print(f"[Fold 0 Split] train={len(train_ids)}, val={len(val_ids)} | data_dir={args.data_dir}")

    # Sanity check first file exists
    sample_img, sample_lbl = resolve_case_paths(args.data_dir, train_ids[0])
    if not sample_img.exists() or not sample_lbl.exists():
        raise FileNotFoundError(
            f"Could not find sample files at {sample_img} / {sample_lbl}. "
            "Check --data-dir (supports Dataset001_CAMUS or CAMUS database_nifti)."
        )

    train_ds = CAMUSFold0Dataset(
        train_ids, args.data_dir, img_size=args.img_size, num_classes=args.classes, augment=use_aug
    )
    val_ds_fast = CAMUSFold0Dataset(
        val_ids, args.data_dir, img_size=args.img_size, num_classes=args.classes, augment=False
    )
    val_ds_orig = CAMUSFold0Dataset(
        val_ids, args.data_dir, img_size=args.img_size, num_classes=args.classes, augment=False, return_orig_gt=True
    )

    train_loader = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=(device.type == "cuda"),
        drop_last=True,
    )
    val_loader = DataLoader(
        val_ds_fast,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=(device.type == "cuda"),
    )

    model = build_model(args.encoder, args.encoder_weights, args.classes).to(device)
    args.ckpt_dir.mkdir(parents=True, exist_ok=True)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    best_ckpt_path = args.ckpt_dir / f"{args.run_name}_best.pt"

    train_elapsed_s = 0.0
    best_val_dice = -1.0

    if not args.eval_only:
        criterion = MultiClassDiceCELoss(num_classes=args.classes)
        optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=1e-5)
        scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda"))

        t_train_start = time.perf_counter()
        history: List[Dict[str, float]] = []

        for epoch in range(1, args.epochs + 1):
            t_ep = time.perf_counter()
            model.train()
            train_loss_sum = 0.0
            for batch in train_loader:
                imgs = batch["image"].to(device, non_blocking=True)
                masks = batch["mask"].to(device, non_blocking=True)

                optimizer.zero_grad(set_to_none=True)
                with torch.amp.autocast(device_type=device.type, enabled=(device.type == "cuda")):
                    logits = model(imgs)
                    loss = criterion(logits, masks)
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
                train_loss_sum += float(loss.item())

            scheduler.step()
            train_loss = train_loss_sum / max(1, len(train_loader))

            model.eval()
            val_dices: List[float] = []
            with torch.no_grad():
                for batch in val_loader:
                    imgs = batch["image"].to(device, non_blocking=True)
                    masks = batch["mask"].numpy()
                    with torch.amp.autocast(device_type=device.type, enabled=(device.type == "cuda")):
                        preds = torch.argmax(model(imgs), dim=1).cpu().numpy()
                    for p, g in zip(preds, masks):
                        val_dices.append(compute_dice(p == 1, g == 1))

            val_dice = float(np.mean(val_dices))
            ep_sec = time.perf_counter() - t_ep
            history.append({"epoch": epoch, "train_loss": train_loss, "val_dice_256": val_dice, "sec": ep_sec})

            marker = ""
            if val_dice > best_val_dice:
                best_val_dice = val_dice
                torch.save({"epoch": epoch, "model_state_dict": model.state_dict(), "val_dice_256": val_dice}, best_ckpt_path)
                marker = " *BEST*"
            print(
                f"Epoch {epoch:02d}/{args.epochs} | loss={train_loss:.4f} | "
                f"val_lv_dice(256)={val_dice:.4f} | lr={scheduler.get_last_lr()[0]:.2e} | {ep_sec:.1f}s{marker}"
            )

        train_elapsed_s = time.perf_counter() - t_train_start
        (args.ckpt_dir / f"{args.run_name}_history.json").write_text(json.dumps(history, indent=2), encoding="utf-8")
        print(f"Training completed in {train_elapsed_s / 60.0:.2f} min (best val_dice_256={best_val_dice:.4f})")

    ckpt = torch.load(best_ckpt_path, map_location=device, weights_only=True)
    model.load_state_dict(ckpt["model_state_dict"])

    rows, mean_ms = evaluate_validation(model, val_ds_orig, device)
    overall_lv = summarize_values([r["lv_dice"] for r in rows])
    overall_lv_256 = summarize_values([r["lv_dice_256"] for r in rows])
    by_view = {v: summarize_values([r["lv_dice"] for r in rows if r["view"] == v]) for v in ("4CH", "2CH")}
    by_phase = {p: summarize_values([r["lv_dice"] for r in rows if r["phase"] == p]) for p in ("ED", "ES")}
    by_view_phase = {
        f"{v}_{p}": summarize_values([r["lv_dice"] for r in rows if r["view"] == v and r["phase"] == p])
        for v in ("4CH", "2CH")
        for p in ("ED", "ES")
    }

    report = {
        "model": f"smp.Unet({args.encoder}, classes={args.classes}, {args.img_size}x{args.img_size}, {args.epochs}ep, aug={use_aug}, Fold 0)",
        "checkpoint": str(best_ckpt_path),
        "best_epoch": int(ckpt.get("epoch", -1)),
        "train_elapsed_sec": round(train_elapsed_s, 1),
        "inference_ms_per_image": round(mean_ms, 2),
        "num_cases": len(rows),
        "overall": {
            "lv_dice": overall_lv,
            "lv_dice_256": overall_lv_256,
        },
        "by_view": by_view,
        "by_phase": by_phase,
        "by_view_phase": by_view_phase,
        "worst_cases": sorted(rows, key=lambda r: r["lv_dice"])[:10],
    }

    baseline_json = args.output_dir / f"{args.run_name}.json"
    baseline_json.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")

    print(f"\n=== Baseline smp.Unet({args.encoder}) Fold 0 Evaluation ({len(rows)} cases) ===")
    print(f"Overall LV Dice (Orig Res) : {overall_lv['mean']:.4f} ± {overall_lv['std']:.4f} (median={overall_lv['median']:.4f})")
    print(f"Overall LV Dice (256x256)  : {overall_lv_256['mean']:.4f} ± {overall_lv_256['std']:.4f}")
    print(f"4CH LV Dice                : {by_view['4CH']['mean']:.4f} ± {by_view['4CH']['std']:.4f}")
    print(f"2CH LV Dice                : {by_view['2CH']['mean']:.4f} ± {by_view['2CH']['std']:.4f}")
    print(f"ED  LV Dice                : {by_phase['ED']['mean']:.4f} ± {by_phase['ED']['std']:.4f}")
    print(f"ES  LV Dice                : {by_phase['ES']['mean']:.4f} ± {by_phase['ES']['std']:.4f}")
    print(f"Inference Speed            : {mean_ms:.2f} ms/image ({device})")
    print(f"Saved report -> {baseline_json}")

    nnunet_json = args.output_dir / "eval_nnunet_fold0.json"
    if nnunet_json.exists():
        print_comparison_table(nnunet_json, baseline_json)


if __name__ == "__main__":
    main()
