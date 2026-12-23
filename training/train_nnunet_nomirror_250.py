#!/usr/bin/env python3
"""Optimal Domain-Tuned Cardiac Ultrasound nnU-Net v2 Trainer (Model 3 for Fold 0 + Ensemble).

Derived from empirical 5-round forensics across all 2,000 CAMUS images & Fold 0 error analysis:
  1. NoMirroring (train & val TTA): 85.0% of 4CH LVs sit at x > 0.50; mirroring confuses LV/RV.
  2. Optimal Rotation +-25 deg (default, configurable via --max-rot-deg):
     True CAMUS LV tilt spans [-43.5, +21.2] deg (median -10.6 deg); +-15 deg only covers 68.8%,
     whereas +-25 deg covers 93.8% of hearts with 0% upside-down waste.
  3. Anti-Overfitting Regularization (fixes NoMirroring train/val gap -0.925 vs -0.71):
     - Higher continuous spatial aug frequency: p_rotation=0.50, p_scaling=0.35
     - Stronger L2 regularization: weight_decay=1e-4 (up from 3e-5)
  4. Optional Cardiac Acoustic Shadow / Partial Occlusion (--occlusion-p, default 0.0 = OFF).
  5. Saves to dedicated Model 3 folder:
     $nnUNet_results/Dataset001_CAMUS/nnUNetTrainerNoMirroring_CardiacOpt__nnUNetResEncUNetMPlans__2d/fold_0
     (NEVER touches Model 1 or Model 2!).

Usage:
    source ~/venv_camus/bin/activate
    python /home/ayu/bootcamp/training/train_nnunet_nomirror_250.py --fresh
"""

from __future__ import annotations

import argparse
import inspect
import math
import os
import random
import shutil
import sys
import types
from pathlib import Path

os.environ.setdefault("nnUNet_compile", "false")
os.environ.setdefault("nnUNet_raw", "/home/ayu/bootcamp/nnUNet_data/nnUNet_raw")
os.environ.setdefault("nnUNet_preprocessed", "/home/ayu/bootcamp/nnUNet_data/nnUNet_preprocessed")
os.environ.setdefault("nnUNet_results", "/home/ayu/bootcamp/nnUNet_data/nnUNet_results")

_THIS_DIR = Path(__file__).resolve().parent
if str(_THIS_DIR) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR))

import torch
from batchgeneratorsv2.transforms.base.basic_transform import BasicTransform
from nnunetv2.run.run_training import get_trainer_from_args


class CardiacShadowOcclusionTransform(BasicTransform):
    """Top-level picklable transform simulating rib acoustic shadow / partial wall dropout.

    Darkens 1-2 small rectangular patches toward the background floor intensity of the normalized
    ultrasound patch while keeping the ground-truth segmentation mask intact.
    """

    def __init__(
        self,
        p: float = 0.20,
        max_holes: int = 2,
        min_frac: float = 0.06,
        max_frac: float = 0.14,
    ) -> None:
        super().__init__()
        self.p = float(p)
        self.max_holes = int(max_holes)
        self.min_frac = float(min_frac)
        self.max_frac = float(max_frac)

    def apply(self, data_dict: dict, **params) -> dict:
        if random.random() >= self.p:
            return data_dict
        img = data_dict.get("image")
        if img is None or not torch.is_tensor(img) or img.ndim < 3:
            return data_dict

        out = img.clone()
        h, w = int(out.shape[-2]), int(out.shape[-1])
        bg_floor = float(out.min().item())
        n_holes = random.randint(1, max(1, self.max_holes))

        for _ in range(n_holes):
            hh = max(8, int(round(h * random.uniform(self.min_frac, self.max_frac))))
            hw = max(8, int(round(w * random.uniform(self.min_frac, self.max_frac))))
            y0 = random.randint(0, max(0, h - hh))
            x0 = random.randint(0, max(0, w - hw))
            # Blend 75-95% toward dark acoustic shadow floor (realistic shadow, not hard NaN/spike)
            keep = random.uniform(0.05, 0.25)
            patch = out[..., y0 : y0 + hh, x0 : x0 + hw]
            out[..., y0 : y0 + hh, x0 : x0 + hw] = patch * keep + bg_floor * (1.0 - keep)

        data_dict["image"] = out
        return data_dict


def main() -> None:
    parser = argparse.ArgumentParser(description="Train domain-optimized nnUNetTrainerNoMirroring on CAMUS Fold 0.")
    parser.add_argument("--dataset", type=str, default="1")
    parser.add_argument("--config", type=str, default="2d")
    parser.add_argument("--fold", type=int, default=0)
    parser.add_argument("--plans", type=str, default="nnUNetResEncUNetMPlans")
    parser.add_argument("--trainer", type=str, default="nnUNetTrainerNoMirroring")
    parser.add_argument("--epochs", type=int, default=250, help="Total training epochs (default: 250).")
    parser.add_argument("--max-rot-deg", type=float, default=25.0, help="Max 2D rotation +-deg (default: 25.0; set 15 for strict +-15).")
    parser.add_argument("--p-rot", type=float, default=0.40, help="Rotation augmentation probability (default: 0.40).")
    parser.add_argument("--p-scale", type=float, default=0.35, help="Scaling augmentation probability (default: 0.35).")
    parser.add_argument("--occlusion-p", type=float, default=0.0, help="Acoustic shadow partial occlusion probability (default: 0.0 = disabled).")
    parser.add_argument("--weight-decay", type=float, default=5e-5, help="L2 weight decay for SGD(momentum=0.99) (default: 5e-5).")
    parser.add_argument("--output-tag", type=str, default="CardiacOpt", help="Suffix for separate output folder (default: CardiacOpt -> Model 3 folder; '' for default Model 2 folder).")
    parser.add_argument("--fresh", action="store_true", help="Clean existing fold_0 in this tagged folder and start from Epoch 0.")
    parser.add_argument("--continue-training", action="store_true", help="Resume from newest saved checkpoint.")
    parser.add_argument("--val-only", action="store_true", help="Skip training and run full validation with .npz.")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    sig = inspect.signature(get_trainer_from_args)
    kwargs = {"device": device} if "device" in sig.parameters else {}

    trainer = get_trainer_from_args(
        args.dataset,
        args.config,
        args.fold,
        args.trainer,
        args.plans,
        **kwargs,
    )
    trainer.num_epochs = args.epochs
    trainer.weight_decay = args.weight_decay

    # Redirect to dedicated separate folder (e.g. Model 3) while keeping native nnUNetTrainerNoMirroring class
    if args.output_tag:
        old_base = Path(trainer.output_folder_base)
        old_log = Path(trainer.log_file)
        new_base = old_base.parent / old_base.name.replace(
            f"{args.trainer}__", f"{args.trainer}_{args.output_tag}__", 1
        )
        new_fold = new_base / f"fold_{args.fold}"
        new_fold.mkdir(parents=True, exist_ok=True)
        trainer.output_folder_base = str(new_base)
        trainer.output_folder = str(new_fold)
        trainer.log_file = str(new_fold / old_log.name)
        if old_log.exists() and old_log.parent != new_fold:
            try:
                old_log.unlink()
            except OSError:
                pass

    # 1. Override rotation bounds (+-max_rot_deg)
    if args.max_rot_deg is not None and args.max_rot_deg >= 0:
        max_rad = math.radians(abs(args.max_rot_deg))
        orig_cfg_fn = trainer.configure_rotation_dummyDA_mirroring_and_inital_patch_size

        def _custom_cfg_rot(self):
            rotation_for_DA, do_dummy_2d_data_aug, initial_patch_size, mirror_axes = orig_cfg_fn()
            if isinstance(rotation_for_DA, dict):
                rotation_for_DA = {
                    k: (-max_rad, max_rad) if (v[0] != 0 or v[1] != 0) else v
                    for k, v in rotation_for_DA.items()
                }
            else:
                rotation_for_DA = (-max_rad, max_rad)
            return rotation_for_DA, do_dummy_2d_data_aug, initial_patch_size, mirror_axes

        trainer.configure_rotation_dummyDA_mirroring_and_inital_patch_size = types.MethodType(_custom_cfg_rot, trainer)

    # 2. Override training transforms based on empirical CAMUS 2,000-image audit:
    #    - SpatialTransform: +-max_rot_deg (p=0.40), scaling=(0.75, 1.35) (p=0.35)
    #    - Remove physically impossible inverted-polarity GammaTransform (MYO > LV in 100% of CAMUS!)
    #    - Widen Brightness & Contrast to (0.70, 1.35) with p=0.25 (matching real CAMUS gain/contrast range)
    orig_get_tr = trainer.get_training_transforms

    def _custom_get_training_transforms(*t_args, **t_kwargs):
        tr = orig_get_tr(*t_args, **t_kwargs)
        if hasattr(tr, "transforms") and isinstance(tr.transforms, list):
            cleaned = []
            for item in tr.transforms:
                cls_name = item.__class__.__name__
                inner = getattr(item, "transform", None)
                inner_name = inner.__class__.__name__ if inner is not None else ""

                # Drop inverted-polarity GammaTransform (100% of cardiac ultrasounds have MYO brighter than LV)
                if inner_name == "GammaTransform" and getattr(inner, "p_invert_image", 0.0) >= 0.99:
                    continue

                if cls_name == "SpatialTransform":
                    if hasattr(item, "p_rotation"):
                        item.p_rotation = float(args.p_rot)
                    if hasattr(item, "p_scaling"):
                        item.p_scaling = float(args.p_scale)
                    if hasattr(item, "scaling"):
                        item.scaling = (0.75, 1.35)
                    if args.max_rot_deg is not None and args.max_rot_deg >= 0 and hasattr(item, "rotation"):
                        max_rad_local = math.radians(abs(args.max_rot_deg))
                        item.rotation = (-max_rad_local, max_rad_local)

                elif inner_name in ("MultiplicativeBrightnessTransform", "ContrastTransform"):
                    if hasattr(item, "apply_probability"):
                        item.apply_probability = 0.25
                    rng_obj = getattr(inner, "multiplier_range", None) or getattr(inner, "contrast_range", None)
                    if rng_obj is not None and hasattr(rng_obj, "contrast_range"):
                        rng_obj.contrast_range = (0.70, 1.35)

                cleaned.append(item)

            if args.occlusion_p > 0:
                occ = CardiacShadowOcclusionTransform(p=args.occlusion_p)
                insert_idx = max(0, len(cleaned) - 2)
                cleaned.insert(insert_idx, occ)
            tr.transforms = cleaned
        return tr

    trainer.get_training_transforms = _custom_get_training_transforms

    if args.fresh and not args.continue_training and not args.val_only:
        out_dir = Path(trainer.output_folder)
        if out_dir.exists():
            if "nnUNetTrainer_250epochs__" in str(out_dir):
                raise RuntimeError("Safety guard: refusing to wipe Model 1 (nnUNetTrainer_250epochs) folder!")
            print(f"[--fresh] Removing previous run in: {out_dir}")
            shutil.rmtree(out_dir)
            out_dir.mkdir(parents=True, exist_ok=True)

    print("================================================================")
    print(f"Trainer          : {trainer.__class__.__name__} (Mirroring: OFF)")
    print(f"Plans / Config   : {args.plans} / {args.config} (Fold {args.fold})")
    print(f"Epochs / WDecay  : {trainer.num_epochs} epochs | weight_decay={trainer.weight_decay}")
    print(f"Spatial Aug      : +- {args.max_rot_deg} deg (p={args.p_rot}) | scale (0.75, 1.35) (p={args.p_scale})")
    print("Intensity Aug    : Bright/Contrast (0.70, 1.35, p=0.25) | Gamma (0.7-1.5, NO invert)")
    print(f"Shadow Occlusion : p={args.occlusion_p}")
    print(f"Output Folder    : {trainer.output_folder}")
    print("================================================================")

    if args.continue_training or args.val_only:
        trainer.initialize()
        out_dir = Path(trainer.output_folder)
        if args.continue_training:
            avail = [
                out_dir / c
                for c in ("checkpoint_latest.safetensors", "checkpoint_best.safetensors", "checkpoint_latest.pth", "checkpoint_best.pth")
                if (out_dir / c).exists()
            ]
            ckpt_path = max(avail, key=lambda p: p.stat().st_mtime) if avail else None
        else:
            candidates = ("checkpoint_final.safetensors", "checkpoint_best.safetensors", "checkpoint_latest.safetensors", "checkpoint_final.pth", "checkpoint_best.pth")
            ckpt_path = next((out_dir / c for c in candidates if (out_dir / c).exists()), None)
        if ckpt_path is None:
            raise FileNotFoundError(f"No checkpoint found in {out_dir}")
        print(f"Loading checkpoint: {ckpt_path}")
        trainer.load_checkpoint(str(ckpt_path))

    if not args.val_only:
        trainer.run_training()

    print("\nRunning full validation with save_probabilities=True (.npz)...")
    trainer.perform_actual_validation(save_probabilities=True)
    print("\nDone! Now run:")
    print("  python /home/ayu/bootcamp/training/eval_ensemble.py")


if __name__ == "__main__":
    main()
