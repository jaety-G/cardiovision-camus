"""Upload the 4 final CardioVision model weights + nnU-Net metadata JSONs to Hugging Face Hub.

Total upload size: ~960 MB (100% free on Hugging Face Model Hub!).
    - nnU-Net v2 ResEnc-M (checkpoint_final.safetensors + 3 JSONs) : ~404 MB
    - ConvNeXt-S Full-FOV MTL (best_fullfov_mtl_fold0.pth)            : ~205 MB
    - MaxViT-Tiny Heart-ROI (best_stage2_roi_fold0.pth)               : ~135 MB
    - 7ch 2.5D Cine-ROI (best_cine25d_roi_fold0.pth)                  : ~216 MB

Usage (run inside WSL):
    source ~/venv_camus/bin/activate
    hf auth login   # (or huggingface-cli login)
    python /home/ayu/bootcamp/scripts/upload_models_to_hf.py --repo <YOUR_HF_USERNAME>/cardiovision-camus-models
"""

from __future__ import annotations

import argparse
from pathlib import Path
from huggingface_hub import HfApi

ROOT = Path("/home/ayu/bootcamp")
NN_BASE = (
    ROOT
    / "nnUNet_data/nnUNet_results/Dataset001_CAMUS"
    / "nnUNetTrainer_250epochs__nnUNetResEncUNetMPlans__2d"
)

UPLOAD_MAP = [
    (NN_BASE / "dataset.json", "nnunet_fold0/dataset.json"),
    (NN_BASE / "dataset_fingerprint.json", "nnunet_fold0/dataset_fingerprint.json"),
    (NN_BASE / "plans.json", "nnunet_fold0/plans.json"),
    (NN_BASE / "fold_0/checkpoint_final.safetensors", "nnunet_fold0/fold_0/checkpoint_final.safetensors"),
    (ROOT / "teammate_handoff/best_fullfov_mtl_fold0.pth", "tm_convnext/best_fullfov_mtl_fold0.pth"),
    (ROOT / "stage2_roi_fold0/best_stage2_roi_fold0.pth", "s2_maxvit/best_stage2_roi_fold0.pth"),
    (ROOT / "cine25d_roi_fold0/best_cine25d_roi_fold0.pth", "c25d_cine/best_cine25d_roi_fold0.pth"),
]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo", required=True, help="HF Model repo id, e.g. username/cardiovision-camus-models")
    parser.add_argument("--private", action="store_true", help="Create as private model repository")
    args = parser.parse_args()

    api = HfApi()
    api.create_repo(repo_id=args.repo, repo_type="model", private=args.private, exist_ok=True)

    for src, dst in UPLOAD_MAP:
        if not src.exists():
            raise FileNotFoundError(f"Missing required file: {src}")
        mb = src.stat().st_size / (1024 * 1024)
        print(f"Uploading {src.name} ({mb:.1f} MB) -> {args.repo}/{dst} ...", flush=True)
        api.upload_file(
            path_or_fileobj=str(src),
            path_in_repo=dst,
            repo_id=args.repo,
            repo_type="model",
        )
    print(f"\n[DONE] All 4 final models uploaded -> https://huggingface.co/{args.repo}")


if __name__ == "__main__":
    main()
