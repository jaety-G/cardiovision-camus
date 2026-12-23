"""Optional Hugging Face Model Hub auto-downloader for cloud deployments (e.g. HF Spaces).

Local WSL execution is completely unaffected: when checkpoints already exist under
/home/ayu/bootcamp/, this helper does nothing and makes zero network calls.

When deployed to Hugging Face Spaces (or any fresh host), set:
    HF_MODEL_REPO=<username>/cardiovision-camus-models
(and optionally HF_TOKEN=<read_token> if the model repo is private).
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Dict, Optional, Tuple

REPO_ROOT = Path(__file__).resolve().parent.parent
CACHE_ROOT = Path(os.environ.get("CARDIOVISION_MODELS_DIR", str(REPO_ROOT / "models_cache")))

# Mapping inside the HF Model Hub repository -> local cache path relative to CACHE_ROOT
HF_MODEL_FILES: Tuple[Tuple[str, str], ...] = (
    ("nnunet_fold0/dataset.json", "nnUNet_results/Dataset001_CAMUS/nnUNetTrainer_250epochs__nnUNetResEncUNetMPlans__2d/dataset.json"),
    ("nnunet_fold0/dataset_fingerprint.json", "nnUNet_results/Dataset001_CAMUS/nnUNetTrainer_250epochs__nnUNetResEncUNetMPlans__2d/dataset_fingerprint.json"),
    ("nnunet_fold0/plans.json", "nnUNet_results/Dataset001_CAMUS/nnUNetTrainer_250epochs__nnUNetResEncUNetMPlans__2d/plans.json"),
    ("nnunet_fold0/fold_0/checkpoint_final.safetensors", "nnUNet_results/Dataset001_CAMUS/nnUNetTrainer_250epochs__nnUNetResEncUNetMPlans__2d/fold_0/checkpoint_final.safetensors"),
    ("tm_convnext/best_fullfov_mtl_fold0.pth", "teammate_handoff/best_fullfov_mtl_fold0.pth"),
    ("s2_maxvit/best_stage2_roi_fold0.pth", "stage2_roi_fold0/best_stage2_roi_fold0.pth"),
    ("c25d_cine/best_cine25d_roi_fold0.pth", "cine25d_roi_fold0/best_cine25d_roi_fold0.pth"),
)


def resolve_local_or_cache(primary: Path, cache_rel: str) -> Path:
    """Return local checkpoint path if present, otherwise cached HF download path."""
    if primary.exists():
        return primary
    return CACHE_ROOT / cache_rel


def ensure_models_from_hf(
    nnunet_default_dir: Path,
    tm_path: Path,
    s2_path: Path,
    c25d_path: Path,
) -> Dict[str, Path]:
    """Download missing checkpoints from HF_MODEL_REPO if configured."""
    resolved = {
        "nnunet_dir": nnunet_default_dir if (nnunet_default_dir / "fold_0").exists() else (
            CACHE_ROOT / "nnUNet_results/Dataset001_CAMUS/nnUNetTrainer_250epochs__nnUNetResEncUNetMPlans__2d"
        ),
        "TM": resolve_local_or_cache(tm_path, "teammate_handoff/best_fullfov_mtl_fold0.pth"),
        "S2": resolve_local_or_cache(s2_path, "stage2_roi_fold0/best_stage2_roi_fold0.pth"),
        "C25D": resolve_local_or_cache(c25d_path, "cine25d_roi_fold0/best_cine25d_roi_fold0.pth"),
    }

    hf_repo = os.environ.get("HF_MODEL_REPO", "").strip()
    if not hf_repo:
        try:
            import streamlit as st
            hf_repo = str(st.secrets.get("HF_MODEL_REPO", "")).strip()
        except Exception:
            hf_repo = ""
    if not hf_repo:
        return resolved

    missing = []
    for remote_name, rel_local in HF_MODEL_FILES:
        dst = CACHE_ROOT / rel_local
        if not dst.exists():
            missing.append((remote_name, dst))

    if not missing:
        return resolved

    from huggingface_hub import hf_hub_download

    token: Optional[str] = os.environ.get("HF_TOKEN") or None
    if not token:
        try:
            import streamlit as st
            t_val = str(st.secrets.get("HF_TOKEN", "")).strip()
            token = t_val or None
        except Exception:
            token = None
    for remote_name, dst in missing:
        dst.parent.mkdir(parents=True, exist_ok=True)
        downloaded = Path(
            hf_hub_download(
                repo_id=hf_repo,
                filename=remote_name,
                token=token,
                local_dir=str(CACHE_ROOT / "_hf_tmp"),
            )
        )
        if dst.exists():
            dst.unlink()
        downloaded.replace(dst)

    # Point nnUNet_results env var at cache if local folder didn't exist
    if not (nnunet_default_dir / "fold_0").exists():
        os.environ["nnUNet_results"] = str(CACHE_ROOT / "nnUNet_results")

    return {
        "nnunet_dir": CACHE_ROOT / "nnUNet_results/Dataset001_CAMUS/nnUNetTrainer_250epochs__nnUNetResEncUNetMPlans__2d",
        "TM": resolve_local_or_cache(tm_path, "teammate_handoff/best_fullfov_mtl_fold0.pth"),
        "S2": resolve_local_or_cache(s2_path, "stage2_roi_fold0/best_stage2_roi_fold0.pth"),
        "C25D": resolve_local_or_cache(c25d_path, "cine25d_roi_fold0/best_cine25d_roi_fold0.pth"),
    }
