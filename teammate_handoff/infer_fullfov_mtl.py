"""
Standalone Inference Script for Full-FOV ConvNeXt-Small U-Net + Anatomical MTL (CAMUS 4-class)
- Classes: 0=Background, 1=LV_endo, 2=LV_myo, 3=LA
- Input: Single 2D echocardiography image (.nii.gz, .nii, .mhd) via SimpleITK (upright orientation)
- Output:
    * Native-resolution uint8 segmentation mask (.nii.gz) with exact original spacing/header
    * Optional Softmax probability map (.npz, key='probabilities', shape=(4, H, W), float16) for Soft-Voting Ensemble
- Inference overhead of Aux Heads: 0ms (training-only heads are disabled in eval mode)

Install:
    pip install torch segmentation-models-pytorch timm SimpleITK numpy

CLI Example:
    python infer_fullfov_mtl.py --input ./imagesTs --output ./preds_out --ckpt best_fullfov_mtl_fold0.pth --save_probs

Python API Example:
    from infer_fullfov_mtl import load_model, predict_nifti
    model, device = load_model("best_fullfov_mtl_fold0.pth")
    mask, probs = predict_nifti(model, device, "patient0039_4CH_ED_0000.nii.gz")
"""

import argparse
from pathlib import Path

import numpy as np
import SimpleITK as sitk
import torch
if not hasattr(torch.jit, "interface"):
    torch.jit.interface = lambda x: x
import torch.nn as nn
import torch.nn.functional as F
import segmentation_models_pytorch as smp


class AnatomicalMTLNet(nn.Module):
    def __init__(
        self,
        encoder_name: str = "tu-convnext_small.fb_in22k_ft_in1k_384",
        use_mtl: bool = True,
    ):
        super().__init__()
        self.use_mtl = use_mtl
        self.seg_model = smp.Unet(
            encoder_name=encoder_name,
            encoder_weights=None,  # No internet download needed when loading trained checkpoint
            in_channels=1,
            classes=4,
            decoder_channels=(256, 128, 64, 32, 32),
        )
        if use_mtl:
            dec_ch = self.seg_model.segmentation_head[0].in_channels
            self.aux_kp_head = nn.Conv2d(dec_ch, 3, kernel_size=1)
            self.aux_sdf_head = nn.Conv2d(dec_ch, 1, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        feats = self.seg_model.encoder(x)
        dec = self.seg_model.decoder(feats)
        logits = self.seg_model.segmentation_head(dec)
        if self.training and self.use_mtl:
            pred_kp = torch.sigmoid(self.aux_kp_head(dec))
            pred_sdf = torch.tanh(self.aux_sdf_head(dec))
            return logits, pred_kp, pred_sdf
        return logits


def letterbox_2d(img_2d: np.ndarray, size: int = 448):
    """Aspect-ratio-preserving Full-FOV resize + Z-score normalization BEFORE zero-padding."""
    H, W = img_2d.shape
    scale = size / float(max(H, W))
    nh = max(1, min(size, int(round(H * scale))))
    nw = max(1, min(size, int(round(W * scale))))
    top = (size - nh) // 2
    left = (size - nw) // 2

    im = img_2d.astype(np.float32)
    im = (im - im.mean()) / (im.std() + 1e-8)
    im_r = F.interpolate(
        torch.from_numpy(im)[None, None], size=(nh, nw), mode="bilinear", align_corners=False
    )[0, 0].numpy()

    img_pad = np.zeros((size, size), dtype=np.float32)
    img_pad[top : top + nh, left : left + nw] = im_r
    return img_pad, (top, left, nh, nw, H, W)


def load_model(ckpt_path: str, device: str = None):
    """Load trained Full-FOV ConvNeXt-S MTL model in eval mode."""
    dev = torch.device(device if device else ("cuda" if torch.cuda.is_available() else "cpu"))
    state = torch.load(str(ckpt_path), map_location=dev, weights_only=True)
    has_mtl = any(k.startswith("aux_kp_head.") for k in state.keys())
    model = AnatomicalMTLNet(use_mtl=has_mtl).to(dev)
    model.load_state_dict(state, strict=True)
    model.eval()
    return model, dev


@torch.no_grad()
def predict_array(model: nn.Module, device: torch.device, img_2d: np.ndarray, size: int = 448):
    """
    Run inference on a single upright 2D numpy array (H, W).
    Returns:
        mask_nat: (H, W) uint8 in {0, 1, 2, 3}
        probs_nat: (4, H, W) float32 Softmax probabilities at native (H, W) resolution
    """
    img_pad, (top, left, nh, nw, H, W) = letterbox_2d(img_2d, size=size)
    x = torch.from_numpy(img_pad)[None, None].to(device)
    with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
        logits = model(x).float()
    lg = logits[:, :, top : top + nh, left : left + nw]
    lg_nat = F.interpolate(lg, size=(H, W), mode="bilinear", align_corners=False)
    probs_nat = F.softmax(lg_nat, dim=1)[0].cpu().numpy().astype(np.float32)
    mask_nat = lg_nat.argmax(dim=1)[0].cpu().numpy().astype(np.uint8)
    return mask_nat, probs_nat


def predict_nifti(model: nn.Module, device: torch.device, img_path: str, size: int = 448):
    """Load .nii.gz / .mhd via SimpleITK and return (mask_nat, probs_nat, sitk_ref_image)."""
    ref = sitk.ReadImage(str(img_path))
    arr = np.squeeze(sitk.GetArrayFromImage(ref)).astype(np.float32)
    mask_nat, probs_nat = predict_array(model, device, arr, size=size)
    return mask_nat, probs_nat, ref


def save_native_nifti(mask_2d: np.ndarray, ref_img: sitk.Image, out_path: Path):
    arr_out = mask_2d.astype(np.uint8)
    if ref_img.GetDimension() == 3:
        arr_out = arr_out[None, :, :]
    out_img = sitk.GetImageFromArray(arr_out)
    out_img.CopyInformation(ref_img)
    sitk.WriteImage(out_img, str(out_path))


def strip_case_id(p: Path) -> str:
    name = p.name
    for ext in (".nii.gz", ".nii", ".mhd"):
        if name.endswith(ext):
            name = name[: -len(ext)]
            break
    if name.endswith("_0000"):
        name = name[:-5]
    return name


def main():
    parser = argparse.ArgumentParser(description="Full-FOV ConvNeXt-S MTL CAMUS Inference")
    parser.add_argument("--input", "-i", required=True, help="Input file or folder (.nii.gz/.nii/.mhd)")
    parser.add_argument("--output", "-o", required=True, help="Output directory for masks (and optional probs)")
    parser.add_argument("--ckpt", default="best_fullfov_mtl_fold0.pth", help="Path to trained .pth checkpoint")
    parser.add_argument("--size", type=int, default=448, help="Letterbox input size (default: 448)")
    parser.add_argument("--save_probs", action="store_true", help="Also save float16 Softmax probs (4, H, W) as .npz")
    parser.add_argument("--device", default=None, help="cuda or cpu (auto-detected if omitted)")
    args = parser.parse_args()

    in_path = Path(args.input)
    out_dir = Path(args.output)
    out_dir.mkdir(parents=True, exist_ok=True)

    if in_path.is_file():
        files = [in_path]
    else:
        files = sorted(
            [p for p in in_path.iterdir() if p.name.endswith((".nii.gz", ".nii", ".mhd"))]
        )
    if not files:
        raise FileNotFoundError(f"No .nii.gz/.nii/.mhd files found in {in_path}")

    model, device = load_model(args.ckpt, device=args.device)
    print(f"Loaded {args.ckpt} on {device} | Processing {len(files)} file(s)...")

    for idx, fp in enumerate(files, 1):
        cid = strip_case_id(fp)
        mask_nat, probs_nat, ref = predict_nifti(model, device, str(fp), size=args.size)
        save_native_nifti(mask_nat, ref, out_dir / f"{cid}.nii.gz")
        if args.save_probs:
            np.savez_compressed(out_dir / f"{cid}.npz", probabilities=probs_nat.astype(np.float16))
        if idx % 50 == 0 or idx == len(files):
            print(f"  [{idx}/{len(files)}] saved {cid}.nii.gz (shape={mask_nat.shape})")

    print(f"Done! Outputs saved to: {out_dir}")


if __name__ == "__main__":
    main()
