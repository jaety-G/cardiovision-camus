import json
import os
from pathlib import Path
import nibabel as nib
import numpy as np

SRC_ROOT = Path.home() / "data/camus/database_nifti"
OUT_ROOT = Path(os.environ["nnUNet_raw"]) / "Dataset001_CAMUS"
LV_ONLY = False  # 과제 조건상 이진 학습만 해야 하면 True로 변경
VIEWS = ["2CH_ED", "2CH_ES", "4CH_ED", "4CH_ES"]

images_tr = OUT_ROOT / "imagesTr"
labels_tr = OUT_ROOT / "labelsTr"
images_tr.mkdir(parents=True, exist_ok=True)
labels_tr.mkdir(parents=True, exist_ok=True)


def normalize_3d(data: np.ndarray, affine: np.ndarray):
    if data.ndim == 2:
        data = data[..., np.newaxis]
    affine = affine.copy()
    if np.linalg.norm(affine[:3, 2]) == 0:
        affine[2, 2] = 1.0
    return data, affine


patient_dirs = sorted(
    p for p in SRC_ROOT.iterdir() if p.is_dir() and p.name.startswith("patient")
)

count = 0
missing = 0
label_set = set()

for pdir in patient_dirs:
    pid = pdir.name
    for view in VIEWS:
        img_path = pdir / f"{pid}_{view}.nii.gz"
        gt_path = pdir / f"{pid}_{view}_gt.nii.gz"
        if not img_path.exists() or not gt_path.exists():
            missing += 1
            continue

        img_nii = nib.load(str(img_path))
        gt_nii = nib.load(str(gt_path))

        img_arr = img_nii.get_fdata(dtype=np.float32)
        gt_arr = np.rint(gt_nii.get_fdata()).astype(np.uint8)
        if LV_ONLY:
            gt_arr = (gt_arr == 1).astype(np.uint8)

        img_arr, img_aff = normalize_3d(img_arr, img_nii.affine)
        gt_arr, _ = normalize_3d(gt_arr, gt_nii.affine)

        if img_arr.shape != gt_arr.shape:
            raise ValueError(f"Shape mismatch: {pid}_{view} {img_arr.shape} vs {gt_arr.shape}")

        label_set.update(np.unique(gt_arr).tolist())
        case_id = f"CAMUS_{pid}_{view}"

        out_img = nib.Nifti1Image(img_arr, img_aff)
        out_img.set_data_dtype(np.float32)
        nib.save(out_img, str(images_tr / f"{case_id}_0000.nii.gz"))

        out_gt = nib.Nifti1Image(gt_arr, img_aff)
        out_gt.set_data_dtype(np.uint8)
        nib.save(out_gt, str(labels_tr / f"{case_id}.nii.gz"))
        count += 1

labels_dict = (
    {"background": 0, "LV": 1}
    if LV_ONLY
    else {"background": 0, "LV": 1, "MYO": 2, "LA": 3}
)

dataset_json = {
    "channel_names": {"0": "ultrasound"},
    "labels": labels_dict,
    "numTraining": count,
    "file_ending": ".nii.gz",
}
(OUT_ROOT / "dataset.json").write_text(
    json.dumps(dataset_json, indent=2), encoding="utf-8"
)

print(f"Done: {count} cases saved (missing={missing})")
print(f"Unique labels: {sorted(label_set)}")
