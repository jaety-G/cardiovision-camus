import json
import os
import random
from pathlib import Path

images_tr = Path(os.environ["nnUNet_raw"]) / "Dataset001_CAMUS" / "imagesTr"
out_path = Path(os.environ["nnUNet_preprocessed"]) / "Dataset001_CAMUS" / "splits_final.json"

case_ids = sorted(p.name.replace("_0000.nii.gz", "") for p in images_tr.glob("*_0000.nii.gz"))
by_patient = {}
for cid in case_ids:
    pid = cid.split("_")[1]
    by_patient.setdefault(pid, []).append(cid)

patients = sorted(by_patient.keys())
random.Random(42).shuffle(patients)

k = 5
folds = [patients[i::k] for i in range(k)]
splits = []
for i in range(k):
    val_pids = set(folds[i])
    val_cases = sorted(c for pid in val_pids for c in by_patient[pid])
    train_cases = sorted(c for pid in patients if pid not in val_pids for c in by_patient[pid])
    splits.append({"train": train_cases, "val": val_cases})

out_path.parent.mkdir(parents=True, exist_ok=True)
out_path.write_text(json.dumps(splits, indent=2), encoding="utf-8")
print(f"Saved {k}-fold patient-level splits -> {out_path}")
for i, s in enumerate(splits):
    print(f"Fold {i}: train={len(s['train'])}, val={len(s['val'])}")
