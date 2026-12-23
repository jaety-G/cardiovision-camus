# [팀장 전달용] Full-FOV ConvNeXt-Small U-Net + Anatomical MTL 모델 패키지

## 1. 동봉된 파일
- `best_fullfov_mtl_fold0.pth` (`214 MB`): 최종 학습 가중치 (Fold 0, Best Ep 55/65, 외부 데이터 0장, 후처리 0%)
- `infer_fullfov_mtl.py`: 단독 추론 스크립트 (CLI & Python import 둘 다 지원, 원본 해상도 마스크 `.nii.gz` + Softmax 확률맵 `.npz` 출력)
- `preds_fullfov_mtl/`: Fold 0 검증셋 400장 원본 해상도 예측 마스크 `.nii.gz` (결과 비교용)
- `summary_fullfov_mtl.json`: Fold 0 원본 해상도 공식 검증 수치

---

## 2. 핵심 성능 요약 (Fold 0, 원본 해상도, N=400, 단일 모델 · 후처리 0%)
- **LV 내강 Dice:** **`0.9425`** (`ED 0.9509 / ES 0.9341`, `4CH 0.9461 / 2CH 0.9389`)
- **MYO / LA / 3-Class 평균 Dice:** `0.8851` / `0.9074` / **`0.9117`**
- **Worst 10% LV Dice (하위 40장):** **`0.8673`**
- **LV HD95 경계 오차:** **`3.41 mm`** | **LV 분리 조각:** **`0 / 400`** | **내부 구멍:** **`0 / 400`**
- **특장점:** 30cm 초고깊이 이상치(`patient0039`, `973×1181`)에서 패치 nnU-Net 붕괴(`0.288~0.515`)를 **`0.893~0.952`**로 완전 복구.

---

## 3. 바로 결과 비교하기 (설치 불필요)
`preds_fullfov_mtl/` 안의 400장 `.nii.gz`는 **SimpleITK 기준 원본 해상도·헤더 그대로 저장**되어 있어, 공식 `nnU-Net v2`의 `validation/` 폴더와 픽셀 좌표가 100% 일치합니다. 기존 채점 스크립트에 폴더 경로만 넣으면 바로 비교됩니다.

---

## 4. 팀장 PC에서 직접 추론 / Soft-Voting 확률맵 뽑기

### A. 필수 패키지 설치
```bash
pip install segmentation-models-pytorch timm SimpleITK
```
*(PyTorch가 이미 설치되어 있으면 위 3개만 추가하면 됩니다. 인터넷 연결 없이도 가중치 로드 가능하도록 `encoder_weights=None` 처리됨.)*

### B. 폴더 단위 일괄 추론 (마스크 + 확률맵 동시 저장)
```bash
python infer_fullfov_mtl.py \
  --input /path/to/imagesTr_or_Ts \
  --output ./out_fullfov \
  --ckpt best_fullfov_mtl_fold0.pth \
  --save_probs
```
- 출력: `{case_id}.nii.gz` (원본 해상도 `uint8`, 클래스 `0:배경, 1:LV, 2:MYO, 3:LA`) + `{case_id}.npz` (`probabilities`, `float16`, shape `(4, H, W)`)

### C. nnU-Net 확률맵과 5:5 소프트 보팅 앙상블 예시 (Python)
```python
import numpy as np
import SimpleITK as sitk

# 1) nnU-Net v2 (--save_probabilities) 출력 로드: 보통 (4, 1, H, W) 또는 (4, H, W)
p_nnunet = np.squeeze(np.load("nnunet_val/patient0001_4CH_ED.npz")["probabilities"])  # (4, H, W)
# 2) Full-FOV MTL 출력 로드: (4, H, W)
p_fullfov = np.load("out_fullfov/patient0001_4CH_ED.npz")["probabilities"].astype(np.float32)

assert p_nnunet.shape == p_fullfov.shape, f"Shape mismatch: {p_nnunet.shape} vs {p_fullfov.shape}"

# 3) 단순 5:5 소프트 보팅 (Val 과적합 방지를 위해 50:50 고정 권장)
p_ens = 0.5 * p_nnunet + 0.5 * p_fullfov
pred_mask = np.argmax(p_ens, axis=0).astype(np.uint8)  # (H, W)
```

### D. Streamlit 등 Python 코드에서 바로 불러오기
```python
from infer_fullfov_mtl import load_model, predict_nifti

model, device = load_model("best_fullfov_mtl_fold0.pth")
mask, probs, ref_sitk = predict_nifti(model, device, "patient0039_4CH_ED_0000.nii.gz")
# mask: (H, W) uint8 {0,1,2,3}
# probs: (4, H, W) float32 Softmax
```

> **축 방향(Orientation) 주의:**  
> 본 모델과 공식 nnU-Net v2 모두 **SimpleITK 기준 `(H, W)`**으로 맞춰져 있습니다. `nibabel`로 읽으면 `(W, H)`로 90° 전치되므로 비교/앙상블 시 반드시 **SimpleITK 기준**으로 통일하세요.
