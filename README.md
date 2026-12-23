---
title: CardioVision AI
emoji: 🫀
colorFrom: blue
colorTo: indigo
sdk: streamlit
sdk_version: 1.40.0
python_version: "3.11"
app_file: web/app.py
pinned: false
---

# CardioVision AI — CAMUS 심장 초음파 좌심실(LV) 분할 & 박출률(EF) 분석

2026 동계 AI 부트캠프 최종 프로젝트입니다.  
**환자 단위 누수 0% (`splits_final.json` Fold 0, 400장 / 환자 100명, 전 화질 포함)** 기준으로 **4종 이종 딥러닝 기하평균 앙상블**을 구축해 **LV Dice `0.9471 ± 0.0301` (중앙값 `0.9560`)**, **Biplane Simpson EF `r = 0.930` / `MAE = 3.37%p`**를 달성했습니다.

## 최종 챔피언 앙상블 구성 (`30 : 15 : 25 : 30`, 기하평균)
| 모델 | 비중 | 입력 | 핵심 구조 |
| :--- | :---: | :--- | :--- |
| ① `nnU-Net v2 ResEnc-M` | **30%** | 원본 전체화면 (`448×512`) | Residual Encoder CNN + Deep Supervision |
| ② `ConvNeXt-S + MTL` | **15%** | 레터박스 전체화면 (`448×448`) | ImageNet-22k `7×7` CNN + 3핵심점/SDF 보조학습 |
| ③ `MaxViT-Tiny Heart-ROI` | **25%** | 심장 확대 ROI (`384×384`) | CNN + Block/Grid Attention 하이브리드 + `UNet++` |
| ④ `7ch 2.5D Cine-ROI` | **30%** | 동영상 7채널 ROI (`384×384`) | `5프레임 + 평균 + 표준편차(움직임 지도)` + `UNet++` |

> **심장 초음파 도메인 규칙:** 좌우 반전 금지(`use_mirroring=False`), 명암 반전 감마 금지, 양면 수정 심슨법(20-Disk) EF 계산, **2021 ESC 심부전 지침** 자동 판정.

## 핵심 성능 (Fold 0 · N=400장 / 100명 · 누수 0%)
- **LV Dice:** `0.9471 ± 0.0301` (중앙값 `0.9560` · `4CH 0.9498` / `2CH 0.9445` · `ED 0.9549` / `ES 0.9393`)
- **화질별:** `Good 0.9547` / `Medium 0.9404` / `Poor 0.9323` (`Kruskal-Wallis p < 0.0001***`)
- **앙상블 유의성 (Paired Wilcoxon):** 모든 개별 모델 & 2D 트리오 대비 **`p < 0.0001***`** (환자 단위 승률 `64% ~ 86%`)
- **Biplane Simpson LVEF:** `Pearson r = 0.930` (`95% CI 0.897~0.952`, `R² = 0.864`), `ICC(2,1) = 0.929`, `MAE = 3.37 ± 2.79%p`, `Bland-Altman Bias = -0.11%p`
- **2021 ESC 3분류:** 정확도 **`84.0%` (84/100명)**, `Weighted κ = 0.835` (치명적 오진 `정상 → 저하` **0건**)

## 로컬 실행
```bash
source ~/venv_camus/bin/activate
streamlit run web/app.py --server.port 8501 --server.address 0.0.0.0
```

## Hugging Face Spaces 배포 방법 (무료 16GB RAM)
1. `python scripts/upload_models_to_hf.py --repo <HF_ID>/cardiovision-camus-models`로 최종 가중치 4개(~960 MB)를 **Hugging Face Model Hub**에 업로드
2. Hugging Face에서 **New Space → SDK: Streamlit → Hardware: CPU Basic (무료 16GB RAM)** 생성 후 본 GitHub 저장소 연결
3. Space **Settings → Variables**에 `HF_MODEL_REPO=<HF_ID>/cardiovision-camus-models` 등록 → 자동 빌드 및 공개 웹앱 오픈!

## 데이터셋 & 참고문헌
- 원본 의료 영상(`CAMUS database_nifti`)은 라이선스 및 용량상 본 저장소에 포함되지 않습니다.
- 전체 출처: [REFERENCES.md](REFERENCES.md)
