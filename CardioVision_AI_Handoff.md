# 프로젝트 인계 프롬프트 — CAMUS 좌심실(LV) 분할 & Streamlit 임상 웹 데모 (CardioVision)

> **생성 시각:** 2026-12-23 20:33 KST  
> **사용 방법:** 이 파일 전체 내용을 다른 AI 대화 첫 메시지에 그대로 복사·붙여넣기(또는 파일 첨부)하면 지금까지의 모든 맥락·수치·경로·규칙을 이어서 진행할 수 있습니다.

아래 내용과 규칙을 완벽히 숙지한 뒤, 내가 요청하는 다음 작업부터 바로 이어서 진행해 줘.

---

## 1. 프로젝트 목표 (2026 동계 AI 부트캠프)
### 필수 과제
1. CAMUS 심장 초음파 데이터로 좌심실(LV) 분할 모델 학습
2. 검증 세트(Fold 0) 기준 좌심실(라벨 `1`) Dice 점수로 성능 확인
3. Streamlit 웹 데모(`localhost:8501`)에서 영상 업로드 시 좌심실 분할 마스크를 겹쳐 표시

### 도전 과제
1. **ED·ES 두 장으로 면적($\text{cm}^2$) 및 박출률(EF %) 계산** (+ 연속 영상 `half_sequence` 자동 ED/ES 탐지)
   - 단면 면적-길이법: $V = \frac{8A^2}{3\pi L}$
   - **4CH + 2CH 양면 수정 심슨법(Biplane Modified Simpson 20-Disk)** 추가 구현 완료: $V = \frac{\pi}{4}\sum_{i=1}^{20} a_i b_i h$
   - 장축 $L$: 심첨(Apex) ~ 승모판 고리 중앙(3클래스 `LV(1)`–`LA(3)` 접경선 중심, 미검출 시 하단 fallback)
   - 박출률: $\text{EF} = \frac{\text{EDV}-\text{ESV}}{\text{EDV}}\times 100$
2. **2021 ESC 심부전 지침 한 줄 리포트 자동 생성** *(2026 개정판이 있으나 과제 명세대로 2021 3단계 유지 결정)*
   - `ef >= 50` → `"정상 범위"` / `ef > 40` → `"경도 저하"` / `ef <= 40` → `"저하"`
   - 포맷: `f"좌심실 박출률 {ef:.0f}% - {grade}"`
3. **비교 분석:** `4CH vs 2CH`, `ED vs ES`, 모델 구조 비교 (`Standard U-Net` / `ConvNeXt-S MTL` / `nnU-Net v2 ResEnc-M` / `CoAtNet-2 UNet++`)
4. **참고문헌 기록:** `/home/ayu/bootcamp/REFERENCES.md` 작성 완료

---

## 2. 로컬 환경 & 절대 준수 규칙
- **OS / GPU:** WSL2 Ubuntu / NVIDIA GeForce RTX 4060 (8GB VRAM)
- **가상환경:** `~/venv_camus` (`source ~/venv_camus/bin/activate`), Python 3.14, PyTorch `2.16.0+cu132` (`cuda: True`)
- **절대 금지 1 — `timm` 다운그레이드 금지:** Python 3.14 + PyTorch 2.16 `torch.jit.interface` 충돌 해결을 위해 최신 `timm`을 사용 중. 패키지 설치 시 `--no-deps` 주의.
- **절대 금지 2 — 추론·학습 좌우 반전 금지 (`use_mirroring=False`):** 심장 초음파 좌우 반전 시 LV/RV가 뒤바뀜 (`4CH` 85%가 LV `x > 0.50`).
- **절대 금지 3 — GPU 학습 중 동시 GPU 사용 금지:** 현재 **모델D(`train_stage2_roi.py`)가 GPU를 사용 중**이므로 완료 전까지 추가 GPU 학습/추론 금지.
- **절대 금지 4 — 데이터 누수(Split 불일치) 엄금:** 모든 공식 평가는 반드시 `splits_final.json` Fold 0 (400명 학습 / 100명 검증 = 400장) 기준.
- **소통 스타일:** 간결하고 쉬운 한국어, 전문 용어는 일상 비유로 쉽게 설명, 웹앱 UI는 이모지 없는 미니멀·클리니컬 디자인 선호.

---

## 3. 데이터셋 & 무누수 감사 결과
- **원본 CAMUS:** `/home/ayu/data/camus/database_nifti` (500명, 2CH/4CH ED·ES, `half_sequence`, `Info_*.cfg`)
- **변환 데이터셋 (`Dataset001_CAMUS`):** 500명 × 4단면 = 2,000장, **4클래스 (`0:BG, 1:LV, 2:MYO, 3:LA`)**
  - 환경변수:
    - `nnUNet_raw=/home/ayu/bootcamp/nnUNet_data/nnUNet_raw`
    - `nnUNet_preprocessed=/home/ayu/bootcamp/nnUNet_data/nnUNet_preprocessed`
    - `nnUNet_results=/home/ayu/bootcamp/nnUNet_data/nnUNet_results`
- **분할 (`splits_final.json`):** 환자 단위 5-Fold (`seed=42`). Fold 0 = 학습 400명(1,600장) / 검증 100명(400장).
- **데이터 누수 전수 감사 결과:**
  1. 5-Fold 전체 환자 겹침 `0명`, 케이스 겹침 `0건`, 모델별 validation 출력 Train 혼입 `0건`, 웹앱도 검증 환자 100명만 노출.
  2. 2,000장 SHA-256 픽셀 전수 검사 결과, 원본 CAMUS 배포 자체에 `patient0033_4CH_ED`(Train)와 `patient0068_4CH_ED`(Val) 1장이 픽셀 100% 중복 수록된 것을 발견(전체 평균 영향 `0.00004`로 사실상 0; 같은 사진의 전문의 라벨끼리 LV Dice `0.9582` = 인간 한계선 실증).
  3. `half_sequence_gt.nii.gz` 감사: 원본 수동 `ED/ES_gt`와 `0/40` 일치(평균 654px 차이, 일부 역순 `ES→ED`) → 학습엔 순수 수동 `ED·ES` GT만 사용, 연속 영상은 추론/시연용.
  4. **팀원 2 모델 감사(`/home/ayu/bootcamp/teammate2_handoff/`):** `Half_Seq`, `Attention`, `View_Sep` 3종을 받았으나 별도 Stratified Split(`patient_splits_5fold.json`)을 써서 우리 Fold 0 검증셋과 **76명(76%) 중복(누수)** 확인 (`View_Sep` 가중치도 누락). 공식 400장 앙상블에서는 제외함(양쪽 공통 무누수 검증 환자는 24명=96장).

---

## 4. 모델 명칭 통일 & 상세 스펙 (전부 동일 Fold 0 · 400장 · 누수 0%)

> **앞으로 아래 4개 명칭(모델A / 모델B / 모델C / 모델D)을 그대로 사용해 줘.**

1. **모델A (`nnU-Net v2 ResEnc-M`, Standard 250ep) — ✅ 완료**
   - 경로: `/home/ayu/bootcamp/nnUNet_data/nnUNet_results/Dataset001_CAMUS/nnUNetTrainer_250epochs__nnUNetResEncUNetMPlans__2d/fold_0`
   - 스펙: 2D `ResidualEncoderUNet` 7단계 `[32,64,128,256,512,512,512]`, `patch=[448,512]`, `bs=6`, `spacing=0.308mm`, `ZScore`, 6단계 Deep Supervision, `SoftDice+CE`, `SGD(lr=0.01, momentum=0.99, Nesterov)`, `PolyLR`, 250ep (추론 시 `use_mirroring=False`).
   - 400장 `.nii.gz` + `.npz` 확률맵 보유.
2. **모델B (`nnU-Net v2 ResEnc-M`, CardiacOpt 250ep) — ✅ 완료**
   - 경로: `/home/ayu/bootcamp/nnUNet_data/nnUNet_results/Dataset001_CAMUS/nnUNetTrainerNoMirroring_CardiacOpt__nnUNetResEncUNetMPlans__2d/fold_0`
   - 코드: `/home/ayu/bootcamp/training/train_nnunet_nomirror_250.py`
   - 스펙: 모델A와 동일 구조 + CAMUS 2,000장 실측 기반 심장 도메인 최적화 — **좌우 반전 OFF(학습+검증)**, 회전 **`±25°` (`p=0.40`, 실제 심장 기울기 93.8% 커버)**, 스케일 `(0.75, 1.35, p=0.35)`, 밝기/대비 `(0.70, 1.35, p=0.25)`, **물리 위배 반전 감마(`p_invert_image=1.0`) 제거**(일반 감마 `0.7~1.5, p=0.30`), `weight_decay=5e-5`, 250ep.
   - 특징: 후반 `val_loss` 과신(`-0.67`) 경향이 있어 단독은 모델A보다 살짝 낮지만, 앙상블 시 고유 다양성으로 핵심 시너지 제공. 400장 `.npz` 보유.
3. **모델C (팀원 1: `Full-FOV ConvNeXt-S MTL`) — ✅ 통합 완료**
   - 경로: `/home/ayu/bootcamp/teammate_handoff/` (`best_fullfov_mtl_fold0.pth`, `infer_fullfov_mtl.py`, `val_probs_fold0/`, `val_probs_fold0_tta5/`)
   - 스펙: `smp.Unet` + `tu-convnext_small.fb_in22k_ft_in1k_384` (IN22K 사전학습), `448×448` 비율유지 Letterbox (전체 시야), 65ep, 초음파 안전 증강 6종(반전·반전감마 OFF), 학습 전용 `Anatomical MTL` 보조 헤드 2개(3-Keypoint Heatmap + LV SDF, 추론 오버헤드 `0ms`).
   - 강점: 초고깊이 스캔(`patient0039`, `973×1181`)에서 패치 모델 붕괴 없이 후처리 0%로 `Multi-CC 0/400` 달성.
   - *(팀원 1이 동일 Fold 0에서 비교한 베이스라인: `Standard U-Net (Original.py)` LV `0.9292` / Mean3 `0.8925`, `MONAI U-Net` LV `0.9205`, `Full-FOV ConvNeXt-S BASE` LV `0.9417`)*
4. **모델D (`2-Stage Heart-ROI Crop`, `CoAtNet-2 + UNet++ + scSE + MTL`) — 🔄 현재 학습 진행 중**
   - 코드: `/home/ayu/bootcamp/training/train_stage2_roi.py`
   - 출력 폴더: `/home/ayu/bootcamp/stage2_roi_fold0/` (`best_stage2_roi_fold0.pth`, `train_log.csv`, `stage1_val_fg_cache.npz`)
   - 목적: 3모델 챔피언의 남은 병목(**작고 흐린 `ES`/`2CH_ES`** + **CNN 편향**) 정조준.
   - 스펙: 1단계 3모델 앙상블 예측만으로 Val ROI BBox 산출(GT 0%, 100% 무누수), 학습 시 GT foreground + 4면 마진 지터 `[0.18, 0.58]` + 이동 `±8%`, 전체 영상 Z-score 후 `384×384` 약 2.5배 확대 크롭, `CoAtNet-2 (Hybrid Conv+Self-Attention)` + `UNet++` + `scSE` + `Anatomical MTL (KP+SDF)`, 40ep 학습 후 자동 5-View ROI TTA + 4모델 앙상블 평가 실행.
   - 현재 상태 (20:25 기준): `Epoch 1` 완료 (`val_lv 0.9276`, `277s/ep`), 학습 진행 중.

*(참고: 중간 실험 모델 2 `nnUNetTrainerNoMirroring` 166ep 중단본은 모델B로 대체되어 제외함.)*

---

## 5. 단계별 정량 성적표 (Fold 0 · 400장 · 누수 0%)

### v2 해부학 포위율 후처리 기준 (최종 실사용 기준)
| 단계 / 조합 | LV 평균 | LV 중앙값 | MYO | LA | 3클래스 평균 | 4CH / 2CH | ED / ES | Biplane EF MAE (`r`, ESC) |
|---|---:|---:|---:|---:|---:|---|---|---|
| *(참고)* 팀원1 `Standard U-Net` *(후처리 0%)* | `0.9292` | - | `0.8607` | `0.8878` | `0.8925` | `0.9309 / 0.9274` | `0.9409 / 0.9174` | - |
| **모델A** 단독 | `0.9444` *(원본 0.9413)* | `0.9517` | `0.8890` | `0.9081` | `0.9138` | `0.9467 / 0.9420` | `0.9528 / 0.9359` | `3.74%p (0.921, 79%)` |
| **모델B** 단독 | `0.9426` *(원본 0.9394)* | `0.9503` | `0.8851` | `0.9059` | `0.9112` | `0.9460 / 0.9392` | `0.9517 / 0.9335` | `3.77%p (0.902, 79%)` |
| **모델C** 단독 *(5-TTA)* | `0.9425` *(`0.9429`)* | `0.9511` *(`0.9519`)* | `0.8852` | `0.9077` | `0.9118` *(`0.9123`)* | `0.9461 / 0.9389` | `0.9509 / 0.9341` | `3.93%p (0.901, 81%)` |
| `모델A + 모델B` (50:50, 동종) | `0.9442` | `0.9519` | `0.8884` | `0.9085` | `0.9137` | `0.9472 / 0.9411` | `0.9529 / 0.9354` | `3.59%p (0.913, 80%)` |
| `모델A + 모델C` (50:50, 이기종) | `0.9448` | `0.9535` | `0.8899` | `0.9097` | `0.9148` | `0.9481 / 0.9416` | `0.9529 / 0.9368` | `3.72%p (0.914, 83%)` |
| **`모델A + 모델B + 모델C` (33:33:34 균등)** | `0.9455` | `0.9530` | `0.8912` | `0.9112` | `0.9159` | `0.9485 / 0.9425` | `0.9537 / 0.9372` | **`3.47%p (0.921, 82%)`** |
| **`모델A + 모델B + 모델C` (35:25:40)** | `0.9455` | `0.9535` | `0.8914` | `0.9114` | `0.9161` | `0.9486 / 0.9425` | `0.9537 / 0.9374` | **`3.49%p (0.921, 83%)`** |
| **+ 모델C 5-View 안전 TTA + `T_B=1.8` 보정 (현재 1위)** | **`0.9458`** | **`0.9543`** | - | - | **`0.9164`** | **`0.9488 / 0.9427`** | **`0.9539 / 0.9377`** | *(원본 0% 후처리도 `0.9456`!)* |

- 안전성: LV/RV 혼동 `0/400`, `LV–LA` 승모판 접경선 탐지 `100.0%`, LV 분리 조각 `0/400`.
- 저장된 평가 JSON:
  - `/home/ayu/bootcamp/eval_outputs/eval_nnunet_fold0.json`
  - `/home/ayu/bootcamp/eval_outputs/eval_team_ensemble_fold0.json`
  - `/home/ayu/bootcamp/eval_outputs/eval_step1_tta_calib_fold0.json`

---

## 6. 핵심 알고리즘 & 웹앱 (`CardioVision`, `localhost:8501`) 현황
- **파일:** `/home/ayu/bootcamp/web/app.py`, `/home/ayu/bootcamp/web/lv_metrics.py`
- **v2 해부학 포위율 후처리 (`postprocess_lv_segmentation`):** LV 후보가 여러 개일 때 `MYO+LA` 포위율(`enclosure`), `LA` 접촉, 상단·중앙 위치, 면적을 종합 점수화해 진짜 LV 1개만 남기고 내부 구멍 채움 + 동떨어진 MYO/LA 잡음 제거.
- **웹앱 UI 구성 (이모지 0개, 미니멀 의료 워크스테이션 스타일, 다크 슬레이트 버튼):**
  - 헤더: `CardioVision` + 상태 + `CPU/GPU` + `LV 평균 Dice` · `3클래스 평균 Dice` 칩
  - 사이드바: 원클릭 모델 전환(`모델A`, `모델B` 표시, Model 2 숨김), 연산 장치, `윤곽선/채우기`, `LV만 표시`, `장축(L) 표시`, `세부 옵션`
  - **탭 1 (`ED·ES 분석`):** Fold 0 환자 선택 + `4CH+2CH(심슨법) / 4CH / 2CH` + 접이식 외부 `.nii.gz` 직접 업로드(단일 1장 또는 ED·ES 2장 지원) + 2021 ESC 게이지(AI 예측·GT 마스크·화질 표시; EDV/ESV/병원기록EF/예시프리셋은 사용자 요청으로 제거) + 가로 스위치(`예측 결과 / 정답 경계 비교 / 3단 비교`) + PNG 저장
  - **탭 2 (`연속 영상`):** `half_sequence` 프레임별 추론 + **시간축 확률 스무딩 기본 적용**(`[0.18, 0.64, 0.18]`, 양 끝 `[0.91, 0.09]`) + 자동 ED/ES 탐지 + HTML5 인터랙티브 플레이어(재생바·배속·ED/ES 점프·정답 경계 비교 모드) + 흰 배경 `LV Volume Curve` + GIF 저장
  - **탭 3 (`모델 성능`):** 분할 정확도 4카드 + EF 임상 검증 4카드 + 모델 비교표 + 하위 성능 케이스 갤러리 + 가로 2열 흰 배경 `Validation Dice / Loss` 학습 곡선
- **작성된 문서/보고서:**
  - `/home/ayu/bootcamp/reports/CardioVision_AI_Master_Report.pdf` (8페이지 A4 마스터 보고서, `build_report.py` / `export_pdf.sh`)
  - `/home/ayu/bootcamp/docs/모델_학습방법_설명서.md` & `/home/ayu/bootcamp/docs/웹앱_작동원리_설명서.md` (쉬운 설명서 + 용어 사전)

---

## 7. 주요 코드 및 폴더 지도
- `/home/ayu/bootcamp/training/`
  - `prepare_camus.py` — 원본 CAMUS → `Dataset001_CAMUS` 변환
  - `make_splits.py` — 환자 단위 5-Fold `splits_final.json` 생성
  - `train_nnunet_nomirror_250.py` — 모델B (`CardiacOpt`) 학습 스크립트
  - `train_stage2_roi.py` — 모델D (`2-Stage Heart-ROI Crop`) 학습 & 4모델 평가 스크립트
  - `eval_lv.py` — 모델A 단독 평가 & worst case 시각화
  - `eval_team_ensemble.py` — 모델A + 모델B + 모델C 3모델 이기종 앙상블 평가
  - `eval_step1_tta_calib.py` — 모델C 5-View 안전 TTA + 확률 온도 보정 평가
  - `train_baseline_unet.py` — `smp.Unet("resnet34")` 베이스라인 스크립트
- `/home/ayu/bootcamp/web/`
  - `app.py` — Streamlit 웹앱
  - `lv_metrics.py` — 후처리, 면적·장축·면적-길이법·양면 심슨법·2021 ESC 판정·오버레이

---

## 8. 앞으로 이어서 할 일 (남은 작업)
1. **모델D (`2-Stage ROI Crop`, `stage2_roi_fold0/`) 학습 완료 모니터링** → 완료 후 자동 생성되는 5-View ROI TTA 및 **`모델A + 모델B + 모델C + 모델D` 4모델 최종 앙상블** 결과 분석
2. **웹앱(`/home/ayu/bootcamp/web/app.py`) 최종 업데이트:** 확정된 우승 모델/앙상블 연동 + `CUDA(GPU)` 기본 전환 + 탭 3 비교표에 `Standard U-Net` / `모델A·B·C·D` / `최종 앙상블` 수치 반영
3. **최종 결과로 마스터 PDF 보고서 재빌드** (`bash /home/ayu/bootcamp/reports/export_pdf.sh`) 및 발표 준비 마무리
