# CAMUS 좌심실(LV) 분할 & Streamlit 웹 데모 프로젝트

## 1. 프로젝트 목표 (2026 동계 AI 부트캠프)
### 필수 과제
1. CAMUS 심장 초음파 데이터로 좌심실(LV) 분할 모델 학습 (`nnU-Net v2 ResEnc-M`, 2D)
2. 검증 세트 기준 좌심실(라벨 `1`) Dice 점수로 성능 확인
3. Streamlit 웹 데모(`localhost:8501`)에서 영상 업로드 시 좌심실 분할 마스크를 겹쳐 표시

### 도전 과제
1. **ED·ES 두 장으로 면적($\text{cm}^2$) 및 박출률(EF %) 계산** (연속 영상 `half_sequence` 자동 ED/ES 탐지도 함께 지원)
   - 면적 $A$: 좌심실 픽셀 수 × 픽셀 물리 면적(`spacing` 기반)
   - 장축 $L$: 심첨(apex) ~ 승모판 고리 중앙 길이 (3클래스 예측을 활용해 `LV(1)`과 `LA(3)` 접경선 중심을 승모판 고리 중앙으로 활용, LA 미검출 시 하단 중심 fallback)
   - 단면 면적-길이법 부피: $V = \frac{8A^2}{3\pi L}$
   - 박출률: $\text{EF} = \frac{\text{EDV} - \text{ESV}}{\text{EDV}} \times 100$
2. **리포트 한 줄 자동 생성 (2021 ESC 심부전 지침 기준)**
   - `ef >= 50` → `"정상 범위"` / `ef > 40` → `"경도 저하"` / `ef <= 40` → `"저하"`
   - 출력 포맷: `f"좌심실 박출률 {ef:.0f}% - {grade}"`
3. **비교 분석**
   - `4CH` vs `2CH` 단면별 좌심실 Dice 성능 비교
   - 모델 구조 비교: `nnU-Net v2 (ResEnc-M)` vs 기본 가이드 모델(`smp.Unet("resnet34", in_channels=1, classes=2)`, 256×256, 30~50에폭, 동일 Fold 0 환자 분할)
4. **참고문헌 기록:** 발표 시 CAMUS 데이터셋, `nnU-Net v2`, 2021 ESC 지침, 사용한 AI 코딩 도구·라이브러리 출처 정리

## 2. 로컬 환경 및 절대 주의사항
- **OS / GPU:** WSL2 Ubuntu / NVIDIA GeForce RTX 4060 (8GB VRAM)
- **가상환경:** `~/venv_camus` (`source ~/venv_camus/bin/activate`)
- **패키지 주의:** Python 3.14, PyTorch `2.16.0+cu132` (`cuda: True`). `torch.jit.interface` 충돌 해결을 위해 `timm`을 최신 버전으로 업그레이드했으므로 **절대 `timm`을 다운그레이드하지 말 것.**
- **VRAM 주의:** 현재 별도 터미널에서 `Fold 0` 학습이 GPU 메모리를 사용 중이므로, **학습 프로세스(`nnUNetv2_train`)를 건드리거나 학습 도중 GPU 추론/추가 학습을 동시에 실행하지 말 것.** (학습 완료 전 테스트는 CPU 또는 코드/UI 작성 위주로 진행)
- **추론 시 좌우 반전 금지:** 심장 초음파는 좌우 반전 시 좌심실·우심실이 뒤바뀌므로 추론(`nnUNetPredictor`)에서는 반드시 `use_mirroring=False`로 설정할 것.

## 3. 디렉터리 및 주요 파일
- **원본 CAMUS 데이터:** `/home/ayu/data/camus/database_nifti` (환자 500명, 2CH/4CH ED·ES 및 `half_sequence`, `_gt.nii.gz`)
- **작업 디렉터리:** `/home/ayu/bootcamp`
  - `prepare_camus.py`: 원본 500명 × 4단면(2,000장) → `Dataset001_CAMUS` 변환 완료
  - `make_splits.py`: 환자 ID 단위 5-Fold 분할 생성 완료 (`splits_final.json`, Fold당 train 1,600 / val 400)
- **nnU-Net 환경변수 (`~/.bashrc` 등록됨):**
  - `nnUNet_raw=/home/ayu/bootcamp/nnUNet_data/nnUNet_raw`
  - `nnUNet_preprocessed=/home/ayu/bootcamp/nnUNet_data/nnUNet_preprocessed`
  - `nnUNet_results=/home/ayu/bootcamp/nnUNet_data/nnUNet_results`

## 4. 현재 학습 설정 및 결과 경로
- **데이터셋 / 라벨:** `Dataset001_CAMUS`, `0: background, 1: LV, 2: MYO, 3: LA` (경계 정확도 + 장축 $L$ 계산을 위해 3클래스 학습 후 `1(LV)` 추출)
- **플랜 수정 내역:** `nnUNetResEncUNetMPlans.json`의 2D `batch_size`를 `12` → `6`으로 수정 (8GB VRAM 포화 방지)
- **실행 중인 학습 명령어:**
  `nnUNet_compile=false nnUNetv2_train 1 2d 0 -p nnUNetResEncUNetMPlans -tr nnUNetTrainer_250epochs --npz`
- **체크포인트·로그 경로:**
  `/home/ayu/bootcamp/nnUNet_data/nnUNet_results/Dataset001_CAMUS/nnUNetTrainer_250epochs__nnUNetResEncUNetMPlans__2d/fold_0`

## 5. Antigravity에서 이어서 할 작업 순서
1. `eval_lv.py` 작성: 학습 완료 후 `fold_0/validation/summary.json` 기준 전체 LV 평균 Dice, `4CH` vs `2CH`별 LV Dice, `ED` vs `ES`별 LV Dice, 최저점 오분할 케이스(좌/우심실 혼동 여부) 확인
2. `streamlit` 설치 및 `~/bootcamp/app.py` 구현 (`localhost:8501`):
   - 모드 A: ED·ES 두 장(`.nii.gz`) 업로드 → 좌심실 오버레이, 면적($\text{cm}^2$), 장축 $L$ 시각화, 부피/EF %, 한 줄 리포트 출력
   - 모드 B: 단일 프레임 또는 `half_sequence` 연속 영상 업로드 → 슬라이더 오버레이 및 최대(ED)/최소(ES) 자동 탐지 EF 계산
   - `nnUNetPredictor`를 `@st.cache_resource`로 로드, `use_mirroring=False` 적용
3. (학습 완료 후) `train_baseline_unet.py` 작성 및 실행: 동일 Fold 0 분할로 `smp.Unet("resnet34")` (256×256, 30~50에폭) 학습 후 `nnU-Net v2`와 Dice·속도 비교표 생성
