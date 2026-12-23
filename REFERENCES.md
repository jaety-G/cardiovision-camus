# 참고문헌 및 도구 출처 (References)

## 1. 데이터셋 (Dataset)
- **CAMUS (Cardiac Acquisitions for Multi-structure Ultrasound Segmentation)**
  - Leclerc, S., Smistad, E., Pedrosa, J., Østvik, A., Cervenansky, F., Espinosa, F., Espeland, T., Berg, E. A. R., Jodoin, P.-M., Grenier, T., Lartizien, C., D'hooge, J., Lovstakken, L., & Bernard, O. (2019). *Deep Learning for Segmentation using an Open Large-Scale Dataset in 2D Echocardiography*. IEEE Transactions on Medical Imaging, 38(9), 2198–2210. https://doi.org/10.1109/TMI.2019.2900516
  - 공식 페이지: https://www.creatis.insa-lyon.fr/Challenge/camus/

## 2. 분할 모델 아키텍처 (Segmentation Models & Backbones)
- **nnU-Net v2**
  - Isensee, F., Jaeger, P. F., Kohl, S. A. A., Petersen, J., & Maier-Hein, K. H. (2021). *nnU-Net: a self-configuring method for deep learning-based biomedical image segmentation*. Nature Methods, 18(2), 203–211. https://doi.org/10.1038/s41592-020-01008-z
- **nnU-Net ResEnc (Residual Encoder U-Net) Planner**
  - Isensee, F., Wald, T., Ulrich, C., Baumgartner, M., Roy, S., Maier-Hein, K., & Jaeger, P. F. (2024). *nnU-Net Revisited: A Call for Rigorous Validation in 3D Medical Image Segmentation*. MICCAI 2024 (arXiv:2404.09556).
- **ConvNeXt (Full-FOV 2D & 7-Channel 2.5D Cine-ROI Encoder)**
  - Liu, Z., Mao, H., Wu, C.-Y., Feichtenhofer, C., Darrell, T., & Xie, S. (2022). *A ConvNet for the 2020s*. CVPR 2022. https://doi.org/10.1109/CVPR52688.2022.01167
- **MaxViT (Multi-Axis Vision Transformer — 2D Heart-ROI Encoder)**
  - Tu, Z., Talebi, H., Zhang, H., Yang, F., Milanfar, P., Bovik, A., & Li, Y. (2022). *MaxViT: Multi-Axis Vision Transformer*. ECCV 2022. https://doi.org/10.1007/978-3-031-20053-3_27
- **UNet++ & scSE Decoder Attention**
  - Zhou, Z., Siddiquee, M. M. R., Tajbakhsh, N., & Liang, J. (2018). *UNet++: A Nested U-Net Architecture for Medical Image Segmentation*. DLMIA / MICCAI 2018.
  - Roy, A. G., Navab, N., & Wachinger, C. (2018). *Concurrent Spatial and Channel Squeeze & Excitation in Fully Convolutional Networks (scSE)*. MICCAI 2018.
- **U-Net & ResNet / PyTorch Segmentation Libraries**
  - Ronneberger, O., Fischer, P., & Brox, T. (2015). *U-Net: Convolutional Networks for Biomedical Image Segmentation*. MICCAI 2015.
  - He, K., Zhang, X., Ren, S., & Sun, J. (2016). *Deep Residual Learning for Image Recognition*. CVPR 2016.
  - Iakubovskii, P. (2019). *Segmentation Models PyTorch (smp)*. GitHub: https://github.com/qubvel-org/segmentation_models.pytorch
  - Wightman, R. (2019). *PyTorch Image Models (timm)*. GitHub: https://github.com/huggingface/pytorch-image-models

## 3. 임상 지침 및 심초음파 계측 공식 (Clinical Guidelines & Echocardiography Formulas)
- **2021 ESC 심부전 진단 및 치료 지침 (LVEF 분류 기준)**
  - McDonagh, T. A., Metra, M., Adamo, M., Gardner, R. S., Baumbach, A., Böhm, M., et al. (2021). *2021 ESC Guidelines for the diagnosis and treatment of acute and chronic heart failure*. European Heart Journal, 42(36), 3599–3726. https://doi.org/10.1093/eurheartj/ehab368
  - 본 프로젝트 리포트 기준: `LVEF ≥ 50%` (정상 범위, HFpEF/Normal), `40% < LVEF < 50%` (경도 저하, HFmrEF), `LVEF ≤ 40%` (저하, HFrEF).
- **양면 수정 심슨법(Biplane Modified Simpson 20-Disk) 및 단면 면적-길이법 (ASE/EACVI 권고안)**
  - Lang, R. M., Badano, L. P., Mor-Avi, V., Afilalo, J., Armstrong, A., Ernande, L., et al. (2015). *Recommendations for Cardiac Chamber Quantification by Echocardiography in Adults: An Update from the American Society of Echocardiography and the European Association of Cardiovascular Imaging*. Journal of the American Society of Echocardiography, 28(1), 1–39.e14.
  - 양면 수정 심슨법 (20-Disk): $V = \frac{\pi}{4}\sum_{i=1}^{20} a_i b_i \frac{L}{20}$
  - 단면 면적-길이법: $V = \frac{8A^2}{3\pi L}$, 박출률: $\text{EF} = \frac{\text{EDV} - \text{ESV}}{\text{EDV}} \times 100$.

## 4. 오픈소스 라이브러리 및 AI 코딩 도구
- **프레임워크·라이브러리:** PyTorch (`2.16.0+cu132`), `nnunetv2`, `timm`, `segmentation-models-pytorch`, `nibabel`, `SimpleITK`, `SciPy`, `NumPy`, `Matplotlib`, `Streamlit`.
- **AI 코딩 어시스턴트:** Google Antigravity (모델 실험 설계, 데이터 누수 감사, 평가·시각화·웹 데모 구현 및 디버깅 보조).
