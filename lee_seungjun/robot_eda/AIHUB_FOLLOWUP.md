# 미세조정·특징 공간·강건 회귀 후속 비교

2026-12-08 08:28 UTC에 동일 정적 분할과 기존 캐시를 이용한 후속 작업을 시작했다. [기존 기준과 재현 조건](AIHUB_STATE_EXTENSION.md)

| 완료한 검증 | 결과 |
|---|---|
| 회귀 손실 비교, 시드 42·43 | 자세 추정의 Validation RMSE는 MAE 5.3165, MSE 5.4599. 두 관측점의 Δq 예측은 Huber δ=5 13.8570, MSE 13.9196 |
| Huber 제어 | 표준화 목표에서 δ=0.1/0.5/1/2/5를 비교. Huber δ=1과 Smooth L1 β=1 결과가 같음 |
| 융합 구조의 Validation Macro F1 | Early 0.7706, Gated 0.7611, Intermediate 0.7490, Attention 0.7453, Late 0.7291 |
| 2에폭 CNN 파일럿 | ResNet18 부분 미세조정과 관절+RGB+마스크의 행동 Macro F1 0.6437. 자세 추정은 ResNet18 부분 미세조정 ROI MAE 6.5061. 파일럿은 영상 표집 기준의 중간 결과 |

고정 입력과 같은 구조로 회귀 손실만 바꿨으며, 공통 선택 지표는 Validation 원시 기록 단위 RMSE다. 기존 Test는 모델 선택에 사용하지 않았다. 날짜·상품·CR 코드 Holdout은 기존 코호트 내 별도 검증이며 CR의 물리 모델 매핑은 미확인이다.

전체 CNN 실행은 첫 모델의 체크포인트까지 남아 있고 완료 지표가 없다. 전체 미세조정 비교, 후속 다중 과제 헤드, Metric Learning, 이미지 및 YOLO 교란 검증은 완료 성능을 보고하지 않는다. 재개할 때 기존 이미지 및 특징 캐시를 사용하고 완료 표시가 있는 모델을 재사용한다. 원본과 이전 실험 결과는 기존 경로에 보존했다.

- `aihub_cnn_finetune.py`는 GPU 파일럿과 선택한 백본의 전체 재평가를 실행한다.
- `aihub_loss_ablation.py`, `aihub_fusion_followup.py`, `aihub_geometry_followup.py`는 기존 확장 결과 디렉터리와 독립 출력 디렉터리를 인자로 받는다.
- `aihub_pose_heads.py`, `aihub_metric_followup.py`, `aihub_shift_probes.py`, `aihub_yolo_shift_probes.py`는 후속 평가를 각각 실행한다. 각 CLI의 `--help`에서 입력을 확인할 수 있다.
- 관절 군집 재사용 시 저장된 K-means 중심과 같은 자료형으로 예측 입력을 변환한다.
