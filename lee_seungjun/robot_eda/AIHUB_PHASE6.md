# AI Hub 71713 6차 통합 인식·상태 예측 연구

2026-12-08 UTC 15:42 시작. 기존 연구 체크포인트와 분할을 보존하고, 전체 Validation 10,074장 및 442개 영상의 시점 쌍으로 평가했다. 4-fold OOF는 Training 영상 ID로만 나눴고 시드 42·43을 사용했다. 범용 백본은 ImageNet 고정 특징으로 구축했으며 OOF 관절 회귀 head는 각 fold에서 새로 학습했다. 공유 CNN은 2시드에 후보당 3 epoch, GradNorm/PCGrad는 고정 캐시의 2시드·8 epoch 소형 실험이다. 이번 모델 선택에 기존 Test를 사용하지 않았다.

## 1–6차 비교

| 단계 | 조건 | 주요 결과 |
|---|---|---|
| 1차 정적 기준 | 6축 관절 입력 | 기존 관절 MLP Validation Macro F1 59.78%, KNN 67.55%, RF 68.22% |
| 2차 비전 확장 | 고정 CNN, 기존 분할 | RGB 75.41%, 관절+RGB 77.11%, YOLO box/Mask mAP50–95 99.01/96.31% |
| 3차 미세조정 | ResNet18, 두 시드 평균 | 관절+RGB+Mask 81.17%, 역사적 Test ROI 관절 MAE 1.8255, RF 변화량 Validation RMSE 11.6369 |
| 4차 강건성 및 잔차 | 추가 학습 파일럿 | CR 보류 33.38→41.78%, j6 역사적 Test MAE 2.8258, RF+CNN 잔차 Validation RMSE 11.1847 |
| 5차 논문 실험 | 동일 조건 대조 | MixStyle CR 보류 38.35→41.34%, 최신 ROI Validation Top-10 24.35%의 16k gallery 비교, CatBoost 변화량 11.2685 |
| 5차 이후 통합 파일럿 | 행동 549장, 실패 과대표집 | 측정 82.52%, 추정 82.08%. 변화량 442쌍에서 측정 11.18, 추정 18.25 |
| 6차 통합 | 원본 JPG 전체 Validation | 측정 81.48%, 추정 81.14%, RGB 75.47%. 카메라 변화량 18.25→14.58 |

5차 통합 파일럿과 이번 자연 분포 행동 성능은 표본 조건이 다르다. 구분된 Validation/역사적 Test와 카메라 보류 비교를 같은 열에서 순위화하지 않았다.

## 전체 Validation 및 오차 전파

| 입력 | 행동 Macro F1 | 이송 실패 AP |
|---|---:|---:|
| RGB, 라이브 | 0.7547 | 0.3884 |
| RGB+Mask, 고정 특징 | 0.7566 | 0.4183 |
| RGB+측정 관절, 고정 특징 | 0.7721 | 0.4549 |
| RGB+추정 관절, 고정 특징 | 0.7666 | 0.4605 |
| RGB+Mask+측정 관절, 라이브 | 0.8148 | 0.6096 |
| RGB+Mask+추정 관절, 라이브 | 0.8114 | 0.6032 |
| 관절 RF, 측정 | 0.6822 | 0.0826 |
| 관절 RF, 추정 | 0.4215 | 0.0601 |

라이브 ROI 발견율 100%, 관절 MAE 1.3869, j6 MAE 2.7412. 캐시의 검출/마스크 IoU와 관절별 MAE·RMSE·R²·P95·P99를 별도 표에 기록했다. 과거 검출·분할 mAP와 이번 IoU는 다른 지표다. 추정 관절의 전체 Training gallery 자세 검색과 K-means/GMM, posterior JS도 저장했다.

동일 캐시 조건의 predicted mask 행동 F1은 측정/추정 0.8148/0.8110, oracle mask는 0.8021/0.8022였다. Oracle은 마스크 입력만 교체했고 ROI는 동일했다. 모델이 예측 mask로 학습됐으므로 정답 mask 교체에 따른 입력 분포 차이가 있을 수 있다. 이 ablation은 mask의 훈련 효과나 oracle ROI 효과를 추정하지 않는다. 하나의 관절만 정답으로 바꾸면 **j1**에서 변화량 RMSE가 18.37→16.55로 가장 많이 줄었고, j6 단독 교체는 18.17이었다. 관절별 영향은 독립적·가산적이지 않다.

## 영상 그룹 OOF 및 최종 변화량 경로

Training 147,472장 전체에서 영상 ID 누수 검사를 통과한 4-fold 회귀로 OOF 관절을 생성했다. 기존 최종 미세조정의 fold별 재훈련 비용을 줄이기 위해 원 ROI 고정 특징 위에 fold별 새 회귀 head를 학습했다. 각 fold에서 head와 scaler는 held 영상에 접근하지 않았다. 기존 ROI 검출기는 동결 재사용했으므로 원본 이미지부터 새로 적합한 완전한 영상 파이프라인 OOF는 아니다. 각 학습 행에 대해 해당 영상이 제외된 RF 예측으로 MLP 잔차를 생성했다.

| 훈련 방식 | 측정 입력 RMSE | 기존 배치 ROI 추정 입력 RMSE |
|---|---:|---:|
| 깨끗한 실측 | 11.15 | 18.35 |
| 독립 Gaussian | 15.41 | 15.78 |
| 공분산 Gaussian | 15.53 | 15.79 |
| 자세 근접 경험 오차 | 14.51 | 15.18 |
| 실측·OOF 혼합 | 12.16 | 15.02 |
| OOF 추정 관절 | 14.53 | 14.80 |

OOF 후보는 배치 ROI Validation으로 선택했다. 동일 영상 분할의 실제 JPG 추론에서 두 시드 후보 평균은 **18.2507→14.5806**으로 개선됐다. 개선폭 **3.6702**, 영상별 대응 bootstrap 95% CI **[1.5583, 5.7966]**. 이 결과는 Validation 내부 확인이다. 측정 경로에 OOF 모델을 적용하면 성능이 낮아지므로 기존 RF+CNN 잔차를 유지한다. API는 측정 관절 전부 유효할 때 기존 경로, 전부 또는 일부 누락 시 카메라 전용 OOF 경로를 사용한다.

## Shared CNN, distillation 및 손실 균형

공유 ResNet18에서 Global 및 ROI 특징, 선택적 센서와 가용성 마스크를 사용하고 행동·관절·변화량·현재/미래 실패·임베딩·불확실성 출력을 만들었다. ROI 학습은 기존 Detector의 캐시를 사용했으며 분할기를 외부 모듈로 둔다. 시점 쌍이 없는 프레임의 변화량/미래 실패 loss는 마스킹했다.

| 공유 CNN, 카메라 입력 | 행동 F1 | 관절 MAE | 변화량 RMSE | 미래 실패 AP |
|---|---:|---:|---:|---:|
| Fixed | 0.6720 | 5.0966 | 15.8191 | 0.8244 |
| Modality dropout | 0.6634 | 5.1096 | 15.8950 | 0.8180 |
| Logit KD + dropout | 0.6801 | 5.1584 | 15.3872 | 0.8375 |
| Gated + uncertainty + KD | 0.6722 | 5.0254 | 18.7890 | 0.7956 |

KD는 고정 Teacher와 Temperature 2, 정답 CE를 유지한 logit KL의 응용이다. dropout 대조 대비 KD에서 행동·변화량이 개선됐지만 모듈형 결과를 넘지 않았다. Hinton과 FitNets의 완전 재현 대신 계산 예산에 맞춰 logit만 비교했다. gated/uncertainty 변형은 여러 요소를 함께 변경했다. GradNorm 및 PCGrad 파일럿은 같은 고정 특징·head에서 세 과제만 비교했다. GradNorm은 RMSE 약 15.21로 고정 가중치 15.58보다 개선했지만 행동 F1이 하락했다. PCGrad F1은 약 0.7297로 고정 0.7238보다 높았고 변화량 RMSE는 유사했다. 별도 공유 CNN의 gradient norm과 task cosine을 표에 보존했다. [Distillation](https://arxiv.org/pdf/1503.02531) · [FitNets](https://arxiv.org/pdf/1412.6550) · [Uncertainty Weighting](https://arxiv.org/pdf/1705.07115) · [GradNorm](https://proceedings.mlr.press/v80/chen18a/chen18a.pdf) · [PCGrad](https://arxiv.org/pdf/2001.06782)

## 자세 검색, 불확실성 및 일반화

동일 16,000 gallery와 4,000 query에서 추정 관절 직접 검색 Top-10 28.97%, 관절 후보→시각 재정렬 7.67%, 시각 후보→관절 재정렬 5.11%, 불확실성 가중 24.41%, 군집 제한 27.88%였다. 5차의 ROI head와 달리 이번은 4차 Smooth L1 적용 pose checkpoint다. 직접 검색을 기본값으로 유지했다. 거리와 행동 라벨 일치율, KNN 변화량 RMSE도 저장했다.

Validation을 영상 단위로 나눠 calibration 5,035장, 별도 evaluation 5,039장을 확보했다. group-max 방식의 관절별 90% 구간은 관측 프레임 coverage 89.78–90.99%였다. j6 평균 전체 구간 폭은 16.76 데이터셋 단위다. 새 도메인에서 coverage를 확인하지 않았다. 미래 실패 head는 카메라 입력 AP 0.8201, 측정 관절 입력 AP 0.8241이었다(Validation 442쌍·양성 65건). 영상 분리 Platt 적용 시 카메라 베이스의 보류 절반 Brier가 약 0.0880에서 0.0459로 줄었다. 현재 실패는 행동 softmax 점수를 제공하고 별도 확률 보정은 미실행이다.

촬영일·상품·CR의 개발/보류 그룹을 구성하고 두 그룹을 모두 Training에서 제외한 선형 probe를 비교했다. 이는 기존 재학습된 통합 모델의 신규 Holdout 결과가 아니다. 공유 후보의 마스크 제거, 부분 센서 누락, 센서 노이즈, 가림, 저해상도를 같은 Validation에서 평가했다. MixStyle/CORAL의 공유 CNN 통합, 독립 CR 조합 기준 최종 일반화 선정은 미실행이다.

## 비용, 내보내기 및 실행

PIL RGB 변환을 한 번만 수행한 뒤 서로 다른 입력 해상도를 생성했다. 기존 이미지 전처리와 배열이 정확히 일치하고 GPU 모델 출력이 수치 허용오차 내에서 일치함을 8장에 검증했다. 단일 프레임 Benchmark는 GPU warmup과 CUDA 동기화를 포함한다. 배치 및 Batch 1 지연을 별도 표기했다.

ONNX와 TensorRT는 표준화된 512차원 특징을 받는 RGB 행동 head까지 변환·실행했다. ONNX CPU reference 32개 입력에서 최대 logit 차이 2.87e-6, 분류 결정 일치 100%. TensorRT도 동일한 대표 난수 입력에서 결정이 일치했다. FP16/BF16은 head에서만 별도 비교했다. 전체 YOLO·ROI·RF·scikit-learn 잔차 단일 엔진과 torch.compile은 미실행이다. [NVIDIA TensorRT 문서](https://docs.nvidia.com/deeplearning/tensorrt/)

모듈형 센서별 경로를 채택했다. 공유 CNN은 빠른 core 후보이나 행동/관절 정확도 차이가 커서 대체하지 않았다. Pareto 표는 서로 다른 센서 경로와 출력 범위를 표시한다. 기존 대비 개선된 카메라 경로는 예측하는 모델에 추가해 확률 보정, 검색, 마스크 직렬화를 함께 수행하므로 전체 API와 core의 속도를 같은 작업으로 간주하지 않는다.

```bash
d=/workspace/results/aihub_vision
export PYTHONPATH="$d/study/runtime:${PYTHONPATH:-}"
python aihub_phase6_inference.py predict "$d/phase6/deploy/manifest.json" /path/to/frame.jpg
python aihub_phase6_inference.py predict "$d/phase6/deploy/manifest.json" /path/to/frame.jpg --joints J1 J2 J3 J4 J5 J6
```

로컬 산출물은 `/workspace/results/aihub_vision/phase6`이다. 기존 OpenCV GUI 의존성 대신 현재 서버에 있던 headless 환경을 재사용했다. OOF 일부 잔차는 설정한 30회 반복에서 수렴 경고가 있었으며 그대로 비교표에 포함했다. 후보/폴드와 라이브 배치는 파일로 저장해 재개할 수 있다. 분석·실행에 신규 다운로드나 환경 설치를 사용하지 않았다. [ROS 2 Jazzy 인터페이스](AIHUB_PHASE6_ROS2.md)

보류 범위는 최신 ROI 백본 자체의 4-fold 재훈련, FitNets 및 회귀 KD, 모든 조합의 noise-aware 분류, 신규 도메인에서 MixStyle/CORAL 통합 및 외부 테스트다. 두 관측점 변화량과 위험 점수는 관측 데이터의 예측 결과이며, ROS 제어 명령으로 사용하지 않았다.

## 종료 및 산출물 검증

15:54 UTC 기준 모든 예약 실행이 종료됐다. 원본 모듈형 Batch 1 p50/p95 47.36/48.37 ms, 단일 디코드 모듈형 42.77/43.49 ms, 전체 API 68.06/68.96 ms, 공유 KD core 27.65/28.20 ms였다. Batch 16 처리량은 동일 모델에서 37.43→44.51 images/s였다. 동시 실행하지 않은 최종 벤치마크로 비교했고 표의 VRAM은 PyTorch 할당량이다. 공유 경로 벤치마크 프로세스는 비교를 위해 기존 모듈도 메모리에 두었다.

전체 결과 CSV·Parquet, 실행 Notebook, Pareto 그래프, Manifest 및 측정/카메라/부분 누락 JSON 예제를 검증했다. 선택 모델은 `phase6/oof/forecast_oof_42.joblib`, `forecast_oof_43.joblib`과 `forecast_pca.joblib`이며 행동·관절 head는 기존 체크포인트다. 두 OOF 잔차 모델, scaling, calibration 및 기존 체크포인트는 Manifest에서 참조한다.
