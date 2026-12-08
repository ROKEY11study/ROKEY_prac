# RobotArm 비전 기반 관절 상태와 행동 비교

작업 시작은 2026-12-08 07:33:22 UTC다. 기존 정적 관절 연구를 재현 비교의 기준으로 사용한다. 현재 확장은 정적 상태 추정과 두 관측점 사이의 변화에 한정하며, 연속 궤적 연구의 Track S/Q/H 결정은 [DESIGN.md](../DESIGN.md)를 따른다. 사용자가 잔여 임대 시간이 40시간 이상임을 알려 기존 인스턴스에서 전체 비교를 진행했다. GPU 과금 단가는 미확인으로, 실제 경과 시간과 자원 사용량을 기록한다.

## 기존 결과 점검

GitHub 원격 main의 HEAD와 로컬 기준은 모두 `0814d47e9cc5310573083d38237a5669b27bbe2c`였다. 이전 결과는 공개된 기존 실험 집계로 유지한다. Softmax Regression, Logistic Regression, KNN, 6축 MLP, PCA, Autoencoder, K-means, GMM, DBSCAN은 코드와 결과를 확인했다. 기존 연구에는 Random Forest, Extra Trees, Decision Tree, HistGradientBoosting, LightGBM, XGBoost, CatBoost, 앙상블, RBF SVM 예비 비교도 있다. 현 환경의 sklearn 트리 네 종류는 기존 설정으로 학습 코호트에서 재적합한다. LightGBM, XGBoost, CatBoost는 현재 설치 환경에서 import 대상이 없어서 과거 결과로 남긴다. 기존 관절 모델의 로컬 체크포인트를 확보하지 못해 A–C는 과거 구조를 같은 유효 코호트와 새 공통 학습 설정으로 재적합하는 비교다. 과거 성능과 재적합 성능은 표에서 분리한다. [정적 관절 연구 보고서](PROJECT_REPORT.md) · [기존 실패 분석](behavior_failure_results/REPORT.txt)

| 과거 실험 | 과거 Macro F1 | 과거 평가 집합 |
|---|---:|---|
| Softmax | 0.4966 | Validation check |
| 6축 MLP 64–32 | 0.5617 | Validation check |
| 6축+GMM MLP | 0.6181 | Validation check |
| KNN | 0.6676 | Validation check |
| 정확 거리 KNN | 0.6796 | 영상 그룹 nested CV OOF |
| Random Forest F0 | 0.6857 | 영상 그룹 nested CV OOF |

## 기존 Detection 종료

기존 체크포인트를 동결했다. 학습 5에폭과 Validation 추론에서 mAP50 0.99010, mAP50–95 0.99009, Precision 0.99990, Recall 0.99990이었다. 학습 box loss 0.2700→0.1094, Validation box loss 0.1466→0.0723으로 함께 감소했다. Validation mAP50–95는 0.98860→0.99007이었고 2에폭에서 0.98734로 소폭 하락했다. 이 기록에서 학습 손실 감소와 지속적인 검증 성능 악화가 함께 나타나지는 않았다. 새 카메라나 독립 환경 성능은 확인할 자료가 없어 일반화 결론을 보류한다.

동결 가중치의 기존 Test 10,076장 평가에서 mAP50 1.0000, mAP50–95 0.99699, Precision과 Recall 1.0000이었다. 이 Test는 과거 연구에서 분석한 분할이다. 배치 16 평가의 이미지당 GPU 추론은 0.431ms, 전후처리를 포함하면 0.750ms였다. 데이터 로더의 JPG 읽기 시간과 단일 이미지 서비스 지연은 이 지표의 범위 밖이다. 기존 학습에서 PyTorch 최대 예약 VRAM은 8,966MiB였다. 예비 검출 하위 IoU 표본은 640장 Validation에서 최저 0.9313이었고, 본 실행에서는 전체 기존 Validation/Test에서 낮은 IoU 및 미검출을 사례별로 확인한다. 별도 Detection 재학습을 실행하지 않았다.

## 비교 프로토콜

- 기존 학습 코호트는 영상 ID 중복 없이 Training 147,472, Validation 10,074, 과거 Test 10,076이다. 동일 프레임 ID 순서를 검증한 파일을 비교 모델 모두에 사용한다. 폴리곤을 정규화한 YOLO 라벨을 새 작업 경로에 저장하고, 원천 JPG는 심볼릭 링크로 읽는다.
- YOLO11n-seg 파일럿은 Training 2,049장, Validation 640장, 4에폭, 자동 배치 53, AMP를 사용했다. 기존 Detection과 별도 체크포인트다. 전체 실행은 배치 52, 워커 6, 640 입력의 4에폭으로 고정했다. 파일럿은 56.49초, 8,672MiB, Mask mAP50–95 0.8700이었다.
- ResNet18 전체 이미지·검출 ROI·예측 마스크·배경 제거 RGB는 512차원이다. RGB와 Mask의 결합은 임베딩 연결 1,024차원이다. 정답 마스크와 정답 마스크 배경 제거는 별도 Oracle이다. 두 마스크의 IoU는 letterbox 공간의 래스터 마스크로 계산하고, 전이의 마스크 변화량은 80×80으로 축소한 차이를 쓴다. 예측 ROI가 없으면 전체 RGB를 사용하고, 마스크가 없으면 0 마스크를 기록한다. Training에 사용한 마스크·ROI 예측은 in-sample이며 보류 분할의 영상으로 검출기를 학습하지 않았다. 파일럿의 전체 캐싱 처리량은 218.40장/초, 탐색 배치 32·워커 6, PyTorch 예약 VRAM 1,340MiB였다.
- A–D는 관절만 사용해 모델 구조의 효과를 확인한다. E–G는 동일 헤드에 전체 RGB, ROI, Mask를 각각 주며 H–J는 각각에 여섯 관절값을 붙인다. 별도 배경 제거 RGB와 RGB+Mask 대조군도 둔다. D의 설정 하나씩을 바꿔 Dropout, L1, L2, AdamW decay, BatchNorm, class weight, focal, 과대표집, scheduler를 비교한다. Optuna는 가장 높은 Validation 융합 계열에서 6회 또는 420초로 제한한다. 두 시드 42/43, 최대 16에폭, Validation early stopping을 사용한다. 파일럿은 seed 42와 4에폭을 사용한다. 10% 및 33% Training 영상으로 관절·RGB 융합의 데이터 크기 학습곡선도 만든다. 과거 Test 보고 전에 Validation 결과로 모델을 고정한다.
- 관절 회귀는 6출력 MLP이며, 기록 단위에서 MAE/MSE/RMSE/R²를 축별로 집계한다. Training scaler와 PCA·KMeans·GMM을 고정하여 예측 관절값의 군집 일치율을 Training 최빈 군집과 나란히 비교한다. 기존 객체별 군집 설정과 구분되는, 맞춘 코호트의 전역 군집 재적합이다.
- PCA에는 Training 적합 후 나머지 분할을 투영한다. Autoencoder는 이 PCA 공간에서 Training만 최적화하고 Validation 복원 오차로 에폭을 고른다. K-means·GMM은 Training 최대 25,000행, DBSCAN은 최대 8,000행을 고정 표집해 적합한다. DBSCAN의 보류 할당은 Training core point와의 거리 및 eps로 정의한다. Silhouette는 분할에서 최대 2,000행, DBSCAN은 노이즈를 제외한 결과를 쓰며 ARI/NMI에는 노이즈 라벨을 남긴다. 퓨전에서 시각 차원 수가 많으므로 표준화 후 거리에 시각 특징이 크게 기여할 수 있다.

## 상태 전이와 후속 실패

| 분할 | 유효한 두 프레임 영상 | 행동 변경 | 다음 프레임이 실패 행동 | 현재 실패 라벨 없음 → 다음 실패 |
|---|---:|---:|---:|---:|
| Training | 55,161 | 12,412 | 8,859 | 2,485 |
| Validation | 442 | 86 | 65 | 20 |
| 기존 Test | 445 | 88 | 66 | 22 |

공식 전체의 69,786쌍에서 분할 밖 단일관측과 비전 부적합 행을 제외한 56,048쌍이다. JSON 시각으로 정렬하고 기록값의 차이 Δq를 만든다. 각도 단위와 주기성이 미확인이므로 물리 변위·각속도로 해석하지 않는다. 원본 간격을 나눈 뒤 행동, K-means, GMM과 시각 군집의 1단계 조건부 확률을 집계하며, 1~2개 관측으로 Markov 성질이나 정상성을 검증할 수는 없다. Parquet의 수치와 CSV의 전이 수·확률을 함께 보존한다.

후속 모델의 입력은 현재 관절값, 현재 이미지 임베딩, 또는 두 입력의 결합이다. 간격을 포함한 모델은 예측 시점에 관측 수평선을 지정할 수 있다는 조건의 비교다. 다음 RGB·q·라벨은 정답과 평가에만 포함한다. Δq=0 Persistence와 비교한다. 실패는 다음 관측에서 두 실패 행동 라벨 중 하나가 나타나는 사건으로 정의한다. Validation에서 macro F1 기준과 FPR 1% 목표 작동점을 고정하고, 기존 Test에서 실제 FPR과 Recall을 보고한다. 현재 실패 라벨이 없는 프레임의 하위집합도 따로 평가한다. 소수 실패 사례의 비율은 표본 수와 같이 해석한다.

## 추가 시계열 데이터

공식 71713의 파일 목록 메타데이터를 다시 조회했다. 공개 목록은 ZIP 805개이며 MP4/TXT 개별 File Key는 없었다. 공식 명세에는 원본 MP4, 관절·센서 TXT, 파지 성공·안정성·상태 시퀀스 메타데이터가 별도 유형으로 등록돼 있다. 로컬 4개 ZIP의 멤버 목록은 JPG 및 프레임 JSON만 확인됐다. JPG JSON의 영상 ID가 연결 후보지만 같은 이름의 MP4·TXT·별도 JSON으로 실제 조인하거나 동기화한 것은 아니다. TXT에 시각 열이 있는지, 각도 단위와 순서, 제어 명령, 실제 Action, 그리퍼 상태, 보상·종료 정보가 들어 있는지는 대표 원본이 필요하다. [AI Hub 71713 명세](https://aihub.or.kr/aihubdata/data/view.do?dataSetSn=71713)

| 공개 목록 파일 | File Key | 용량 | 범위 |
|---|---:|---:|---|
| VS_Robot_arm_흡착그리퍼.zip | 528200 | 6,098,145,955 B | 확보한 검증 JPG 목록 |
| TS_Robot_arm_흡착그리퍼.zip | 527798 | 48,848,365,172 B | 확보한 학습 JPG 목록 |
| VL_Robot_arm_흡착그리퍼.zip | 528401 | 125,064,159 B | 확보한 검증 프레임 JSON |
| TL_Robot_arm_흡착그리퍼.zip | 527999 | 1,000,139,397 B | 확보한 학습 프레임 JSON |
| SbL.zip | 549748 | 15,196,998,385 B | 서브라벨. MP4·TXT·행동 메타데이터 포함 여부 미확인 |

새 대용량 데이터 다운로드는 수행하지 않았다. 공개 목록과 로컬 ZIP 멤버 자료는 결과 폴더에 남겼다. 대표 시도 한 건의 MP4·TXT·행동 JSON과 동기화/열 정의를 확보하면 BC·ACT·Diffusion Policy의 관측–Action 페어를 확인할 수 있다. RL에는 추가로 보상·다음 상태·종료 또는 환경 인터페이스가 필요하다.

## 실행과 재개

산출물은 `/workspace/results/aihub_vision/extension`에 있다. 이전 `study`와 `v1`은 입력으로 읽는다. 기존 Ultralytics가 사용하던 로컬 헤드리스 OpenCV 경로를 활용했다. 신규 모델 자산은 YOLO11n-seg 사전학습 가중치 한 파일이며 시스템 PyTorch·CUDA 패키지나 원본 ZIP/JPG/JSON을 수정하지 않았다.

```bash
base=/workspace/results/aihub_vision
out="$base/extension"
py=lee_seungjun/robot_eda
root=/workspace/datasets/aihub
weights=/workspace/models/aihub_vision
export PYTHONPATH="$base/study/runtime" PYTHONDONTWRITEBYTECODE=1 YOLO_CONFIG_DIR="$out/yolo_config"
export OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2

python "$py/aihub_vision_data.py" "$base/v1/split_frames.parquet" "$root" "$out/full_data" --segment
python "$py/aihub_state_pairs.py" "$out/full_data/frames.parquet" "$out/pairs"
python "$py/aihub_vision_detect.py" "$out/full_data/dataset.yaml" "$weights/yolo11n-seg.pt" "$out/full_seg" --epochs 4 --batch 52
python "$py/aihub_mask_features.py" "$out/full_data" "$root" "$base/study/full_detect/fit/weights/best.pt" "$out/full_seg/fit/weights/best.pt" "$weights/resnet18-f37072fd.pth" "$out/full_embedding" --roles train val test
python "$py/aihub_legacy_trees.py" "$out/full_data/frames.parquet" "$out/legacy_refits"
python "$py/aihub_state_comparison.py" "$out/full_data/frames.parquet" "$out/full_embedding" "$out/pairs/posture_models.joblib" "$out/comparison" --mode behavior --trials 6 --legacy "$out/legacy_refits"
python "$py/aihub_state_comparison.py" "$out/full_data/frames.parquet" "$out/full_embedding" "$out/pairs/posture_models.joblib" "$out/comparison" --mode regression
python "$py/aihub_feature_space.py" "$out/full_data/frames.parquet" "$out/full_embedding" "$out/pairs/pairs.parquet" "$out/feature_space"
python "$py/aihub_next_state.py" "$out/pairs/pairs.parquet" "$out/full_embedding" "$out/next_state"
```

동일 설정의 특징 샤드와 완료한 비교 모델은 재사용한다. 상태쌍 저장에서 PyArrow가 범주형 interval을 쓰지 못한 첫 오류는 간격 범주를 문자열로 직렬화하고 이미 적합한 관절 모델을 불러와 복구했다. CPU 군집과 기존 트리 재적합에 각각 최대 두 연산 스레드와 낮은 우선순위를 적용했다. GPU 로그는 5초마다 남긴다. 각 단계는 독립 디렉터리와 입력 체크포인트를 사용한다.

## 전체 실행 결과

### 윤곽 학습과 시각 특징

YOLO11n-seg는 전체 4에폭에서 Validation Mask mAP50–95가 0.9236 → 0.9308 → 0.9548 → **0.9631**로 개선됐다. 마지막 재평가에서 Mask mAP50 0.9901, Precision 0.9999, Recall 0.9999였다. 학습과 Validation 평가까지 1,393.28초, PyTorch 최대 예약 VRAM은 8,508MiB였다. 167,622장의 ResNet18 특징과 마스크·검출 진단량은 배치 32, 워커 6에서 747.03초, 224.38장/초로 저장했다. 최대 예약 VRAM은 1,340MiB였다. 파일럿 사례에서는 가려지거나 프레임에 잘린 링크가 빠지고, 떨어지는 밝은 상품 일부가 마스크에 포함되는 장면이 있었다.

### 기존 관절 모델 대비 행동 분류

아래 수치는 같은 유효 이미지 및 관절 표본을 사용했다. 신경망은 시드 42·43의 평균이며, KNN과 트리의 고정 실행은 단일 값이다. H는 Validation 기준으로 채택하고 과거 Test 점수로 교체하지 않았다.

| 모델 | Validation Macro F1 | 기존 Test Macro F1 |
|---|---:|---:|
| A. 6축 Softmax | 0.5058 | 0.5134 |
| B. 6축 KNN | 0.6755 | 0.6795 |
| C. 6축 기존 구조 MLP | 0.5978 | 0.6030 |
| D. 6축 확장 MLP | 0.6035 | 0.6092 |
| E. 전체 RGB | 0.7541 | 0.7502 |
| F. 검출 ROI | 0.7528 | 0.7285 |
| G. 예측 마스크 | 0.6712 | 0.6713 |
| **H. 관절 + 전체 RGB** | **0.7711** | **0.7645** |
| I. 관절 + 검출 ROI | 0.7625 | 0.7420 |
| J. 관절 + 예측 마스크 | 0.6762 | 0.6815 |
| 6축 Logistic Regression | 0.4943 | 0.5012 |
| 6축 Random Forest | 0.6822 | 0.6859 |
| 관절+GMM posterior 기존 구조 MLP | 0.6224 | 0.6278 |
| 시각 PCA16 KNN / 융합 PCA16 KNN | 0.6403 / 0.6404 | 0.6477 / 0.6514 |
| RGB+예측 마스크 임베딩 | 0.7596 | 0.7554 |
| 배경 제거 RGB | 0.7022 | 0.6888 |
| Validation 최고 융합 입력 + Optuna | 0.7593 | 0.7679 |

H의 Validation 시드 표준편차는 0.0015, 기존 Test에서는 0.0013이었다. 기존 Test에서 H의 시드 42 결과는 KNN보다 Macro F1이 0.0859 높았다(영상 ID paired bootstrap 95% CI 0.0553–0.1092). 가장 높은 관절 단독 모델인 Random Forest 대비 차이는 시드 42에서 0.0795 [0.0482, 0.1025], 시드 43에서 0.0777 [0.0461, 0.1030]이었다. 이 신뢰구간은 기존 Test 영상 그룹 내부의 표본 불확실성을 나타낸다.

| 가설 | 실측 판단 |
|---|---|
| H1. 깊이·폭 확대 | D−C의 Validation 평균 차이는 +0.0057이다. 기존 Test에서는 시드 42 +0.0132, 시드 43 −0.0009로 개선이 일관되지 않았다. |
| H2. 관절 입력에 비전 추가 | 같은 헤드의 H−D에서 Validation 평균 +0.1676. 기존 Test의 영상 단위 bootstrap 차이는 두 시드 모두 양수였다. |
| H3. ROI 효과 | F−E는 Validation 평균 −0.0013, 기존 Test −0.0217이다. 두 시드의 기존 Test 차이 신뢰구간은 0을 포함했다. |
| H4. Mask 효과 | Mask 단독 G는 ROI F보다 기존 Test 평균 0.0572 낮았다. 두 시드 차이 신뢰구간이 모두 음수였다. 관절을 더한 J도 ROI 융합 I에 미달했다. |
| H5. 융합 대 비전 단독 | H−E의 Validation 평균 +0.0169, 기존 Test 평균 +0.0143. 기존 Test 두 시드의 차이 신뢰구간은 0을 포함했다. |
| H6. 불균형 처리 | 6축 D의 이송 실패 Recall은 두 시드 모두 기존 Test에서 0이었다. Class weight만 추가하면 62.16%·64.86%까지 올라갔고 Precision은 5.58%·5.47%였다. |
| H7. 시각 관절 추정의 군집 재현 | RGB+Mask 관절 회귀에서 기존 Test K-means 일치율 94.91%, GMM 일치율 56.57%였다. Training 최빈 군집 기준의 41.32%, 36.10%를 각각 넘었다. |

기존 Test의 이송 실패는 **37건**이다. H에서 이송 실패 Recall은 시드 42가 14/37, 시드 43이 12/37이었다. 시드 42는 Precision 63.64%, AP 0.4755였고 KNN과 Random Forest의 AP는 각각 0.0203, 0.0711이었다. 파지 실패 F1은 같은 시드 H 0.6583, KNN 0.5457, Random Forest 0.5663이었다. 이송 실패 Recall을 우선한 6축 class weight는 오탐과 맞바꾼 개선이므로 Macro F1 모델과 운영 기준을 분리한다.

D에서 한 항목만 바꾼 Validation 평균은 과대표집 0.6319, L2 0.6263, Dropout 0.6248, class weight 0.6140, focal 0.6072, scheduler 0.6055, AdamW 0.6029, BatchNorm 0.6025, L1 0.6008이었다. D 기본은 0.6035였다. Optuna 6회 중 5회가 완료되고 1회가 가지치기됐다. 현 탐색에서 Validation 기준 H 기본 헤드를 넘지 못했다. H 헤드에는 265,990개 파라미터가 있으며, 시드별 학습 및 Validation 산출에 3.47–4.38초가 걸렸다. 입력으로 캐시된 임베딩을 사용한 시간이다. 선택 에폭의 Train F1은 0.8040·0.8546, Validation F1은 0.7721·0.7700으로 시드에 따라 일반화 격차가 달랐다.

### 이미지 기반 관절 회귀

| 입력 | Validation MAE | Validation RMSE | 기존 Test MAE | 기존 Test R² |
|---|---:|---:|---:|---:|
| 전체 RGB | 4.2233 | 7.9850 | 4.2175 | 0.8590 |
| 검출 ROI | 3.2872 | 6.1929 | 3.2809 | 0.9189 |
| 예측 Mask | 2.9338 | 6.0979 | 2.9677 | 0.9197 |
| 배경 제거 RGB | 3.1987 | 6.5392 | 3.1993 | 0.9090 |
| **RGB+예측 Mask** | **2.7615** | **5.5674** | **2.7638** | **0.9320** |
| 정답 Mask Oracle | 2.8883 | 5.9917 | 2.9563 | 0.9182 |
| 정답 Mask 배경 제거 Oracle | 3.3714 | 6.6999 | 3.3996 | 0.9043 |

두 시드 평균이고 MAE·RMSE는 원시 관절 기록 단위다. RGB+예측 Mask는 Validation K-means 94.60%, GMM 56.44% 군집 일치율을 보였다. Mask가 행동 분류의 단독 표상으로는 ROI보다 약했지만, RGB와 결합하면 관절 회귀에 유용했다. 물리 관절각 오차 또는 다른 로봇에서의 성능에 대한 증거는 현재 자료에 없다.

### 벡터 공간과 두 시점 예측

Validation PCA 공간에서 GMM이 행동과 보인 ARI/NMI는 6축 0.3538/0.4485, 전체 RGB 0.0076/0.0087, 예측 Mask 0.2046/0.3154, 관절+RGB 0.0009/0.0094였다. 6축 PCA K-means의 Silhouette는 0.4783, RGB 0.1960, Mask 0.2123, 융합 0.1933이었다. RGB AE는 K-means Silhouette를 0.4142로 높였지만 NMI는 0.0086에 머물렀다. 지정한 거리에서 군집이 잘 나뉘는 것과 행동이 군집별로 잘 분리되는 것은 별개의 결과다. RGB 및 융합 분류기의 지도 성능 향상은 이 비지도 군집 점수로 대체할 수 없다. 차원 수가 다른 표상을 같은 유효 데이터와 절차로 비교했으나, Silhouette를 서로 다른 공간의 절대적 적합도로 읽지는 않는다. PCA 분산, 공분산, AE 잔차, DBSCAN 노이즈, 군집별 행동·실패와 전이 표는 `feature_space/`에 있다.

관절 Δq 예측의 Validation RMSE는 Persistence 29.4561, 관절 16.5756, 전체 RGB 15.8623, 관절+RGB 14.2226, 관절+RGB+간격 **13.9196**이었다. 기존 Test에서 시간 조건 융합은 RMSE **12.9452**, MAE 7.1483이었고, 관절 단독은 RMSE 13.6510, MAE **7.1164**였다. 시간 조건 융합은 큰 오차를 제곱으로 반영하는 RMSE에서 우세했고 MAE까지 모두 개선되지는 않았다. 시간 입력은 주어진 다음 관측점까지의 간격이며, 간격 자체를 예측한 실험은 아니다.

현재 실패 라벨이 없는 쌍에서 Validation FPR 1% 목표로 임계값을 고정했다. 다음 관측의 실패 행동은 Validation 20/397개, 기존 Test 22/401개다.

| 입력 | Validation AP | Validation Recall | 기존 Test AP | 기존 Test Recall | 기존 Test FPR |
|---|---:|---:|---:|---:|---:|
| 관절 | 0.1957 | 5.00% | 0.1749 | 0.00% | 0.79% |
| RGB | 0.7400 | 62.50% | 0.8565 | 52.27% | 0.00% |
| 관절+RGB | 0.7569 | 62.50% | 0.7586 | 54.55% | 0.40% |
| 관절+RGB+간격 | 0.7826 | 65.00% | 0.7741 | 56.82% | 0.66% |

AP는 PR 곡선의 average precision이다. 표의 Recall, FPR은 두 시드 평균이다. RGB 단독이 과거 Test에서 AP가 높았고 간격 융합은 고정한 작동점의 Recall이 높았다. 실패 관측이 적어 이 결과로 안정적인 운영 임계값이나 실시간 조기경보 성능을 확정할 수 없다.

Training에서 적합한 간격별 행동 전이 참조 모델은 Validation에서 다음 행동 정확도가 82.58%, 기존 Test에서 81.57%였다. 조건을 간격으로 나누지 않으면 각각 78.73%, 78.65%였다. 이 참조 모델은 현재 행동 라벨을 사용하는 별도 비교다. Vision 기반 모델의 입력에는 다음 프레임의 상태나 라벨이 없다. Δz 저장값, 예측·Oracle 마스크의 관측점 IoU, 간격별 통계는 `feature_space/paired_visual_changes.parquet`와 `delta_by_gap.csv`에 있다.

### 최종 검증과 자원

- 기존 Test의 동결 YOLO11n-seg Mask mAP50 / mAP50–95는 1.0000 / 0.9721이었다. 전후처리 및 모델 추론은 검증 배치에서 이미지당 평균 0.980ms였다. 프레임별 예측 마스크와 정답의 평균 IoU는 Validation 0.9564, 기존 Test 0.9564다. 고정 신뢰도 0.25에서 Validation의 박스 1장과 마스크 1장이 IoU 0.5에 미달했고, 기존 Test에는 해당 사례가 없었다. 낮은 IoU 프레임, RGB·정답 윤곽·예측 비교와 점수는 `figures/`에 기록했다.
- 파일럿 회귀가 기존 K-means의 중심과 다른 float dtype을 전달해 첫 실행에서 중단됐다. 저장된 자세 scaler·군집은 보존하고, 예측을 요청할 때 중심 dtype으로 맞춰 회귀 단계만 재실행했다. 동작 검증은 분류 파이프라인, 벡터 공간, 두 시점 예측의 소규모 실행으로 확인했다.
- 전체 비교와 Notebook 출력은 08:19:45 UTC에 완료됐다. 시작부터 약 46분 23초다. 5초 표본의 평균 GPU 사용률과 최대 VRAM은 세그멘테이션 약 74.9%·9,360MiB, 특징 캐싱 38.4%·1,711MiB, 이후 헤드·평가 17.1%·1,839MiB였다. GPU 사용률은 파일 디코딩과 CPU 집계가 섞인 표본 평균이다. 호스트 측정 구간에서 62.4GiB RAM 중 가용 RAM은 최저 약 54.0GiB, SSD 가용 공간은 최저 약 375.5GiB였다. 새 결과 디렉터리는 약 7.0GiB다.
- 채택 비교 설정은 행동 분류용 **관절+전체 RGB**와 관절 상태 추정용 **RGB+예측 Mask**다. 동시점 분류의 H2 효과는 두 시드에서 일관됐고, H1/H3/H5의 효과는 표본과 시드의 불확실성에 유의한다. Mask는 행동 분류 G의 단독 표현에는 약했고 관절 회귀에는 도움이 됐다. 동일 수집 환경의 과거 Test에 한정한 평가다. 학습, 캐시, 모델 평가와 Figure/Notebook은 완료했다. 독립 환경·연속 Episode·실제 Action 검증과 추가 데이터 다운로드는 미실행이다.
