# AI Hub RobotArm 검출과 관절·비전 행동 분류 실험

2026-12-08 06:57:40 UTC에 정적 프레임 확장 실험을 시작했다. 본 실험은 기존 연구의 정적 관절 비교를 영상 입력으로 확장한다. 연속 궤적의 Track과 연구 질문은 [기존 설계](../DESIGN.md)의 판정을 따른다. 원본의 출처와 프레임 검증 결과는 [데이터 검증 기록](AIHUB_VISION_REPORT.md)에 있다.

## 데이터와 실험 절차

- 기존 SHA-256까지 복원한 분할에서 앞서 확인된 비전 부적합 7행을 제외했다. Training 147,472행, Validation 10,074행, 과거 Test 10,076행으로, 모든 행동 분류 모델에 같은 프레임 집합을 사용한다. 각 분할의 영상 ID는 92,311개, 9,632개, 9,631개이며 교집합은 0이다. 파일명·영상 ID는 조인 및 집계 키로만 쓴다. `objects[].class_name`이 `RobotArm`인 폴리곤의 외접 상자를 계산하여 클래스 0의 정규화 YOLO 라벨로 저장했다. 상품 위치 주석은 없다.
- JPG는 학습용 디렉터리에서 원본 파일의 심볼릭 링크로 접근했다. Pillow 해상도·박스 경계 검증을 통과한 프레임을 쓰고 JPEG 종료 마커도 확인했다. 종료 마커가 없으면 Ultralytics가 파일을 복구하려 할 수 있으므로 링크 생성 전에 중단한다. 원본으로부터 생성한 TXT 라벨은 파생 영역에 저장한다.
- 파일럿은 seed 42 영상 그룹 표집으로 Training 2,049장, Validation 640장을 선정했다. 희귀 클래스도 표본에 포함하도록 행동별 영상 그룹 일부를 먼저 표집했으므로, 파일럿 점수를 전체 모집단 점수와 직접 비교하지 않는다. Train의 이송 실패가 49건, Validation이 15건이다. 전체 학습에서는 각 507건과 37건이다.
- 검출기는 사전학습 YOLO11n으로 640 입력에서 미세조정한다. 파일럿 2에폭에서 자동 배치를 측정했다. 전체 데이터에서는 배치 64, 워커 6, AMP, 최대 5에폭의 한 실행을 사용한다. Validation에서 고른 체크포인트를 동결한다. 과거 Test는 최종 재현 비교에서만 읽는다.
- 고정 ResNet18 및 ResNet50의 풀링 임베딩을 비교한다. 전체 입력은 224×224로 리사이즈하고 ImageNet 채널 정규화를 적용한다. ROI는 JPG를 letterbox한 640×640 입력에서 동결 YOLO의 최고 신뢰도 RobotArm 박스(최소 신뢰도 0.25)를 사용한다. 예측 박스를 실제 이미지 영역으로 제한한 뒤 ROIAlign으로 224×224를 추출한다. 미검출은 전체 이미지 임베딩으로 대체하고 ROI 모델에 미검출 여부를 입력한다. 학습용 ROI는 같은 Training에서 학습한 검출기의 예측으로, 검출기 자체에 대해 out-of-fold로 생성한 ROI는 아니다. Validation/Test의 영상과 검출 학습 영상은 분리했다.
- ResNet18은 512차원, ResNet50은 2,048차원이다. 두 백본의 전체 이미지·ROI 배열을 FP16으로 저장하고, 프레임 ID·체크포인트 SHA-256·매니페스트 SHA-256·ROI 설정을 기록한다. 각 파일에는 ROI 검출 여부와 letterbox 좌표도 있다. 중단되면 구성이 동일한 캐시의 완료 샤드를 재사용한다.
- 관절 기준은 정확 거리 KNN과 MLP다. KNN의 공통 후보 `k={1,3,5,9,15,25}`는 Validation macro F1로 선택한다. MLP 기준은 128차원 2층 ReLU 헤드다. 전체/ROI 비전 단독 및 6축+전체/ROI 융합에 같은 기준 헤드를 사용한다. 표준화 파라미터는 Training에만 적합하며 PCA는 이번 비교에서 사용하지 않는다. 분류 MLP 기준은 두 시드(42, 43)로 운용한다.
- 기준 중 Validation 평균 macro F1이 가장 높은 융합 입력에 Optuna를 적용한다. 시도 12회 또는 900초 상한과 median pruning을 적용한다. 1–3층, 폭 128/256/512, ReLU/GELU, Dropout, BatchNorm, 명시적 L2와 AdamW weight decay, class weight, focal loss, 학습률과 scheduler를 탐색한다. 최대 20에폭과 Validation macro F1 기준 patience 4를 사용한다. 최적 설정은 두 시드로 비교하고, 시드 42에서 활성화 함수만 바꾼 대조군을 추가한다.
- Accuracy, 클래스별 precision·recall·F1, macro precision·recall·F1, weighted F1, 혼동행렬과 train/val loss·macro F1 곡선을 저장한다. 과거 Test 비교는 모델 목록을 고정한 뒤 수행한다. 동일 관절 자세를 제외한 민감도 분석과 영상 ID 단위 paired bootstrap을 포함한다. 학습·검증 격차와 시드 편차를 함께 해석하며, 짧은 학습에서 두 점수가 낮다는 사실만으로 과소적합을 확정하지 않는다.

## 실행 환경과 파일럿

RTX 5070 Ti 16,303 MiB, NVIDIA PyTorch `2.14.0a0+4fdf77b940.nv26.08`, CUDA 13.4, Ultralytics 8.4.230, Optuna 5.1.0을 사용했다. 기존 OpenCV import에서 `libxcb.so.1` 누락으로 Ultralytics가 열리지 않았다. 기존 NVIDIA 환경과 시스템 패키지 설치 상태를 유지하면서, 헤드리스 OpenCV 4.13.0.92 휠을 실행 폴더에 풀어 해당 실행의 `PYTHONPATH`에서만 로드했다. YOLO11n·ResNet18·ResNet50 사전학습 파일과 해시를 로컬에 기록했다.

| 파일럿 | 관측값 |
|---|---:|
| YOLO 자동 배치 | 65 |
| YOLO 전체 시간 | 34.25초 |
| YOLO 최대 PyTorch 예약 VRAM | 9,088 MiB |
| YOLO Validation mAP50 / mAP50–95 | 0.3884 / 0.1657 |
| YOLO Validation Precision / Recall | 0.1448 / 0.7328 |
| YOLO 추론 / 전후처리 포함 배치당 이미지 평균 | 0.484 / 0.794 ms |
| 두 ResNet과 두 뷰 캐시 처리량 | 202.65장/초 |
| 특징 추출 배치 / 워커 | 48 / 4 |
| 특징 추출 최대 PyTorch 예약 VRAM | 1,664 MiB |
| 관절 KNN Validation macro F1 | 0.7036 |
| 관절 MLP Validation macro F1 | 0.3337 |
| ResNet50 전체 이미지 Validation macro F1 | 0.5339 |
| ResNet50 전체 이미지+관절, 기준 헤드 | 0.5509 |
| ResNet50 전체 이미지+관절, 파일럿 Optuna | 0.6016 |

파일럿 특징 배치 탐색은 16/32/48과 워커 4/8을 비교했다. 워커 시작과 모델 준비 시간이 포함된 짧은 탐색에서 배치 48·워커 4가 가장 빨랐다. 202.65장/초는 본 파일럿의 전체 캐싱 구간에서 측정했다. 파일럿으로 추산한 전체 특징 캐싱은 약 13분이며, 디스크 읽기 속도와 Detection ROI 수의 영향을 받는다. 실제 임대 금액은 청구 단가가 확인되어야 계산할 수 있다.

## 검출 위치 기준

Training 전체의 정규화 박스 좌표별 중앙값을 사용해 모든 Validation 이미지에 같은 박스를 예측했다. 10,074장의 평균 IoU는 0.5630이고, IoU 0.50/0.75/0.95 이상인 비율은 66.13%/29.23%/0.05%였다. 이 비교는 일정한 카메라 구도에서 박스 위치만 고정했을 때의 성능을 보여준다. 모든 점수에 동일한 신뢰도를 부여하는 AP 비교는 사용하지 않았다.

## 재현 명령

기존 데이터 감사의 `split_frames.parquet`과 사전학습 파일이 있는 상태에서 저장소 루트에서 실행한다. 아래 `full_data`, `full_detect`, `full_behavior` 등은 새로운 출력 경로로 지정한다. 샤드 캐시는 동일 설정으로 재개할 수 있다.

```bash
base=/workspace/results/aihub_vision/study
root=/workspace/datasets/aihub
models=/workspace/models/aihub_vision
export PYTHONPATH="$base/runtime" PYTHONDONTWRITEBYTECODE=1 YOLO_CONFIG_DIR="$base/yolo_config"

python lee_seungjun/robot_eda/aihub_vision_data.py "$base/../v1/split_frames.parquet" "$root" "$base/full_data"
python lee_seungjun/robot_eda/aihub_vision_detect.py "$base/full_data/dataset.yaml" "$models/yolo11n.pt" "$base/full_detect" --epochs 5 --batch 64
detector="$base/full_detect/fit/weights/best.pt"
python lee_seungjun/robot_eda/aihub_vision_features.py "$base/full_data/frames.parquet" "$root" "$detector" "$models" "$base/full_features" --batch 48 --workers 4
python lee_seungjun/robot_eda/aihub_vision_behavior.py "$base/full_data/frames.parquet" "$base/full_features" "$base/full_behavior" --epochs 20 --trials 12 --hpo-seconds 900

python lee_seungjun/robot_eda/aihub_vision_detect.py "$base/full_data/dataset.yaml" "$detector" "$base/historical_test_detect" --epochs 0 --split test
python lee_seungjun/robot_eda/aihub_vision_features.py "$base/full_data/frames.parquet" "$root" "$detector" "$models" "$base/test_features" --batch 48 --workers 4 --roles test
python lee_seungjun/robot_eda/aihub_vision_behavior.py "$base/full_data/frames.parquet" "$base/test_features" "$base/historical_test_behavior" --frozen "$base/full_behavior"
```

전체 실행에서 검출 2,700초, 특징 캐싱 1,800초, 분류 1,800초 및 Test 3개 명령 각각 600초의 복구용 실행 상한을 뒀다. 사용자 요청에 따라 GitHub 백업은 보류했다.
