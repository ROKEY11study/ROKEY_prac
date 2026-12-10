# 동결 런타임 이전 및 호환성

| 기존 심벌 또는 명령 | 현재 구현 |
| --- | --- |
| `aihub_suction_phase8_inference.Phase8Observations` | `runtime.inference.product.Observations` |
| `aihub_suction_phase8_inference.Phase8Product` | `runtime.inference.product.ProductInference` |
| `aihub_phase6_inference.Phase6Inference` | `runtime.inference.robot.RobotObservations` |
| `aihub_integrated_inference.RobotInference` | `runtime.inference.robot.RobotInference` |
| `aihub_suction_affordance.UNetLite`, `aihub_suction_phase8_grasp.ROIHeatmap`, `aihub_suction_pointnet.SurfacePointNet` | `runtime.models.product`의 클래스 |
| `aihub_suction_data.ZipMembers` 및 데이터셋 | `data.zip_members` 및 `data.datasets` |
| `robot_eda/aihub_phase10_worker.py` | 기존 명령과 `observation_worker.py`가 같은 `runtime.worker` 실행 |

기존 평가 및 학습 CLI와 위 import 경로는 유지한다. `robot_eda`에서 직접 실행한 역사적 명령은 `_runtime_compat.py`를 통해 상위 런타임을 읽는다. 현재 Worker는 `robot_eda` 없이 import할 수 있다. 기존 상태 가중치는 같은 Layer 키로 읽으며. 로컬 파일 기반 Manifest를 사용한다.

## 자산 복원

1. 9차 `phase9_final_manifest.json` 및 이 파일에서 참조하는 체크포인트를 로컬 머신에 복사한다. 상대 위치에 있는 6차 `phase6/deploy/manifest.json` 및 참조 파일과 조회 갤러리·스케일러·보정 파일도 유지한다.
2. 10차 실행 디렉터리의 `frozen_models_after.json`, `additional_runtime_hashes.json`을 확보한다. 두 목록의 12개 및 19개 SHA-256을 비교한다. 체크포인트와 해시 목록의 생성 근거는 9차 동결 보고서와 10차 실행 보고서를 참조한다.
3. 저장 위치를 바꿀 경우 새 Manifest 사본의 절대경로와 조회 리소스 경로를 일치시킨다. 실행에서 사용되는 경로는 기존 경로 해석과 같다. 과거 파일을 복원할 수 없으면 해당 해시 검사 또는 추론을 차단 상태로 표시한다.
4. 기존 NGC CUDA Python을 `worker_python`으로 지정하고 NGC의 로컬 OpenCV 의존 경로를 `worker_pythonpath`로 전달한다. 저장소의 `observation_worker.py`를 `worker`에 전달하는 경우 `robot_eda`를 Python 경로에 추가할 필요가 없다.

[9차 HPO와 동결 기록](../../robot_eda/AIHUB_PHASE9_HPO.md) · [10차 실행 및 해시 검증](../../robot_eda/AIHUB_PHASE10_SIMULATION.md) · [ROS 2 실행 예시](../../ros2_ws/SUCTION_CELL.md)
