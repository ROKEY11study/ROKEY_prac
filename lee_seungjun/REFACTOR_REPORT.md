# 10차 종료 후 리팩토링 결과

기준 `d1f2433`의 동결 모델과 10차 실행을 재현하면서 실제 추론, 데이터 접근, 시뮬레이션 조정과 과거 실험의 책임을 분리했다. 작업은 `codex/post-phase10-refactor`에서 수행했다. [전수 감사](REFACTOR_AUDIT.md) · [파일별 목록](FILE_INVENTORY.csv)

## 변경 전후 실행 구조

| 경로 | 변경 전 | 변경 후 |
| --- | --- | --- |
| 로봇 및 상품 관측 | Worker → 8차 관측 → 6차 추론 및 학습·평가 모듈 | Worker → `runtime.inference` → `runtime.models`와 전처리 |
| Dataset | 연구 진입점 안에 Dataset과 ZIP 읽기, 여러 검사 모듈에 ZIP 설정 반복 | `data.datasets`와 `data.zip_members`. 이전 import는 같은 구현을 참조 |
| Episode | `Cell` 내부에 상태 전이·제어·충돌·흡착·기록 | 상태 전이는 `episode.py`, 제어는 `motion.py`, 충돌은 `planning_scene.py`, 흡착은 `suction.py`, 기록은 `journal.py` |
| Perception | 노드에 입력 검사·후보·프로세스 처리 결합 | 노드는 ROS 메시지와 TF를 조정. `observation.py`, `candidates.py`, `worker.py`를 독립 검사 |
| 문서 | 초기 상태와 연구 일지가 현행 규칙·설계에 누적 | 개발 규칙, 현재 시스템 설계, 상태표, 실행 안내 및 역사 문서로 분리 |

가중치 키와 Layer 정의, Manifest 키·작동점, 출력 JSON 및 CLI 계약을 유지했다. 모델 구조 정의는 학습 코드와 한 벌을 사용한다. 이전 모듈 이름과 Worker 시작 명령도 새 구현에 연결된다. 원본 Git 추적 연구 증거, Notebook·CSV·이미지와 기존 보고서 수치는 바꾸지 않았다. [모델·경로 호환성](docs/architecture/runtime_migration.md) · [의존 관계와 데이터 흐름](DESIGN.md)

### 적용한 범위와 선택 근거

- 9차에서 사용하는 상품 윤곽 표시와 파지 상류 Mask 경로는 따로 유지했다. 원시 Depth 코드와 ROS 미터 기하의 범위·역투영 규칙이 달라 두 구현을 유지했다.
- 기존 모델 설정과 임곗값으로 관측을 재현하기 위해 실험 단계의 Dataset·보고 코드만 호출 사슬에서 제거했다. HPO와 모델 선정, 최종 내보내기 스크립트는 연구 재현용으로 보존했다.
- ROS의 `worker`, `worker_python`, `manifest`, `worker_pythonpath`와 새 Worker 진입점을 문서화했다. 경로는 기존 Manifest에서 해석하며 비교 스크립트의 ROS 설정 경로는 `ROS_SETUP`으로 지정 가능하다.
- 후보가 비었을 때의 종료와 수락된 경로 명령의 기록 순서를 그대로 유지했다. IPC 차단 시간과 JSON 오류의 계약을 변경하면 실제 장애 시 결과가 달라질 수 있어, 이번 작업은 기존 handshake·EOF·파싱·종료 동작의 이동으로 제한했다.
- Gazebo World, 로봇 기구학, C++17 접촉 구현, ROS 2 패키지 경계와 제어 설정을 보존했다. 고정 셀의 Python 상수만 공유했다. SDF와 MoveIt 충돌체가 표현하는 물리·계획 공간의 차이는 그대로 유지했다.

## 검증 결과

| 검사 | 실측 결과 |
| --- | --- |
| CPU 단위 및 계약 테스트 | 21/21 통과. 최종 실행 6.38초. ZIP 접근, 센서 경계, 좌표·축, Heatmap·마스크, Manifest·모델 호환, Worker 프로토콜 포함 |
| 실제 9차 모델 출력 | 6/6 일치. AI Hub RGB-D·카메라 관측, 측정·부분 관절, 기존 Gazebo 무검출, 기존 RGB에 유효하지 않은 Depth를 준 경우, 잘못된 관절 입력을 비교 |
| 현재·과거 CLI | 6/6 도움말 경로 기동 확인. 학습이나 평가 서브커맨드는 실행하지 않음 |
| 동결 파일 | 변경 전후 31/31 SHA-256 일치. 9차 주 목록 12개와 추가 리소스 19개 |
| ROS 2 빌드 | `robot_learning_interfaces`, `robot_preview`, `suction_sim` 3/3 빌드. 새 빌드 10.8초 |
| 센서 및 TF | 7/7 입력 계약이 이전과 같은 JSON. 컨트롤러 활성화 후 기존 스모크 통과 |
| Gazebo Oracle / 기하 후보 | 각각 1/1 배치. 조건별 IK 8회, 수락 궤적 10개, 결합·들림·배치 및 단계 순서 일치 |
| Gazebo ML 후보 | `product_detection_missing`으로 종료. 후보 0개, IK 0회, Home 1개, 흡착 및 이송 없음. 기존 실패 경로를 재현 |
| rosbag2 읽기 및 관절 재생 | MCAP 프레임을 읽고 별도 DDS 도메인에서 JointState를 수신 |
| rosbag2 완전성 | **실패.** 이번 21개 수락 궤적 중 19개, 71개 Episode 이벤트 중 64개 기록 |

동일 로컬 가중치와 입력을 사용했다. 기본 병렬 설정에서 기존 모델을 두 번 실행했을 때 Random Forest 누적 순서로 변화량 및 다음 관절 출력의 최대 차이가 `1.4211e-14`였다. 비교 프로그램에서만 joblib 순서를 고정하고 시간 필드 `elapsed_ms` 및 `latency_ms`를 제외하니 기존 실행 두 번과 리팩토링 후 실행의 JSON 내용이 정확히 일치했다. 허용오차를 추가하지 않았고 생산 설정도 변경하지 않았다. Gazebo에서는 상태 전이, 정지 사유와 제어 결과를 비교했다. 실제 실행 시간과 물리적 정착 좌표는 실행마다 달라지므로 바이트 단위 동일성 검사의 대상에서 제외했다.

첫 스모크는 컨트롤러가 올라오는 시점에 실행해 TCP TF 미수신과 팔 컨트롤러 `unconfigured`로 실패했다. 동일 셀에서 컨트롤러 활성화 후 통과했고, 비교 Episode는 조건별 한 번만 실행했다. 새 가방에서는 recorder가 첫 Episode 시작 뒤 발행자를 발견했다. 10차 기존 가방에도 당시 Oracle·기하 수락 궤적 60개 중 59개만 기록되어 있었다. 현재 스크립트의 가방 완전성 검사는 엄격하게 유지하며, 이는 후속 수집을 시작하기 전 별도 검증할 항목이다. [기존 Gazebo 실측](robot_eda/AIHUB_PHASE10_SIMULATION.md)

## 재현 명령

저장소 루트에서 다음 명령으로 단위 검사와 빌드를 실행한다. 새 출력 경로를 사용한다.

```bash
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 python -m pytest -q lee_seungjun/tests/unit

source /opt/ros/jazzy/setup.bash
out=$(mktemp -d)
colcon --log-base "$out/log" build --base-paths lee_seungjun/ros2_ws/src \
  --build-base "$out/build" --install-base "$out/install"
source "$out/install/setup.bash"
```

동결 모델 비교에는 기존 10차 ML 가방과 원본 ZIP, 모델 저장 경로가 필요하다. 아래 명령은 기존 기록에서 입력 한 세트를 읽고 `d1f2433`과 현재 소스로 각각 추론한다. `out`은 위에서 만든 새 디렉터리다.

```bash
results=/workspace/results/aihub_vision
manifest="$results/suction_phase9/phase9_final_manifest.json"
project="$PWD/lee_seungjun"
git worktree add --detach "$out/baseline" d1f2433
/usr/bin/python3 "$project/tests/regression/capture_bag.py" \
  "$results/suction_phase10/comparison/ml_bag" "$out/bag_input.npz"

PYTHONPATH="$results/study/runtime:$out/baseline/lee_seungjun/robot_eda" \
  /usr/bin/python "$project/tests/regression/model_outputs.py" \
  "$manifest" /workspace/datasets/aihub "$out/bag_input.npz" "$out/before.json"

PYTHONPATH="$results/study/runtime:$project/robot_eda" \
  /usr/bin/python "$project/tests/regression/model_outputs.py" \
  "$manifest" /workspace/datasets/aihub "$out/bag_input.npz" "$out/after.json" \
  --compare "$out/before.json"
```

ROS 실행과 Worker 연결은 [흡착 셀 실행 명령](ros2_ws/SUCTION_CELL.md)을 따른다. 센서 독립 검사 및 1회 비교를 다음처럼 실행한다. 독립 센서 검사는 별도 DDS 도메인으로 구동한다. `episodes`는 ML Worker를 포함한 셀과 같은 ROS 도메인에서 실행한다.

```bash
ROS_DOMAIN_ID=134 ROS_AUTOMATIC_DISCOVERY_RANGE=LOCALHOST \
  /usr/bin/python3 lee_seungjun/ros2_ws/tools/check_suction_inputs.py "$out/sensor_contract.json"
ros2 run suction_sim smoke "$out/smoke"
bash lee_seungjun/ros2_ws/tools/run_suction_comparison.sh "$out/install" "$out/episodes" 1
/usr/bin/python3 lee_seungjun/tests/integration/check_suction_regression.py "$out/episodes" \
  /workspace/results/aihub_vision/suction_phase10/comparison
```

이번 실행 로그와 비교용 자산은 로컬 `/tmp/rokey-refactor-d1f2433`, 실제 ROS 관측과 MCAP은 그 안의 `ros_regression`에 있다. 원본과 체크포인트, 신규 MCAP, 배열, 빌드 산출물은 Git 밖에 있다.

## 남은 항목

- Bag discovery 전에 발행한 이벤트와 궤적 누락을 막는 대기 계약, 장애 시 Worker 읽기 Timeout 및 Gazebo world reset의 정리 동작은 별도 검증 항목이다.
- `robot_preview`는 빌드했다. 기존 미리보기 전체 실행 및 휴면 연구 모델 전수 재평가는 이번에 실행하지 않았다.
- 기존 10차에서 확인하지 못한 유효 ML 후보의 실물·시뮬레이션 흡착 실행, 신규 환경 일반화 및 11차 연구는 미실행이다. 학습과 HPO·데이터 다운로드도 실행하지 않았다.

## 작업 트리

기준 635개에서 변경 검토 대상이 680개로 늘었다. 기존 파일 32개 수정, 신규 45개이며 삭제된 추적 파일은 0개다. 디렉터리는 53개에서 66개가 됐다. 파일 수는 동작 검증 기준에 사용하지 않았다. 로컬 작업 브랜치의 변경사항은 커밋하지 않은 상태로 남겼다.

<details>
<summary>변경 파일 77개</summary>

- [README.md](../README.md)
- [lee_seungjun/.gitignore](.gitignore)
- [lee_seungjun/AGENTS.md](AGENTS.md)
- [lee_seungjun/DESIGN.md](DESIGN.md)
- [lee_seungjun/FILE_INVENTORY.csv](FILE_INVENTORY.csv)
- [lee_seungjun/README.md](README.md)
- [lee_seungjun/REFACTOR_AUDIT.md](REFACTOR_AUDIT.md)
- [lee_seungjun/REFACTOR_REPORT.md](REFACTOR_REPORT.md)
- [lee_seungjun/STATUS.md](STATUS.md)
- [lee_seungjun/data/__init__.py](data/__init__.py)
- [lee_seungjun/data/datasets.py](data/datasets.py)
- [lee_seungjun/data/zip_members.py](data/zip_members.py)
- [lee_seungjun/docs/architecture/runtime_migration.md](docs/architecture/runtime_migration.md)
- [lee_seungjun/docs/research/pre_maintenance_agents.md](docs/research/pre_maintenance_agents.md)
- [lee_seungjun/docs/research/pre_maintenance_design.md](docs/research/pre_maintenance_design.md)
- [lee_seungjun/observation_worker.py](observation_worker.py)
- [lee_seungjun/robot_eda/_runtime_compat.py](robot_eda/_runtime_compat.py)
- [lee_seungjun/robot_eda/aihub_cnn_finetune.py](robot_eda/aihub_cnn_finetune.py)
- [lee_seungjun/robot_eda/aihub_integrated_inference.py](robot_eda/aihub_integrated_inference.py)
- [lee_seungjun/robot_eda/aihub_mask_features.py](robot_eda/aihub_mask_features.py)
- [lee_seungjun/robot_eda/aihub_phase10_worker.py](robot_eda/aihub_phase10_worker.py)
- [lee_seungjun/robot_eda/aihub_phase6_inference.py](robot_eda/aihub_phase6_inference.py)
- [lee_seungjun/robot_eda/aihub_state_pairs.py](robot_eda/aihub_state_pairs.py)
- [lee_seungjun/robot_eda/aihub_suction_affordance.py](robot_eda/aihub_suction_affordance.py)
- [lee_seungjun/robot_eda/aihub_suction_data.py](robot_eda/aihub_suction_data.py)
- [lee_seungjun/robot_eda/aihub_suction_depth_audit.py](robot_eda/aihub_suction_depth_audit.py)
- [lee_seungjun/robot_eda/aihub_suction_fingerprints.py](robot_eda/aihub_suction_fingerprints.py)
- [lee_seungjun/robot_eda/aihub_suction_manifest.py](robot_eda/aihub_suction_manifest.py)
- [lee_seungjun/robot_eda/aihub_suction_mask_fusion.py](robot_eda/aihub_suction_mask_fusion.py)
- [lee_seungjun/robot_eda/aihub_suction_phase8_axis.py](robot_eda/aihub_suction_phase8_axis.py)
- [lee_seungjun/robot_eda/aihub_suction_phase8_grasp.py](robot_eda/aihub_suction_phase8_grasp.py)
- [lee_seungjun/robot_eda/aihub_suction_phase8_inference.py](robot_eda/aihub_suction_phase8_inference.py)
- [lee_seungjun/robot_eda/aihub_suction_phase8_product_selection.py](robot_eda/aihub_suction_phase8_product_selection.py)
- [lee_seungjun/robot_eda/aihub_suction_phase8_roi.py](robot_eda/aihub_suction_phase8_roi.py)
- [lee_seungjun/robot_eda/aihub_suction_pointnet.py](robot_eda/aihub_suction_pointnet.py)
- [lee_seungjun/robot_eda/aihub_suction_preview.py](robot_eda/aihub_suction_preview.py)
- [lee_seungjun/robot_eda/aihub_suction_rgbd_pilot.py](robot_eda/aihub_suction_rgbd_pilot.py)
- [lee_seungjun/robot_eda/aihub_suction_surface.py](robot_eda/aihub_suction_surface.py)
- [lee_seungjun/robot_eda/aihub_vision_behavior.py](robot_eda/aihub_vision_behavior.py)
- [lee_seungjun/robot_eda/aihub_vision_features.py](robot_eda/aihub_vision_features.py)
- [lee_seungjun/ros2_ws/SUCTION_CELL.md](ros2_ws/SUCTION_CELL.md)
- [lee_seungjun/ros2_ws/src/suction_sim/package.xml](ros2_ws/src/suction_sim/package.xml)
- [lee_seungjun/ros2_ws/src/suction_sim/suction_sim/candidates.py](ros2_ws/src/suction_sim/suction_sim/candidates.py)
- [lee_seungjun/ros2_ws/src/suction_sim/suction_sim/cell_contract.py](ros2_ws/src/suction_sim/suction_sim/cell_contract.py)
- [lee_seungjun/ros2_ws/src/suction_sim/suction_sim/episode.py](ros2_ws/src/suction_sim/suction_sim/episode.py)
- [lee_seungjun/ros2_ws/src/suction_sim/suction_sim/journal.py](ros2_ws/src/suction_sim/suction_sim/journal.py)
- [lee_seungjun/ros2_ws/src/suction_sim/suction_sim/motion.py](ros2_ws/src/suction_sim/suction_sim/motion.py)
- [lee_seungjun/ros2_ws/src/suction_sim/suction_sim/observation.py](ros2_ws/src/suction_sim/suction_sim/observation.py)
- [lee_seungjun/ros2_ws/src/suction_sim/suction_sim/perception.py](ros2_ws/src/suction_sim/suction_sim/perception.py)
- [lee_seungjun/ros2_ws/src/suction_sim/suction_sim/planning_scene.py](ros2_ws/src/suction_sim/suction_sim/planning_scene.py)
- [lee_seungjun/ros2_ws/src/suction_sim/suction_sim/suction.py](ros2_ws/src/suction_sim/suction_sim/suction.py)
- [lee_seungjun/ros2_ws/src/suction_sim/suction_sim/worker.py](ros2_ws/src/suction_sim/suction_sim/worker.py)
- [lee_seungjun/ros2_ws/tools/run_suction_comparison.sh](ros2_ws/tools/run_suction_comparison.sh)
- [lee_seungjun/runtime/__init__.py](runtime/__init__.py)
- [lee_seungjun/runtime/artifacts.py](runtime/artifacts.py)
- [lee_seungjun/runtime/contracts.py](runtime/contracts.py)
- [lee_seungjun/runtime/geometry.py](runtime/geometry.py)
- [lee_seungjun/runtime/inference/__init__.py](runtime/inference/__init__.py)
- [lee_seungjun/runtime/inference/product.py](runtime/inference/product.py)
- [lee_seungjun/runtime/inference/robot.py](runtime/inference/robot.py)
- [lee_seungjun/runtime/models/__init__.py](runtime/models/__init__.py)
- [lee_seungjun/runtime/models/product.py](runtime/models/product.py)
- [lee_seungjun/runtime/models/robot.py](runtime/models/robot.py)
- [lee_seungjun/runtime/preprocessing/__init__.py](runtime/preprocessing/__init__.py)
- [lee_seungjun/runtime/preprocessing/product.py](runtime/preprocessing/product.py)
- [lee_seungjun/runtime/preprocessing/robot.py](runtime/preprocessing/robot.py)
- [lee_seungjun/runtime/worker.py](runtime/worker.py)
- [lee_seungjun/tests/conftest.py](tests/conftest.py)
- [lee_seungjun/tests/integration/check_suction_regression.py](tests/integration/check_suction_regression.py)
- [lee_seungjun/tests/regression/capture_bag.py](tests/regression/capture_bag.py)
- [lee_seungjun/tests/regression/model_outputs.py](tests/regression/model_outputs.py)
- [lee_seungjun/tests/unit/test_archive.py](tests/unit/test_archive.py)
- [lee_seungjun/tests/unit/test_geometry.py](tests/unit/test_geometry.py)
- [lee_seungjun/tests/unit/test_model_contracts.py](tests/unit/test_model_contracts.py)
- [lee_seungjun/tests/unit/test_observation.py](tests/unit/test_observation.py)
- [lee_seungjun/tests/unit/test_worker_protocol.py](tests/unit/test_worker_protocol.py)
- [lee_seungjun/tools/audit_repository.py](tools/audit_repository.py)

</details>
