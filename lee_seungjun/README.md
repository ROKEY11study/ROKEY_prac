# RGB-D 로봇 관측과 흡착 Pick-and-Place

AI Hub 로봇 상태 추정, 상품 및 흡착 후보 추론과 ROS 2 Jazzy·Gazebo Harmonic 시뮬레이션을 재현하는 작업 공간이다. 10차의 Oracle과 RGB-D 기하 기반 조건은 각 3회 배치를 완료했다. 동결 ML 조건은 상품을 검출하지 못해 세 Episode 모두 관측 단계에서 종료했다. [현재 상태 및 한계](STATUS.md) · [10차 실측](robot_eda/AIHUB_PHASE10_SIMULATION.md)

| 경로 | 진입점 |
| --- | --- |
| `runtime/` | 동결 PyTorch 모델과 관측 API |
| `data/` | 원본 ZIP과 기존 Manifest를 읽는 데이터 모듈 |
| `robot_eda/` | EDA, 오프라인 실험 코드와 실행 기록 |
| `ros2_ws/` | 시뮬레이션, ROS 2 노드와 기록 도구 |
| `tests/` | CPU 단위 및 계약 검사, 실제 모델·ROS 회귀 검증 |

[시스템·데이터 계약](DESIGN.md) · [코드 이전 및 호환성](docs/architecture/runtime_migration.md) · [파일 감사](REFACTOR_AUDIT.md)

## 로컬 환경과 모델

- ROS 2는 Ubuntu 24.04에서 Jazzy와 Harmonic, MoveIt 2, colcon 및 관련 컨트롤러를 사용한다. 기존 Vast.ai 환경은 EGL 헤드리스 렌더링으로 확인했다. [설치 및 Gazebo 실행](ros2_ws/SUCTION_CELL.md)
- 모델 추론은 기존 NVIDIA PyTorch 환경에서 동작하고, ROS 시스템 Python과 별도 프로세스로 연결한다. Gazebo의 Oracle과 기하 조건은 모델 체크포인트 없이 실행할 수 있다.
- ML 조건에서는 로컬 9차 Manifest 및 모든 참조 자산이 필요하다. 전과 동일한 환경에서는 `/workspace/results/aihub_vision/suction_phase9/phase9_final_manifest.json`을 사용한다. 원본 ZIP이나 카메라 입력, 체크포인트, 대형 파일 및 rosbag2 기록은 로컬 자산이다. [동결 모델과 복원 절차](docs/architecture/runtime_migration.md)

## 오프라인 관측

`lee_seungjun` 디렉터리에서 기존 NGC Python으로 실행한다. `product_depth_mm.npy`는 기존 API가 사용하는 2차원 Depth 입력이고 사진과 내참수는 같은 관측에서 얻는다.

```python
import json
from pathlib import Path

import numpy as np
from PIL import Image
from runtime.inference.product import Observations

model = Observations(Path("/workspace/results/aihub_vision/suction_phase9/phase9_final_manifest.json"))
rgb = np.asarray(Image.open("product_rgb.png").convert("RGB"))
depth = np.load("product_depth_mm.npy", allow_pickle=False)
# camera_intrinsics.json에는 이 관측의 fx, fy, cx, cy가 들어 있다.
intrinsics = json.loads(Path("camera_intrinsics.json").read_text())
result = model.predict(rgb, depth, intrinsics, robot_image=Path("robot_rgb.png"))
```

기존 AI Hub 실습 명령과 파일별 도구는 [robot_eda/README.md](robot_eda/README.md)에 있다.

## ROS 2 빌드 및 테스트

11차 동적 셀은 `./tools/setup_ros2.sh`, `./tools/run_gazebo.sh`, `./tools/run_gazebo_gui.sh`로 실행할 수 있다. GUI에서 물체를 배치한 뒤 `./tools/run_episode.sh geometry results/current-01 --mode current`를 실행한다. 경로는 `lee_seungjun/ros2_ws` 기준이다. [동적 셀 설치·실행 및 서비스](ros2_ws/SUCTION_CELL.md)

10차 구성의 개별 환경을 재현할 때는 저장소 루트에서 다음 명령을 실행한다. 출력 경로는 기존 실행과 다른 새 위치를 사용한다.

```bash
source /opt/ros/jazzy/setup.bash
out=$(mktemp -d)
colcon --log-base "$out/log" build --base-paths lee_seungjun/ros2_ws/src \
  --build-base "$out/build" --install-base "$out/install"
source "$out/install/setup.bash"
export ROS_DOMAIN_ID=73 GZ_PARTITION=rokey_phase10_cell
export ROS_AUTOMATIC_DISCOVERY_RANGE=LOCALHOST
ros2 launch suction_sim cell.launch.py seed:=410 egl:=true persistent_robot:=false
```

CPU 단위 및 계약 검사는 저장소 루트에서 `python -m pytest -q lee_seungjun/tests/unit`으로 실행한다. 실제 모델이나 ROS 노드가 필요한 검사는 [재현 명령과 실측 결과](REFACTOR_REPORT.md)를 따른다.

## 연구 재현 및 데이터 출처

[기존 이미지·관절 검증](robot_eda/AIHUB_VISION_REPORT.md) · [4차](robot_eda/AIHUB_PHASE4.md) · [5차](robot_eda/AIHUB_PHASE5.md) · [6차](robot_eda/AIHUB_PHASE6.md) · [7차](robot_eda/AIHUB_SUCTION_PHASE7.md) · [8차](robot_eda/AIHUB_PHASE8.md) · [9차](robot_eda/AIHUB_PHASE9_HPO.md) · [10차](robot_eda/AIHUB_PHASE10_SIMULATION.md) · [1~10차 전체 비교](robot_eda/AIHUB_PHASE1_10_COMPARISON.md)

데이터 출처는 AI Hub **로봇 행동 데이터(소형 객체 파지)**다. 원본 접근·이용 범위와 공유 조건은 제공처의 데이터셋 명세와 이용정책을 확인한다. [AI Hub 데이터셋 71713](https://aihub.or.kr/aihubdata/data/view.do?dataSetSn=71713) · [이용정책](https://aihub.or.kr/intrcn/guid/usagepolicy.do)
