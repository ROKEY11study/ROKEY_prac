# 10차 흡착 Pick-and-Place 시뮬레이션

이 셀은 기존 6축 시각화 가정의 회전축과 링크 오프셋을 사용한다. AI Hub에 등장한 실제 로봇 모델명과 카메라 외부 보정은 확인 범위 밖이다. 셀에는 직육면체 대상, 원통형과 작은 직육면체 방해 객체, 두 작업 트레이, 상부 RGB-D 및 측면 RGB 카메라가 있다. 현재 Episode의 반복 대상은 직육면체 하나다.

## 데이터와 제어 흐름

```mermaid
flowchart TD
  G["Gazebo Harmonic / clock / 센서"] --> B["ros_gz_bridge"]
  B --> S["Jazzy 관측 노드 / 시각·프레임 검사"]
  S --> V["로컬 작업 프로세스 / 9차 동결 추론"]
  S --> C["Depth 역투영 / 기하 후보"]
  V --> T["후보 / TF2 / 단위 및 축 검증"]
  C --> T
  T --> M["MoveIt 2 / FK·IK·충돌 검사 / OMPL"]
  M --> A["FollowJointTrajectory / Gazebo ros2_control"]
  A --> G
  G --> D["접촉과 상대 자세 검사 / 결합 및 해제"]
  A --> R["rosbag2 / 수락된 궤적과 관측"]
  S --> R
  D --> R
```

| 경로 | 구현 |
|---|---|
| 영상 | `/product_camera/image_raw`, `/product_camera/depth/image_raw`, `/product_camera/camera_info`, `/robot_camera/image_raw` |
| 상태 | `/joint_states`, `/clock`, `/tf`, `/tf_static` |
| 추론 | `/cell/perception` JSON. Timestamp, 실제 관절 rad, 상품명·마스크·후보, AI Hub 단위의 시각 관절 추정, 행동 및 유효성 |
| 시각화 | `/cell/product_cloud`, `/cell/product_mask`, `/cell/suction_mask`, `/cell/candidates_markers`, `/cell/planning_markers`, `/cell/tcp_path_markers` |
| 실행과 기록 | `/arm_controller/follow_joint_trajectory`, `/cell/issued_trajectory`, `/cell/episode_events` |
| 흡착 | `/cell/contact`, `/cell/suction/target`, `/cell/suction/request`, `/cell/suction/state` |

RGB–Depth 55ms, CameraInfo 120ms, JointState 150ms 허용 범위와 입력 650ms 유효기간을 적용한다. ROS 2 Jazzy 노드는 TF2에서 해당 영상 시각의 변환을 조회하고, 추론은 기존 NGC Python 작업 프로세스에서 한 번 로드한 모델이 처리한다. 처리 큐는 진행 중 요청 하나와 최근 입력만 보유한다. 카메라 좌표는 Gazebo CameraInfo와 미터 Depth를 사용한다. 9차 API에 넣는 깊이는 밀리미터 사본이며, 제어용 위치에는 시뮬레이터의 미터 깊이와 TF를 사용한다. 측정 관절 rad는 그대로 기록하고, 단위 계약이 확인되지 않은 학습 모델의 로봇 입력에는 카메라 경로를 사용한다.

PointNet 축의 부호는 관측한 국소 표면과 맞추고 접근 방향과 일치하는지 검사한다. API가 첫 후보에 제공하는 학습 축을 사용하며, 후순위 후보의 방향은 현 관측 표면에서 다시 계산한다. 흡착컵의 TCP 축은 로컬 +X이다. 표면 접근축과 수평 참조 방향으로 회전을 정하고 MoveIt이 IK와 충돌을 검증한다. Oracle은 평가 대상의 시뮬레이터 위치를 사용한다. 기하 조건은 센서의 평면 후보만 사용하고 ML 조건은 동결 모델의 검출과 후보를 요구한다.

물체는 Gazebo 물리 계층에서만 결합한다. 플러그인은 ON 명령 이후 접촉한 컵과 지정 물체의 충돌 ID 또는 스코프 이름을 확인하고, 컵 접근각·거리·높이 조건을 통과하면 fixed joint를 생성한다. OFF 명령은 해당 joint를 제거한다. 작업 시작 전 공중 ON 명령이 결합을 생성하지 않는지도 검사한다. 물체 위치 재설정 서비스는 Episode 경계에서만 사용한다. 진공 압력·누출·재질은 모델링하지 않았다.

MoveIt 계획에는 테이블, 트레이 테두리, 고정 방해 물체와 감지 위치의 대상 근사 충돌체가 있다. 컵과 대상, Lift 직전의 부착 물체와 테이블을 해당 접촉 단계에서 개별 허용한다. 나머지 검사와 Gazebo 물리는 그 단계에도 적용한다. 센서 전체 장면을 갱신하는 Octomap과 전 링크 접촉 전수 계측은 미구성이다.

기록에서 관측은 센서 시각과 JointState, 실행은 Action 서버가 수락한 궤적과 흡착 명령, Outcome은 결합·들림·배치 여부 및 실패 이유로 남는다. 후보 생성에서 중단되면 Approach는 발행되지 않는다. 초기 Home 명령과 실제 상품을 옮기는 궤적을 이벤트 이름으로 구분할 수 있다. 학습 모델의 다음 관절 및 변화량은 기록용 추론 출력이다.

## 실행 순서

Ubuntu 24.04·ROS 2 Jazzy에서 ROS 기본 환경, `ros_gz_sim`, `ros_gz_bridge`, `gz_ros2_control`, 두 컨트롤러, MoveIt move_group·OMPL·KDL, RViz2, rosbag2 MCAP, xacro와 colcon을 준비한다. Gazebo Harmonic은 Jazzy의 vendor 패키지로 설치한다. [Gazebo와 ROS 설치](https://gazebosim.org/docs/harmonic/ros_installation/) · [Jazzy gz_ros2_control](https://control.ros.org/jazzy/doc/gz_ros2_control/doc/index.html)

저장소 루트에서 아래 환경을 설정한다. Launch, 관측 노드와 실험 명령은 각각의 셸에서 같은 도메인과 새 출력 디렉터리 설정으로 실행한다.

```bash
source /opt/ros/jazzy/setup.bash
export ROS_DOMAIN_ID=73 GZ_PARTITION=rokey_phase10_cell
export ROS_AUTOMATIC_DISCOVERY_RANGE=LOCALHOST
out=$(mktemp -d /workspace/results/aihub_vision/suction_repro.XXXXXX)
colcon --log-base "$out/build_logs" build --base-paths lee_seungjun/ros2_ws/src \
  --packages-select suction_sim --build-base "$out/build" --install-base "$out/install"
source "$out/install/setup.bash"
ros2 launch suction_sim cell.launch.py seed:=410 egl:=true
```

```bash
model_dir="$PWD/lee_seungjun"
ros2 run suction_sim perception_node --ros-args -p use_sim_time:=true -p enable_ml:=true \
  -p manifest:=/workspace/results/aihub_vision/suction_phase9/phase9_final_manifest.json \
  -p worker:="$model_dir/observation_worker.py" \
  -p worker_python:=/usr/bin/python \
  -p worker_pythonpath:=/workspace/results/aihub_vision/study/runtime
```

센서가 발행되고 팔 컨트롤러가 active가 된 뒤 별도 셸에서 스모크 테스트를 실행한다. 체크포인트 없이 Oracle과 기하 조건만 확인하려면 `enable_ml:=false`로 관측 노드를 실행하고 `episode oracle`, `episode geometry`를 개별 호출한다. 아래 비교 스크립트는 ML 조건도 실행한다.

```bash
ros2 run suction_sim smoke "$out/smoke"
lee_seungjun/ros2_ws/tools/run_suction_comparison.sh "$out/install" "$out/comparison_new" 3
python3 lee_seungjun/ros2_ws/tools/export_suction_evidence.py "$out/comparison_new"
```

별도 DDS 도메인에서 제어기 없이 기록을 재생할 수 있다. 기록기가 Episode 발행자를 늦게 발견하면 시작 구간이 빠질 수 있다. 궤적 기록 개수와 Episode의 수락 로그를 대조한다.

```bash
ROS_DOMAIN_ID=74 ros2 bag play "$out/comparison_new/bag" --clock 30 \
  --topics /cell/issued_trajectory /joint_states /product_camera/image_raw /cell/episode_events
```

[10차 실행 결과](../robot_eda/AIHUB_PHASE10_SIMULATION.md)
