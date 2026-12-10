# AI Hub 로봇 관측과 ROS 2 흡착 셀 설계

현재 성능, 차단 조건과 확인 범위는 [STATUS.md](STATUS.md)를 따른다. 1~9차는 오프라인 실험, 10차는 시뮬레이션 시스템 통합, 11차는 동적 배치를 처리하는 셀의 확장이다. 장기 궤적 연구의 Phase 0a~0d 및 Track은 별도의 타당성 계획이다. 초기 상태표와 상세 설계는 [10차 직후 설계 기록](docs/research/pre_maintenance_design.md)에 보존한다.

## 현재 실행 경로

```mermaid
flowchart TD
    Sensors["Gazebo RGB-D·로봇 RGB·JointState"] --> Ingress["Jazzy Perception·시간 정합·TF2"]
    Ingress --> Geometry["미터 단위 기하 후보"]
    Ingress --> Worker["JSON Lines·임시 NPY"]
    Worker --> Runtime["동결 PyTorch 추론"]
    Runtime --> Product["상품 검출·마스크·흡착 후보·방향 축"]
    Runtime --> Robot["로봇 상태·관절·다음 관측점 변화량"]
    Product --> Ingress
    Robot --> Ingress
    Geometry --> Episode["Episode 상태 머신"]
    Ingress --> Episode
    Episode --> Motion["MoveIt FK·IK·충돌 검사·궤적 실행"]
    Episode --> Scene["Planning Scene·부착 물체·허용 충돌"]
    Episode --> Vacuum["흡착 토픽·Gazebo 접촉 플러그인"]
    Episode --> Journal["이벤트·수락된 궤적·rosbag2 기록"]
```

### 코드 경계

| 위치 | 책임 |
| --- | --- |
| `runtime/models` | 고정 체크포인트의 Layer와 `state_dict`를 정의한다. 학습 코드도 동일 정의를 사용한다. |
| `runtime/inference` | 상품 RGB-D와 로봇 RGB·선택 관절의 관측 API를 제공한다. 로봇 모델은 로봇 영상이 주어질 때 로드한다. |
| `runtime/preprocessing`, `runtime/geometry.py` | 기존 입력 변환, Heatmap 후처리, 원시 Depth 코드 역투영을 수행한다. |
| `runtime/artifacts.py`, `runtime/worker.py` | 기존 Manifest를 읽고 Worker의 표준입출력 요청을 처리한다. |
| `data` | 동일 ZIP 인덱스와 raw 멤버 이름으로 읽고 기존 Manifest에서 데이터셋 뷰를 선택한다. |
| `robot_eda` | 평가, 학습, HPO, 보고서 생성 및 과거 실습을 보존한다. 이전 이름의 런타임 심벌은 호환 import로 제공한다. |
| `ros2_ws/src/suction_sim` | 센서 입구, 시뮬레이션 기하, Worker 프로세스, 상태 머신, 제어 요청과 기록을 연결한다. |
| `ros2_ws/src/robot_preview`, `robot_learning_interfaces` | 기존 로봇 재생과 생성·검증 인터페이스를 유지한다. |

9차 확정 Manifest의 상품 윤곽 표시와 파지 상류 Mask는 서로 다른 모델 경로를 가진다. 상품명, ROI Heatmap, U-Net 영역, PointNet 축을 기존 작동점으로 실행한다. 로봇 경로는 6차 관측 모델과 카메라용 OOF 변화량 회귀, 측정 관절용 경로를 사용한다. 상품 관측과 로봇 상태 관측의 시간·공간 정합은 확인되지 않았으며 상품 정보를 로봇 변화량 입력에 사용하지 않는다. 실제 흡착 성공 확률은 `null`이다. 두 관측점의 변화량은 모델 출력이다. [9차 모델 선정 근거](robot_eda/AIHUB_PHASE9_HPO.md) · [6차 통합 추론](robot_eda/AIHUB_PHASE6.md)

### 아티팩트 경로와 실행 환경

- 관측 API는 명시적으로 전달한 Manifest를 읽는다. 기존 JSON 키와 경로 해석을 유지한다. 기존 9차 JSON과 그 안의 6차 JSON은 절대경로를 포함한다. 이전할 때는 같은 경로 아래 자산을 배치하거나 로컬 Manifest 사본의 참조를 변경한다. 체크포인트 본체와 원본 Manifest는 동결 자산이다.
- ROS Worker의 `manifest`, `worker`, `worker_python`, `worker_pythonpath`는 노드 파라미터다. PyTorch는 지정한 별도 Python에서 실행한다. 기존 `aihub_phase10_worker.py` 진입점과 `observation_worker.py` 모두 같은 프로토콜로 연결된다.
- Worker 요청은 한 줄 JSON이며 `rgb`, `depth`, 선택적인 `robot`의 NPY 경로와 `intrinsics`를 전달한다. Worker는 `ready`를 한 번 출력하고 요청마다 결과 또는 `error`를 한 줄로 돌려준다. 표준 오류는 로그용이다. ROS의 실행 중 요청은 하나이며, 다음 입력에는 최신 센서 상태를 사용한다.
- 검증·기록 출력은 명시적인 출력 디렉터리를 지정한다. 비교 스크립트는 `ROS_SETUP` 또는 기존 Jazzy 기본 위치를 사용한다. `/workspace` 경로는 기존 연구 CLI 기본값과 실행 예시에 유지한다.

### 센서, 좌표와 제어 계약

- RGB–Depth 55ms, CameraInfo 120ms, JointState 150ms, 관측 입력 유효기간 650ms를 사용한다. 측면 RGB 결합 시차는 150ms이며 Perception 결과 발행 시 700ms 별도 신선도 검사를 거친다. Episode가 실행에 쓰는 결과는 다시 650ms 검사를 받는다.
- 상품 광학 좌표에서 해당 RGB Timestamp의 TF를 조회해 `base_link`로 변환한다. Gazebo Depth는 미터이고 추론 Worker에 넘기는 사본은 밀리미터다. 측정 ROS 관절은 rad이며, AI Hub 관절값 물리 단위는 미확인이다.
- PointNet은 부호 미정인 방향 축을 반환한다. 관측 표면과 축의 정렬을 확인하고 접근 부호를 정한다. TCP의 로컬 +X가 접근축이다. 후순위 후보는 해당 표면 법선을 사용한다.
- Oracle 위치, 센서 기하 후보와 ML 후보는 각각 지정한 경로로 입력한다. 단계별 FK/IK, 위치 제한, 충돌·부착 검사와 Timeout을 거친 후 `FollowJointTrajectory`로 실행한다. Gazebo의 결합은 접촉·상대 자세 조건을 통과한 물체에 대해 동작하고 Lift 직후에는 일반 충돌 설정으로 복귀한다.
- Episode 이벤트는 `/cell/episode_events`, 수락한 궤적은 `/cell/issued_trajectory`에 기록한다. 흡착 명령·상태는 `/cell/suction/request`와 `/cell/suction/state`, 접촉은 `/cell/contact`다. `/cell/perception`, `/joint_states`, `/tf`, `/tf_static`, `/clock` 및 `/arm_controller/follow_joint_trajectory`를 유지한다. [전체 토픽과 실행 순서](ros2_ws/SUCTION_CELL.md)

### 동적 배치와 월드 Reset

- Gazebo 월드는 기존 Xacro를 SDFormat으로 변환한 기체를 초기 상태에 포함한다. `persistent_robot:=false`는 10차의 동적 Spawn 경로를 재현한다. 네이티브 전체 Reset 뒤 컨트롤러 복구 노드가 기존 등록 상태를 조회하고 누락된 작업만 수행한다. 초기 월드에 포함된 RGB-D와 로봇 Bridge, MoveIt 프로세스를 재사용한다.
- 기본 월드의 컵 접촉 시스템은 Harmonic 물리의 접촉 컴포넌트를 복구하고 동일한 Gazebo 및 ROS 토픽으로 제공한다. 네이티브 Reset에서 시간이 되감기면 작업 중인 후보를 폐기한다. 물체 결합은 기존과 같이 최신 접촉과 자세 검사를 통과해야 한다.
- `fixed`는 기존 재배치, `randomized`는 Episode 번호와 Seed가 지정된 배치, `current`는 센서로 관측한 배치다. `current` 시작 시 물체를 이동시키는 호출이 없다. Simulator 위치는 Oracle의 목표, 외부 시험 배치와 결과 검증에 사용한다.
- RGB-D 후보는 카메라 시야, 작업대 높이와 로봇 작업 영역에서 찾는다. Timestamp가 같은 Camera→World→Base 결과와 직접 Camera→Base 결과를 대조한다. 물체 높이·반경과 관측한 수평축을 추정하고, 컵 주변의 평탄 영역을 검사한다. 회전 대칭이거나 불확실한 윤곽에서 yaw는 비어 있다.
- `/cell/perception`의 기존 키를 유지하며 동적 실행에서 `dynamic`에 객체·기하 후보·ML 후보·TF 차이와 관측 처리시간을 추가한다. `ml`은 상품명 검출 상자, `ml_localization`은 동결 분할 Mask에서 모델이 제시한 점과 관측 3D 객체의 일치를 요구한다. 두 경로 모두 상품명 검출 임계값과 동결 모델을 그대로 사용하며 `ml_localization`은 이름을 비워 둔다. 10차와 동일한 흡착 계약 및 MoveIt 제어 경로를 사용한다. [11차 실행과 조작](ros2_ws/SUCTION_CELL.md)

## 장기 궤적 연구 방향

A는 확인된 실제 로봇 연속 기록, B는 검증한 플래너 생성 기록, C는 출처가 확인된 텔레오퍼레이션 시연이다. 목표 적응형 생성의 초기 적용 구간은 **Transfer**이며 다른 단계는 기존 기구학·플래너·제어기를 사용한다.

- **S · 생성 속도** — 보간 → Pilz PTP → OMPL과 보간 → 학습 후보 → 동일 fallback을 전체 요청과 보간 실패 부분집합에서 비교한다.
- **Q · 데이터 품질** — 정상과 강한 오염 데이터로 같은 후속 모델을 검증하는 양성 대조와 민감도 평가를 선행한다.
- **H · 사람 시연 스타일** — 시연 주체를 확인하고 훈련에 사용하지 않은 사람 시연으로 평가한다.

주 연구 질문은 Phase 0d 타당성 평가 이후 확정한다. 로컬 JPG와 JSON의 영상당 1~2개 관측은 연속 궤적 또는 실제 제어 Action의 근거로 사용하지 않는다. 10차 시뮬레이션의 수락 궤적과 기록은 시스템 통합 검증 범위에 속한다. [초기 설계와 A/B/C·S/Q/H 원문](docs/research/pre_maintenance_design.md)
