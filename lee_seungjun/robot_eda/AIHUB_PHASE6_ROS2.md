# ROS 2 Jazzy 추론 인터페이스 설계

Phase 6 Python API는 ROS가 설치되지 않은 NVIDIA NGC 환경에서 실행한다. ROS 2 어댑터는 별도 Jazzy 프로세스에서 실행하며, 기존 Python API와 로컬 IPC나 라이브러리 호출로 연결할 수 있다. 이번 단계에서는 메시지 구조와 데이터 경로를 설계했다.

| 방향 | 토픽 | 메시지와 처리 |
|---|---|---|
| 입력 | `/camera/image_raw` | `sensor_msgs/Image`, `rgb8` 또는 명시적 RGB 변환. 이미지 헤더가 결과의 기준 시각이다. |
| 입력 | `/joint_states` | `sensor_msgs/JointState`, `name`을 기준으로 모델의 j1…j6 순서에 매핑. 관측의 실시간 단위와 학습 단위 변환을 확인한다. |
| 출력 | `/robot_perception/mask` | `sensor_msgs/Image`의 `mono8`, 카메라 헤더 사용. 모델의 정규화된 80×80 마스크를 원본 프레임 좌표로 복원할 때 nearest-neighbor 적용. |
| 출력 | `/robot_perception/estimated_joint_states` | 단위 검증 뒤에만 `JointState`. 그전에는 아래 추론 메시지에 데이터셋 단위 값과 메타데이터를 보존. |
| 출력 | `/robot_perception/behavior`, `/robot_perception/failure_score` | 표준 분류 메시지 또는 `RobotInference`. 현재 동작의 실패와 이후 관측점 실패에 별도 필드 적용. |
| 출력 | `/robot_prediction/joint_delta`, `/robot_prediction/confidence` | `RobotInference`의 관절 변화량·신뢰구간 필드. 현재 입력 프레임의 시각과 지평 의미를 보존. |

`RobotInference`의 제안 필드는 `Header header`, `string[] joint_names`, `bool[6] joint_observed`, `float32[6] pose`, `float32[6] pose_lower`, `float32[6] pose_upper`, `float32[6] endpoint_delta`, `string sensor_route`, `string joint_unit`, `string horizon_semantics`, `string[] behavior_labels`, `float32[] behavior_probabilities`, `float32 current_failure_score`, `float32 future_failure_score`, `bool future_calibrated`, `float32 latency_ms`다. Bounding Box와 마스크는 동일 헤더를 가진 별도 토픽으로 내보낼 수 있다.

영상과 관절의 헤더 시각을 근접 매칭한다. 허용 시차, 신뢰할 수 있는 timestamp 도메인 및 관절 매핑은 대상 장비에서 검증한다. 매칭이 없거나 6축 중 일부가 빠지면 카메라 모드로 전환하고 `joint_observed`를 전달한다. 이번 Python 구현은 일부 측정값을 출력 메타데이터에 보존하며, 모델 입력에는 검증된 전체 카메라 경로를 사용한다. 실제 0은 유효한 관측으로 처리한다.

입력 QoS는 대상 카메라와 맞춘 Sensor Data QoS 후보이며, 처리 큐는 최근 프레임 하나를 사용해 지연 누적을 피한다. 결과 QoS는 소비자와 호환되는 depth 1을 우선 검토한다. 메시지 별 시각 동기화 및 지연 지표는 모델 로딩 후 실제 노드에서 검증해야 한다. 이 설계에는 제어 토픽이나 Action 서버가 없다. [ROS 2 Jazzy JointState](https://docs.ros.org/en/jazzy/p/sensor_msgs/msg/JointState.html)
