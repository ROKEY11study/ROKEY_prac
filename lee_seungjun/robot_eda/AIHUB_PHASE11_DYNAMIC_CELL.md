# 11차 동적 Gazebo 흡착 셀

## 연구 질문과 범위

10차에 검증한 고정 셀에서 물체를 임의 위치와 방향으로 옮긴 뒤 새 RGB-D 관측만으로 파지할 수 있는지 평가했다. Ubuntu 24.04.4, ROS 2 Jazzy, Gazebo Harmonic과 기존 MoveIt 2 및 ros2_control을 사용했다. 런타임과 데이터의 기준은 10차 후 유지보수 커밋 `d389224`와 동일한 9차 모델 Manifest다. 모델 및 의존 리소스는 기존 SHA-256 원장과 대조했다. [10차 실측](AIHUB_PHASE10_SIMULATION.md) · [시스템 계약](../DESIGN.md)

## 구현 및 재현

- 기본 Launch는 기존 Xacro를 SDFormat으로 변환해 로봇을 월드의 초기 상태에 포함한다. Gazebo 전체 Reset에서 컨트롤러 상태를 조회해 필요한 등록·구성과 활성화만 수행한다. MoveIt와 Bridge의 기존 프로세스를 사용한다. `persistent_robot:=false`는 10차 동적 Spawn 경로를 재현한다.
- 초기 시험에서는 Reset 후 RGB-D와 관절은 돌아왔으나 기존 Harmonic 접촉 센서의 등록이 복구되지 않았다. 기본 월드는 기존 컵의 물리 접촉 컴포넌트를 다시 등록하고 같은 진단 토픽을 발행한다. 반복 Reset에서 이전 흡착 조인트 ID가 다시 배정되는 경우도 확인했고, 이미 사용한 ID를 회피하도록 수정했다. Reset으로 시간이 되감기면 후보·TF 캐시와 진행 중 Episode를 폐기한다. [Gazebo Harmonic Reset](https://gazebosim.org/api/sim/8/reset_simulation.html) · [Harmonic Contact 구현](https://github.com/gazebosim/gz-sim/blob/gz-sim8/src/systems/contact/Contact.cc) · [Harmonic Physics 구현](https://github.com/gazebosim/gz-sim/blob/gz-sim8/src/systems/physics/Physics.cc)
- `fixed`는 공급 트레이로 `sample_a`를 되돌린다. `randomized`는 시드와 Episode 번호로 3개 초기 배치를 생성한다. `current`는 물체를 이동시키는 서비스를 호출하지 않고 최신 관측에서 대상과 배치 슬롯을 재평가한다. 다중 배치의 다음 Episode에서는 배치 영역에 놓인 물체를 제외한다.
- 작업대 위로 올라온 Depth 점들이 RGB-D 영상에서 연결된 구간을 만들면, 3D 윤곽·높이·수평 장축을 추정한다. 위치·법선·평탄 면적과 컵 여유를 검사한다. 카메라 Timestamp의 Camera→World→Base와 직접 Camera→Base를 대조한다. 자세는 평면 위 물체의 yaw 장축이며, 회전 대칭과 분할 불확실성은 `null`로 둔다.
- 비Oracle 조건에서 시뮬레이터 객체 Pose는 평가 및 들어 올림·배치 확인에 사용한다. 위치와 방향을 정하거나 파지 후보를 고르는 데는 시간 정합한 실제 센서와 지정된 추론 경로를 사용한다. 플러그인은 허용 객체와 실제 컵 접촉·축·거리를 확인하고 나서만 결합한다. MoveIt은 기존 IK, 관절 제한 및 충돌 검사로 실행 궤적을 계산한다.
- 동결 상품명 `ml`과 이름 없는 `ml_localization`을 독립 실행한다. 두 경로는 실제 모델의 Heatmap과 축을 사용하며, 후자는 동결 분할 Mask 안에 모델 후보가 들어오고 RGB-D 객체와 연결되는 경우에만 실행한다. 기존 이름 경로는 엄격하게 원래 작동점을 사용한다.

```bash
cd lee_seungjun/ros2_ws
./tools/setup_ros2.sh
./tools/run_gazebo.sh
# 다른 셸에서 실행
./tools/run_episode.sh geometry results/current-01 --mode current
```

GUI·서비스·고정 및 무작위 명령과 동결 모델 지정법은 [실행 문서](../ros2_ws/SUCTION_CELL.md)에 있다. GUI 서버의 대상 이동은 검증에서 Gazebo 이동 서비스로 외부에서 재현했다. 그래픽 디스플레이가 없는 인스턴스에서 GUI 버튼을 누르는 작업은 미실행이다. Reset 검증은 GUI와 동일한 네이티브 WorldControl 요청을 사용했다.

## 실측 결과

### 동일 시드 반복 비교

각 조건의 표본은 3 Episode이며 같은 Seed 410과 Episode 번호를 사용했다. Randomized 조건의 초기 배치는 좌표와 yaw를 함께 바꿨다. Current 조건은 GUI 편집과 동일한 Gazebo의 이동 서비스를 Episode 밖에서 호출해 같은 배치를 재현했다. 각 반복 전 네이티브 월드 Reset을 시행했다.

오차는 매칭된 객체 표본의 평균과 표본 표준편차다. 관측과 계획 지연은 Episode별 p50을 구한 뒤 그 평균과 표본 표준편차를 계산했다. 검출·흡착·배치·완료는 해당 Episode에서 각 단계가 확인된 횟수다.

| 조건 | 검출 | 흡착 | 배치 | 성공 | 중심 오차 mm | yaw 오차 ° | 관측 ms | 계획 ms | 작업 s | 실패 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| Geometry + Current | 3/3 | 3/3 | 3/3 | 3/3 | 1.20 ± 0.44 | 0.04 ± 0.05 | 119.1 ± 0.6 | 17.7 ± 2.1 | 18.7 ± 0.3 | — |
| Geometry + Fixed | 3/3 | 3/3 | 3/3 | 3/3 | — | — | 106.1 ± 0.6 | 14.1 ± 0.8 | 18.5 ± 0.1 | — |
| Geometry + Randomized | 3/3 | 3/3 | 3/3 | 3/3 | 1.30 ± 0.34 | 0.08 ± 0.17 | 121.2 ± 1.8 | 17.0 ± 1.6 | 19.0 ± 0.0 | — |
| ML 이름 + Current | 2/3 | 1/3 | 1/3 | 1/3 | 1.05 | 0.06 | 119.6 ± 0.5 | 16.9 ± 4.4 | 8.4 ± 8.8 | no_valid_dynamic_candidate 1회, product_detection_missing 1회 |
| ML 이름 + Fixed | 0/3 | 0/3 | 0/3 | 0/3 | — | — | 107.0 ± 0.2 | 15.0 ± 1.3 | 3.3 ± 0.1 | product_detection_missing 3회 |
| ML 이름 + Randomized | 0/3 | 0/3 | 0/3 | 0/3 | — | — | 120.4 ± 1.5 | 17.4 ± 3.4 | 3.6 ± 0.3 | product_detection_missing 3회 |
| ML 분할 + Current | 0/3 | 0/3 | 0/3 | 0/3 | — | — | 119.4 ± 0.2 | 17.9 ± 4.6 | 3.5 ± 0.4 | model_mask_missing 3회 |
| Oracle + Fixed | — | 3/3 | 3/3 | 3/3 | — | — | — | 14.1 ± 1.1 | 18.5 ± 0.1 | — |
| Oracle + Randomized | 3/3 | 3/3 | 3/3 | 3/3 | 1.30 ± 0.34 | 0.08 ± 0.17 | 119.3 ± 0.6 | 15.8 ± 0.8 | 19.4 ± 0.0 | — |

총 비교·재확인·분할 파일럿 33회의 네이티브 Reset에서 관측과 제어기 스모크 테스트가 33/33 통과했다.

- Oracle + Randomized의 검출과 Pose 수치는 병렬 RGB-D 관측에서 얻었다. Oracle 목표는 별도의 시뮬레이터 위치를 사용했다. Fixed에는 기존 경로의 객체 자세 계측이 없어 Pose 오차를 비워 두었다. 동적 관측 지연에는 RGB-D 처리와 선택적인 CUDA Worker 호출이 포함된다. Fixed에 기록된 기존 관측 지연은 Worker 호출 직전 이후의 값이다.
- Fixed의 최초 비교에서는 Oracle과 Geometry가 각각 1/3 성공했다. 흡착 대상 선택 메시지를 별도 토픽의 ON 명령보다 먼저 보내도록 수정한 뒤 동일 조건을 각각 재확인했고, 위 표에는 재확인 수치를 사용했다. 최초 실행과 재확인을 모두 CSV에 보존했다. 표의 ML 분할은 별도의 탐색 시험이다.
- 컵의 물리 접촉을 ROS 토픽에서 확인했다. 전 링크의 의도치 않은 물리 충돌 발생률은 이번 계측 범위에 포함되지 않았다. MoveIt 충돌·제약 거부, 후보 시도 및 재시도 횟수, Reset 후 관측 복구 시간은 요약 JSON에 있다. 표본 수가 작아 새로운 환경의 성공률을 추정하지 않는다.

### 연속 작업과 흡착 중 Reset

- 세 물체를 옮긴 같은 장면에서 `/cell/run_continuous` 한 번으로 `sample_c → sample_b → sample_a` 세 물체를 차례로 흡착해 모두 배치했다. 실행 중 추가 `/cell/run_current` 호출의 응답은 이미 작업 중이라는 상태였다.
- 별도 시험에서 `Attached` 직후 네이티브 Reset 요청을 보냈다. 실행은 `world_reset_during_episode`로 중단됐고, 로봇 모델과 컨트롤러 매니저는 각각 하나였다. 같은 서버에서 객체를 옮긴 뒤 실행한 첫 `Geometry + Current`가 배치까지 완료했다.
- ROS 2 3개 패키지 colcon 빌드, CPU 단위·계약 테스트 23개, 관련 셸 스크립트 구문 검사를 통과했다. 동결 모델 및 의존 리소스 SHA-256은 31/31 일치했다.

[Episode CSV](aihub_phase11_results/episodes.csv) · [비교 지표](aihub_phase11_results/comparison_summary.json) · [연속 배치 CSV](aihub_phase11_results/continuous.csv) · [흡착 중 Reset](aihub_phase11_results/mid_episode_reset.json) · [동결 모델 진단](aihub_phase11_results/frozen_detector.json) · [SHA-256 검증](aihub_phase11_results/frozen_hash_check.json)

전체 Episode 이벤트, 센서 스모크 로그와 렌더링 이미지는 로컬 실행 결과의 `suction_phase11`에 보존했다. 기하와 ML 비교는 동일 Seed를 사용하는 격리된 셀에서 수행했다. 한 비교 셀은 ML을 별도 실행에 넘기면서 Reset 도중 종료할 때 Gazebo가 대기 상태에 남아 해당 테스트 프로세스 그룹만 정리했다. 이 중단은 표의 완료 Episode에 집계하지 않았다.


## 동결 모델 진단

| 표본 | 이름 검출이 나온 프레임 | 분할이 나온 프레임 | 입력 크기와 역할 |
| --- | ---: | ---: | --- |
| 10차 Gazebo 기록 및 11차 동기화 프레임 | 1/7 | 3/7 | 640×480 RGB와 uint16 mm Depth |
| AI Hub Validation의 지정 인덱스 | 4/5 | 5/5 | 1920×1080 RGB와 원본 uint16 Depth |

같은 9차 체크포인트와 0.30 작동점을 사용했다. 10차 Gazebo 프레임은 최고 이름 점수가 0.2737이었지만 분할 1개와 Heatmap 후보 5개를 생성했다. 11차 연속 프레임 중 최고점 0.4766인 프레임에는 분할 결과가 없었다. Gazebo 프레임에 AI Hub 상품명의 정답을 붙이지 않았으므로 이 수치를 이름 정확도로 해석하지 않는다. 512/640/768 모델 입력 비교에서 640과 768의 Gazebo 7장 최고점이 모두 0.30 미만이었다. 이 표본에서 해상도 증가는 해결 근거를 제시하지 않았다. 입력의 채널 순서, 정합 내참수, 시뮬레이션 32FC1 깊이→uint16 mm 변환과 기존 정규화 경로를 사용했다. 이름 체크포인트의 클래스 매핑을 읽을 수 있었고 200개 이름이 고유했다. 198종은 9차 실측 평가 대상 수다. [동결 9차 보고서](AIHUB_PHASE9_HPO.md) · [진단 도구](../ros2_ws/tools/diagnose_frozen_detector.py)

이름 검출을 사용하는 **ML + Current**는 3회 중 2회 검출했고 1회에 유효한 후보를 만들어 `sample_a`를 배치했다. 다른 한 검출 회차는 후보 검증에서 탈락했다. 성공 배치의 동일 시드를 최종 코드에서 한 번 더 실행해 실제 ML 후보, 흡착, 배치를 재현했다. 해당 모델은 대체 상자에 `화장솜`과 점수 0.4863을 반환했다. 이름 정확도의 정답은 이 시뮬레이션에 없다. Fixed와 Randomized는 각각 3회 모두 이름 미검출로 물체 접근 전 종료했다. [ML 성공 재현 로그](aihub_phase11_results/ml_current_reproduction.json)

**ML Localization + Current** 세 시험은 모두 선택 시점에 실제 분할 Mask를 얻지 못했다. 기하 후보로 대체하지 않았다. 고정 AI Hub 표본과 단순 Gazebo 형상의 시각 차이는 가능한 원인이다. 조명·텍스처·자세의 효과를 분리하는 통제 실험과 시뮬레이션 전용 새 학습은 수행하지 않았다. 실제 흡착 확률은 기존과 같이 `null`이다.

## 한계와 후속 연구

- 작업대 위에서 보이는 3종과 표면이 노출된 경우를 검증했다. 높이·작업 범위 제한, 롤·피치가 큰 물체, 붙어 있는 객체, 로봇에 가려진 깊이, 트레이 용량에 따라 새 작업은 안전하게 거부될 수 있다.
- 시뮬레이션 결합은 검증한 접촉과 물리 fixed joint를 사용한다. 흡착 기밀성, 실물 제어 및 정책 학습 결과는 없다.
- 영상 도메인에 맞춘 자산 또는 별도 학습이 필요할 경우 Gazebo 훈련용 배치와 확인 평가용 장면을 분리해야 한다. 후속 Transfer 연구는 기존 `Motion.move_pose`·궤적 검증 경계에서 연결할 수 있다.
