# 현재 연구 상태

| 항목 | 확인 결과 |
| --- | --- |
| 1~9차 오프라인 연구 | 완료. 최종 모델과 작동점은 9차 Manifest에 동결 |
| 10차 ROS 2 Jazzy·Gazebo Harmonic | 완료. 대체 6축 셀에서 센서·TF·제어·흡착 및 기록 검증 |
| Oracle 및 기하 기반 Pick-and-Place | 10차에서 각각 3/3 성공 |
| ML Pick-and-Place | 10차에서 0/3. 유효 관측 46개, 모델 추론 오류 0건, 상품 검출 0건, 유효 후보 0건 |
| 관측과 기록 | 센서 계약과 TF 확인. 10차 관측 처리 p50 약 117ms. rosbag2 기록과 제어기가 없는 DDS 도메인에서 재생 확인 |
| 10차 후 유지보수 | Runtime·데이터·ROS 책임 분리. 모델 6개 입력 회귀와 동결 리소스 31개 해시 일치. Oracle 및 기하 1/1, ML은 기존과 같은 미검출 상태로 정지 |
| 기록 완전성 | 유지보수의 MCAP은 읽기와 관절 재생에 성공. 수락된 궤적 21개 중 Bag에는 19개가 저장되어 완전성 검사는 실패 |
| 11차 동적 셀 | Geometry는 Fixed·Randomized·Current 각각 3/3 배치 성공. 같은 셀에서 세 물체를 연속 배치했다. 네이티브 Reset 스모크 33/33과 흡착 중 Reset 후 새 Episode 완료를 확인했다. |
| 11차 동결 ML | Current 1/3 배치 성공. Fixed·Randomized와 이름 없이 분할을 사용하는 Current는 각각 0/3. |
| 장기 궤적 및 정책 연구 | 미시작 |

- AI Hub 원본 로봇과 Gazebo 대체 모델의 기구학 동일성, AI Hub 관절값의 물리 단위, 상품 및 로봇 영상의 시간 정합은 미확인이다.
- 진공 압력, 누설, 재질과 기밀성은 미검증이다. 시뮬레이션은 검증한 접촉에서 fixed joint를 생성한다.
- 동결 ML의 Gazebo 배치 성공은 제한된 현재 배치 표본에서 관측했다. 새 환경 일반화, 실제 하드웨어 제어와 정책 학습은 미검증 또는 미실행이다. 시뮬레이션과 실측 영상의 차이는 미검출의 원인 후보다.
- 연속 시계열과 실제 Action의 추가 확보·연결 조건은 장기 설계에 남아 있다.

[1~10차 종합 비교](robot_eda/AIHUB_PHASE1_10_COMPARISON.md) · [10차 보고서](robot_eda/AIHUB_PHASE10_SIMULATION.md) · [유지보수 결과](REFACTOR_REPORT.md) · [11차 동적 셀](robot_eda/AIHUB_PHASE11_DYNAMIC_CELL.md)
