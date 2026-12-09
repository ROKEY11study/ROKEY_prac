# 7차 흡착 인식 API 및 ROS 2 Jazzy 인터페이스

## Python 미리보기

`load_preview_models(results)`는 상품 분할, 흡착 히트맵 모델 및 학습 Depth 배율을 로드한다. `preview_product(rgb, depth, intrinsics, models, sample_id=...)`는 이후 프레임에 같은 모델을 재사용한다. 호출자는 RGB uint8 배열, 같은 픽셀 격자로 정렬된 uint16 Depth 배열, 해당 격자의 카메라 내부 파라미터를 전달한다. JSON 라벨 파일은 오프라인 ZIP 데모에서 내부 파라미터를 가져오는 데만 사용한다.

좌표는 원본 이미지의 `[u, v]`와 `[x1, y1, x2, y2]`다. 표면 법선은 카메라 프레임의 PCA 결과이며, 잔차는 원본 Depth 코드에 따른 수치다. 상품 검출 영역이 없으면 후보를 null로, 유효한 국소 Depth가 모자라면 법선과 잔차를 null로 반환한다. 성공 확률은 null이고 좌표계 변환 적용 여부는 false다. 입력값이 실제로 정렬됐는지는 호출 측 캘리브레이션 확인이 필요하다.

## 센서와 발행 인터페이스 설계

| 토픽 후보 | 메시지 / 구성 | 의미 |
|---|---|---|
| `/product_camera/color/image_rect` | sensor_msgs/Image, rgb8 | 상품 RGB |
| `/product_camera/depth/image_registered` | sensor_msgs/Image, 16UC1 | 색상 격자로 정렬된 raw Depth |
| `/product_camera/color/camera_info` | sensor_msgs/CameraInfo | 정렬 격자와 일치하는 내부 파라미터 |
| `/robot_perception/product_preview` | 구조화된 연구 메시지 후보 | 원본 Header, 상자와 점, 표면 법선, 유효성 상태, 지연시간 |

RGB-D는 카메라의 획득 타임스탬프 및 프레임을 기준으로 동기화한다. 허용 시간차는 카메라 사양과 실측을 근거로 설정한다. 이미지 큐는 고정 길이로 유지하고 센서 스트림에 맞는 QoS를 사용한다. 카메라 내부 파라미터가 해상도와 프레임에 맞는지 확인하고, 짝을 찾을 수 없는 관측은 만료시킨다. 6차 로봇 RGB 및 관절값 채널은 기존 센서 계약을 따른다. 시간·좌표 정합을 확인하기 전에는 상품 미리보기와 로봇 상태를 서로 다른 관측으로 취급한다.

통합 연구 레코드에는 로봇과 상품 관측의 획득 시각·frame ID, 연결 근거, 두 관측의 시간차 및 정렬 상태를 남긴다. 시각을 확인하지 못한 후보 연결은 오프라인 목표 조건으로만 전달한다. 이 인터페이스는 시각화와 기록용이며 실제 로봇 제어 토픽은 정의하지 않는다. ROS 2 Jazzy 노드의 실제 센서 연결 테스트는 미실행이다.

`aihub_suction_offline_inference.py`는 Manifest에서 7차 분할·히트맵 체크포인트와 6차 로봇 체크포인트를 로드한다. 오프라인 호출은 두 경로의 결과를 한 JSON에 반환하며 현재 센서 정합 상태는 `unverified`다. 검증된 상품 Validation과 기존 로봇 Validation 예제에서 카메라 경로, 흡착 후보 픽셀, 관절 상태 예측과 명시적인 센서 정합 상태를 한 응답으로 확인했다. 이 예제의 두 입력은 독립 관측이며 실시간 동기화 및 처리량 계측에는 사용할 수 없다.

확정 PointNet 두 시드 체크포인트가 Manifest에 있으면 상품 미리보기는 `learned_axis`를 추가한다. PCA 법선과 별도로 카메라 프레임의 부호 미정 단위축을 제공한다. 두 모델의 축 투영 행렬을 평균해 축을 결합하며, `ensemble_agreement`는 모델 축의 일치 정도다. 각도 신뢰구간이나 성공 확률로 해석하지 않는다. 유효한 파지 후보나 Depth 이웃이 없으면 null을 반환한다.

Manifest의 `mask_conditioned_point`는 Validation으로 선택한 시드 43의 RGB-D+예측 마스크 파지점 모델을 지정한다. `point_mask_segmentation`은 학습과 보류 평가에 사용한 상품 분할 모델을 고정한다. 표시용 상품 분할 체크포인트가 달라지면 두 경로의 마스크 모델을 각각 실행하고, 동일하면 한 번의 분할을 재사용한다. 예제에서 파지점 [1020, 573], 부호 미정 PointNet 축, 6차 카메라 경로 출력을 한 JSON으로 확인했다. 성공 확률은 null이다.

`instance_polygons`는 표시용 분할 모델의 원본 이미지 픽셀 좌표다. `suction_region_model`이 설정된 경로는 RGB-D U-Net 양성 영역을 점 추정용 상품 마스크로 제한한다. `suction_region.shape`의 순서는 `[height, width]`이며 `positive_runs`의 항목은 행 우선으로 펼친 배열에서 `[start, length]`를 나타낸다. 외부에 전달하는 영역은 128×128 격자의 이진 마스크다. `candidate_position_camera_depth_code`는 후보 주변 5×5에서 유효 Depth 코드의 중앙값을 내부 파라미터로 역투영한 `[x,y,z]`이다. 후보 또는 유효 Depth가 없으면 null이다. 값의 단위는 호출에 공급된 깊이 코드의 배율을 따른다. 이 값은 센서 캘리브레이션 및 물리 단위 확인 이후에만 ROS 좌표 메시지로 변환할 수 있다.
