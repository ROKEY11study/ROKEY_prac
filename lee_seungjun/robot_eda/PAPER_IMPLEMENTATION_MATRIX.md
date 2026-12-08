# 5차 구현 및 재현 범위

| 방법 | 이번 실행 | 원본과의 차이 및 남은 작업 |
|---|---|---|
| Rank-N-Contrast | 표준화 관절 L1 순위와 음의 특징 L2 거리. 동률 분모를 포함한 정렬 누적 계산. 2 seeds | 고정 특징, 한 view. 다중 거리 함수와 RnC+교차모달 조합은 미실행. |
| Joint–Visual / CLIP | 4차의 양방향 soft-target 교차모달 결과 재사용 | 5차 신규 양방향 retrieval, GMM posterior 및 전체 손실 ablation 미실행. |
| LDS | 관절별 40개 bin과 Gaussian σ=2, Training 빈도, inverse density, clip [0.2,5] 후 정규화. MSE·MAE·Huber와 독립 비교 | 다축 연속 타깃 응용. FDS와 커널·σ 확대 탐색 미실행. |
| Balanced Softmax | +log(count) 학습 효과 비교 | Meta sampler 미적용. |
| Logit Adjustment | 학습 τ=.5, 사후 τ=.25/.5/1 | 사후 보정 크기는 Validation 비교에만 사용. |
| cRT 계열 | 기존 고정 RGB+Mask 특징과 균형 샘플링의 선형 분류기 | 완성 멀티모달 인코더의 동결 출력 대신 기존 범용 특징 캐시를 사용. 대조 MLP와 head 용량이 다름. |
| LDAM / LDAM-DRW | logit margin과 재가중 시작 시점 비교 | DRW는 5 epoch 중 마지막 2회에 켬. |
| MixStyle | ResNet18 layer1/layer2, 무작위·CR 조건 donor, RGB+Mask 동기 donor | 12288 프레임·3 epoch·2 seeds. 날짜·상품 Holdout 미실행. |
| Group DRO / CORAL | CR 그룹 지수 가중 및 배치 내 최대 두 그룹의 평균·공분산 정렬 | 고정 3 epoch, 조기 종료 및 그룹 균형 샘플러 미적용. MMD·IRM·VREx·Fishr 미실행. |
| RoboPEPP | RobotArm ROI 랜덤 패치, clean teacher의 마스크 위치 특징 손실, ROI 회귀 | 기존 ROI 회귀에서 시작하는 공동 최적화 파일럿. ViT 사전학습 단계와 관절별 keypoint, 그리퍼 crop, multi-scale 입력 미실행. |
| RoboPose | 기구학 및 카메라 필수 조건 점검 | 검증된 로봇 모델·URDF·카메라 보정·관절별 keypoint 부재로 구현 보류. |
| Gradient Blending | 독립 모달리티 heads, 영상 그룹 내부 calibration, modality dropout | 융합 모델의 한 공유 예비 실행에서 G/O² 가중치를 추정한 비용 절감형. 원문 독립 probe 재학습과 CNN 미세조정 미실행. OGM-GE는 검토만 진행. |
| CatBoost | 6개 독립 관절 head, 범주 메타데이터 및 관측 간격 ablation | 설치된 공식 wheel API 사용. XGBoost·LightGBM·RnC-KNN 변화량은 미실행. 4차 Extra Trees와 RF 잔차 재사용. |
| MDN | 단일 및 네 성분 대각 Gaussian, NLL, 평균 추론 및 90% marginal coverage | 기존 두 프레임의 변화량 조건부 분포를 추정. 다변량 결합 구간, 보정, 행동별 상세 검증 미실행. |
