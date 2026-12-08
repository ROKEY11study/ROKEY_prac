# 5차 논문 기반 후속 연구 종합 보고서

2026-12-08 UTC. [4차 연구](AIHUB_PHASE4.md)의 분할, 주요 모델과 캐시를 보존한 별도 파일럿이다. 본 파일럿은 과제별 1회 후보군 비교, 신경망 최대 5 epoch(변화량 MDN 15 epoch), 시드 42/43으로 제한했다. CatBoost는 42 단일 시드와 관절당 210회 boosting이다. 전처리, 관절 밀도, 클래스 빈도는 Training 기준이다. 역사적 Test는 Validation 선택 후 재현 비교에만 사용했다. CR 보류군은 후보 생성이나 학습에 사용하지 않았다.

## 종합 비교

| 과제 | 같은 조건의 대조군 | 5차 후보와 결과 | 채택 판단 |
|---|---:|---:|---|
| 자세 Top-10 ID Recall | Frozen RGB 3.41% | RnC 2.79%, RnC+회귀 2.88%, 기존 ROI 동일 갤러리 24.35% | ROI 회귀 유지 |
| 자세 거리 순위 Spearman | 단순 회귀 0.7732 | RnC 0.8045, RnC+회귀 0.8173 | 순위 개선 확인, 정확 ID 검색 채택 보류 |
| 고정 특징 j6 Validation MAE | Huber 7.6757 | LDS+Huber 10.6764 | LDS 미채택 |
| ROI 가림 Validation MAE | 동일 학습량 clean 회귀 2.2196 | 패치 증강 3.4187, 패치+예측 3.3153 | 깨끗한 회귀 유지 |
| CR 보류 Macro F1 | ERM 0.3835 | MixStyle layer1 0.4134, 조합 0.4117 | MixStyle 후속 후보, 외부 확인 필요 |
| CR 보류 3개 교란 평균 | 증강 단독 0.3918 | MixStyle+증강 0.4098 | 교란 성능 확인, 원본 환경 성능 비용 존재 |
| 이송 실패 역사적 Test AP | 파일럿 CE 0.2424 | 가중 CE 0.2604, 기존 미세조정 0.5637 | 기존 모델 유지 |
| 고정 특징 융합 Validation Macro F1 | 동일 가중치 0.6787 | Gradient Blending 변형 0.6789 | 실질적 개선 확인 안 됨 |
| 간격 미사용 변화량 Validation RMSE | 4차 RF+CNN 잔차 11.1847 | CatBoost 관절 12.0539, 관절+메타데이터 11.2685 | 점 예측은 4차 잔차 유지 |
| 간격 사용 변화량 Validation RMSE | 4차 RF+CNN 잔차 11.2332 | CatBoost 관절+메타데이터 11.2326 | Validation 차이 0.0006, 잔차 유지 |
| 간격 미사용 변화량 NLL | Gaussian 1성분 17.9710 | MDN 4성분 12.6250 | 분포 추정 후보 |

### 자세 표현과 j6

Training 갤러리 16,000개, Validation 4,000개를 고정하고 기존 ROI 회귀까지 같은 쿼리에서 재평가했다. ROI Top-1/5/10/20 ID 일치율은 10.16/19.12/24.35/30.23%다. 4차의 10.62%는 역사적 Test와 전체 Training 갤러리 147,472개의 결과다. RnC+회귀의 검색 이웃 관절 거리는 1.0197이고 ROI의 0.3397보다 크다. 그래서 순위 상관으로 확인한 개선을 정확 이웃 검색 성능으로 해석할 수 없다.

LDS+Huber는 동일 Huber 대비 전체 MAE 4.4830→6.2670, j6 P99 49.7064→56.4532였다. 구간별 Training 빈도와 Validation 오차를 `pose/density_error.parquet`에 저장했다. 원래 ROI 모델의 채택 결과(4차 j6 MAE 2.8258)는 다른 인코더의 역사적 Test이므로 직접 효과 크기로 사용하지 않았다.

RoboPEPP 응용은 실제 관절 키포인트 대신 ROI 격자 마스크를 사용했고, 동일 pretrained ROI 모델에서 clean 추가학습, patch-only, patch+feature regression을 비교했다. feature 예측은 patch-only보다 가림 MAE를 0.1034 줄였지만 clean 추가학습이 더 낮았다. clean 회귀 Validation MAE 1.4202, j6 2.8526이다. 순수 사전학습과 전체 RoboPEPP 재현은 미실행이다.

### 일반화와 희소 행동

CR 보류 1,203개에 대한 2시드 종합은 ERM 0.3835, 증강 0.3641, layer1 random 0.4134, layer1 cross-CR 0.4008, layer2 random 0.4076, 조합 0.4117, Group DRO 0.3572, CORAL 0.4094다. in-domain 원본에서 ERM 0.6687, 조합 0.6330이므로 견고성의 대가도 확인된다. 4차 CR 0.4178은 단일 시드 결과다. 이번에는 holdout 비교 후 추가 튜닝하지 않았다. 표본 20개 이상 CR의 worst-group F1도 별도 저장했다.

희소 분류 파일럿은 48,000 Training 및 정규 Validation을 사용했다. Validation AP는 가중 CE 0.2861, 학습 Logit Adjustment 0.2661, Balanced Softmax 0.2378, CE 0.2142, Focal 0.2013, LDAM 0.1833, LDAM-DRW 0.1593, cRT 변형 0.1793이다. 역사적 Test의 가중 CE Precision/Recall은 35.86%/44.59%, CE는 31.94%/36.49%다. 기존 Full CNN 대비 낮은 AP와 Precision 때문에 채택하지 않았다. Test 양성은 시드별 같은 37건이다. 시드별 영상 ID Bootstrap 300회와 PR Curve를 함께 저장했다.

Gradient Blending의 전체 모달리티 성능은 동일 가중치와 사실상 같았다. Modality Dropout은 마스크 제거 시 0.6255→0.6469 수준으로 개선했지만 전체 입력 성능은 0.6787→0.6627로 낮아졌다. 해당 결과는 캐시 기반 소형 head 비교다.

### 변화량

CatBoost는 6축을 독립 학습했다. 상품·CR은 현재 프레임의 메타데이터이며 기본 tabular 입력에는 미래 행동, 미래 이미지, 미래 관절값을 넣지 않았다. 관측 간격은 별도 조건이다. 간격 미사용 CatBoost 메타데이터 Test RMSE는 10.9273으로 RF+CNN 잔차 10.6483보다 높았다. 간격 사용에서도 CatBoost Test 10.7774, 잔차 10.5913이었다. 모델 설정에서 라이브러리 기본 boosting 모드를 사용했으므로 Ordered 모드 독립 실험으로 해석하지 않는다.

4성분 MDN은 간격 미사용에서 nominal 90% marginal coverage 93.95%, 평균 예측 RMSE 17.9474다. 단일 Gaussian보다 NLL은 낮았지만 RF 잔차의 점 예측 성능에는 미치지 못했다. 평균은 혼합 가중평균이고 정답을 본 뒤 성분을 고르는 Oracle 평가는 하지 않았다. 실제 연속 궤적·제어 정책 학습은 수행하지 않았다.

### 검증 범위와 재실행

- RoboPose 구현은 URDF/CAD, 검증된 로봇–CR 매핑, 카메라 보정과 관절 키포인트가 없어 보류했다. 키포인트 없는 마스크는 적용 가능성만 조사했다.
- 추가 미실행은 FDS, 날짜·상품 재평가, 추가 DomainBed 알고리즘, 멀티스케일·그리퍼 ROI, 신규 교차모달 풀 ablation, XGBoost·LightGBM이다. 4차 관절–영상 임베딩과 Extra Trees 결과를 비교용으로 재사용했다. [실행 및 보류 매트릭스](PAPER_IMPLEMENTATION_MATRIX.md)
- 원문 PDF·코드 검토의 확인 범위는 [논문 검토](PAPER_REVIEW.md)에 있다. 패키지 추가는 결과 디렉터리의 독립 CatBoost 및 PDF 분석 경로에 한정했다.
- CR 파일럿 최초 실행의 배열 변수 가림과 ResNet hook 참조 오류를 수정했다. 성공 후보 체크포인트는 원자적으로 기록하며 재실행에서 사용한다. 후보 중간 중단은 해당 후보부터 재실행한다. 기존 4차 산출물에 쓰지 않는다.
- 실행 예시 `python aihub_phase5_pilot.py <extension> <phase5/rank> rank`. 다른 Python 진입점은 인자 목록을 `--help`에서 확인할 수 있다.
- 작업 시작 15:21 UTC. 전체 GPU 계측 중 도메인 파일럿 평균 사용률 88.1%, 관측 최대 장치 VRAM 2,968 MiB. 단일 단계가 아닌 겹쳐 실행된 프로세스를 포함한 장치 계측이다. 종료 직전 SSD 여유는 약 353 GiB였다.

15:30 UTC 실행 종료. CSV와 Parquet에서 동일한 결과 행 256개를 확인했다. Notebook은 실행 셀 7개와 임베디드 PNG 6개를 검증했다. RnC의 정렬 분모 구현은 동률 포함 직접 합산과 손실 및 gradient가 일치했다. 종료 시 GPU 사용률 0%였다.
