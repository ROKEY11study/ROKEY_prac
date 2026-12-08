# AI Hub 71713 4차 후속 연구

2026-12-08 UTC. 기존의 정적 프레임, 영상 ID 분할, 모델 및 특징 캐시를 재사용했다. 이번 파일럿은 과제별 사전 정의 후보를 한 번씩 비교하고, 기존 임대 환경에서 실행했다. 새 임대 및 추가 다운로드는 진행하지 않았다. 전처리는 Training에 적합했고 후보와 임계값은 Validation으로 선택했다. Test 결과는 재현 비교용이다. 기존 기준은 [이전 연구](AIHUB_FOLLOWUP.md)에 보존했다.

## 1. ROI 회귀의 자세 검색

기존 평가 순서의 저장된 Test 예측을 사용했다. 영상 ID가 분할을 넘지 않는지 검사했고, 검색 갤러리는 Training 147,472개로 고정했다. 두 시드의 Test 10,076개 결과를 평균했다.

| 항목 | 이전 RGB+Mask | 새 ROI 부분 미세조정 |
|---|---:|---:|
| K-means 일치율 | 94.91% | 96.72% |
| GMM 일치율 | 56.57% | 58.32% |
| GMM Jensen–Shannon 거리 | 0.3738 | 0.3555 |
| Top-1 ID Recall | — | 3.29% |
| Top-5 ID Recall | — | 7.76% |
| Top-10 ID Recall | 3.69% | 10.62% |
| Top-20 ID Recall | — | 14.21% |
| Random Forest 실제 관절 Macro F1 | 68.59% | 68.59% |
| Random Forest 추정 관절 Macro F1 | 39.32% | 38.79% |

기준 관절의 최근접 K개를 관련 집합으로 정의했다. Top-10 검색 이웃의 실제 자세와 질의의 표준화 거리 평균은 0.2945이고 실제 관절로 검색했을 때는 0.1569였다. 행동 라벨 일치율은 각각 63.64%, 76.76%다. K-means와 GMM은 Training 적합 모델을 그대로 적용했다. 동일 거리에서 ID 순위가 바뀔 수 있어 거리와 라벨 일치율을 함께 보존했다.

## 2. 합성 교란과 CR 보류

기존 분류 모델에서 시작한 동일 시드·6144 Training 프레임 파일럿은 독립 증강 11개와 무증강 추가 학습을 비교했다. Validation 3000개에서 무증강 재학습의 원본/세 교란 평균 Macro F1은 0.8050/0.6019, 해상도 증강은 0.8111/0.6566, 조합은 0.8154/0.6556이었다. 해상도 증강의 저해상도 점수는 0.6328, 조합의 배경 교체 점수는 0.6419였다. 기존 보고서의 교란은 배경 donor와 마스크 처리 구현이 달라 이번 파일럿의 동일 조건 대조군을 직접 비교에 사용했다. RGB와 Mask는 같은 공간 변환을 받았고 Mixup/CutMix는 행동 분류에만 적용했다.

별도 CR 보류에서는 보류 코드 프레임을 Training에서 빼고 ImageNet 가중치에서 시작했다. 동일 12288개 Training 프레임과 보류 Validation 1203개에서 무증강 / 해상도 / 조합의 원본 F1은 0.3338 / 0.3382 / 0.4178, 교란 평균은 0.2547 / 0.2968 / 0.4328이다. 0.3647은 이전 선형 모델의 다른 학습 규모 결과다. 이번 조합을 CR 보류 후속 후보로 선정했다. 단일 시드와 단일 CR 그룹 조합이다. CR 코드를 카메라 모델로 해석하지 않았다.

## 3. j6

같은 ROI 모델에서 MSE, MAE, Huber, Smooth L1, 가중 Huber, j6 출력에만 적용한 MAE를 비교했다. 훈련 8192개, 시드 42. Validation j6 MAE로 Smooth L1(β=0.5)을 선정했다. Validation j6 MAE는 3.2630 → 2.7538, 선택 모델의 역사적 Test j6 MAE/RMSE/P95/P99는 2.8258/5.4628/11.9969/21.7093이다. 기존 두 시드 참고값은 MAE 3.2268, RMSE 5.9440, P99 22.8158이다. 선택 모델의 Test 6축 MAE 평균은 1.4042다. 비교한 손실 간 Validation j6 MAE 차이는 약 0.013 이내이므로 감소를 Smooth L1 자체에 귀속할 수 없다. 상품·날짜·CR별 오차 분포는 CSV에 있다. 그리퍼 위치 주석과 독립 시점 검증이 없어 전용 crop, 해상도, 가림의 인과 효과와 주기성은 미확인이다. 기존 독립 head 실험은 이전 보고서에 있고 이번 j6 가중 실험에서는 공유 head를 유지했다.

## 4. Joint–Visual Embedding

Validation 4000개, Training 검색 갤러리 16000개. Frozen RGB의 검색 이웃 관절 거리는 1.2388이었다. 관절 거리 목적은 0.9331, 교차 모달은 0.9610을 기록했다. 교차 모달 거리 순위 상관은 0.5732였다. 정확 ID Recall@10은 Frozen RGB 3.43%, 관절 거리 3.44%, 교차 모달 3.30%였다. Supervised Contrastive의 K-means NMI는 0.5135, 검색 행동 Macro F1은 0.6328이었다. 라벨 결합 공동 임베딩의 행동 F1은 0.4678이었다. 따라서 자세 거리의 후보는 관절 거리 목적, 행동 검색의 기준은 이전 Proxy Metric으로 유지한다. 이전의 GMM NMI 및 Proxy F1과 이번 값은 군집기 및 학습 설정이 달라 직접 대조하지 않는다. 여기서 물리적 유사성은 표준화된 관절값의 거리로 한정했다.

## 5. 관절 변화량

Gap 미사용에서는 Extra Trees의 Validation/Test RMSE 11.5849/10.9391, Gap 사용에서는 관절별 Histogram Gradient Boosting이 11.2370/10.8568이다. 기존 RF 11.6369/10.9610을 기준으로 유지한다. RF 설정 재실행에 작은 수치 차이(11.6410)가 있어 원래 기록을 교체하지 않았다. 영상 그룹 4분할로 계산한 Training OOF RF 예측에 현재 RGB·관절 기반 잔차를 적합했다. Gap 미사용 Validation RMSE가 동일 코드 내 11.6521에서 11.1847로 줄었다. Gap 사용 잔차는 11.2332였다. Validation으로 선택한 잔차 모델의 역사적 Test RMSE는 Gap 미사용 10.6483, Gap 사용 10.5913이다. Gap이 추론 시 알려지는 경우만 Gap 사용 모델을 적용할 수 있다. 기존 MoE와 군집 조건부 모델은 재학습하지 않았다. XGBoost, LightGBM, CatBoost는 현재 환경에서 설치되어 있지 않아 이번 파일럿에서 제외했다. Metric 기반 변화량 회귀는 보류했다.

## 6. 상품 이송 실패

동시점 이송 실패를 대상으로 다중 클래스, 전용 이진, 계층형, 앙상블을 비교했다. Validation 양성 37건이며 최소 Precision 35% 조건으로 F1 최대 임계값을 선택했다. 계층형만 조건을 충족했다. 역사적 Test에서 7/37 검출, Precision 38.89%, Recall 18.92%, AP 0.1544, FPR 0.11%였다. 영상 ID Bootstrap 500회의 Recall 95% 구간은 7.14–32.35%다. 기존 미세조정 모델의 AP 0.5637, Recall 36.49%보다 낮아 기존 모델을 유지한다. PR Curve와 진양성·위음성·위양성 대표 프레임을 Notebook에 기록했다. 이상 탐지와 Metric 기반 희소 검색은 미실행이다.

## 7. 연속 데이터와 Episode 설계

공식 페이지는 원본 행동 MP4, 관절 TXT, 센서 TXT, 성공 및 상태 정보가 있는 메타데이터 JSON을 명시한다. 확보한 ZIP 네 개는 인덱스에서 JPG 또는 프레임 JSON만 확인된다. 보존된 공개 API 카탈로그는 805개 ZIP, 261,081,021,187 bytes다. 서브라벨 후보는 `SbL.zip` (File Key 549748, 15,196,998,385 bytes)이며 이 ZIP의 내부 구조와 압축 해제 용량은 미확인이다. 로컬에서 확인한 네 ZIP의 압축 해제 합계는 약 65.60 GB다. 관련 아카이브 키와 로컬 실측 용량은 `catalog.csv`에 저장했다. [AI Hub 71713 공식 명세](https://aihub.or.kr/aihubdata/data/view.do?dataSetSn=71713)

프레임 JSON의 `data_key.video`를 영상 이름 후보 연결키로, `data_key.time`을 추출 시점으로 보존한다. 동일 에피소드의 MP4·TXT가 실제 연결되는지는 파일 인덱스와 시간 동기화가 필요하다. TXT timestamp, 속도, 가속도, end-effector pose, 그리퍼 값, 목표 관절값 및 제어 명령은 확인되지 않았다.

| Episode 필드 | 변환 조건 |
|---|---|
| episode_id / task | 원천 영상 참조, 파일 인덱스, 작업 코드의 일대일·일대다 관계 감사 |
| observation.images | MP4 타임베이스 및 동기화 검증 후 연결 |
| observation.state | 관절 순서·단위·샘플링이 검증된 TXT 관측값 |
| action | 동기화된 실제 제어 명령과 표현 공간 검증 |
| timestamp | 카메라와 로거 시계의 오프셋·시간 단위 검증 |
| outcome / reward / terminal | 작업 메타데이터의 성공 정의, 종료 조건 및 결측과 구분 |

LeRobot v3에서는 시계열을 Parquet와 MP4, Episode 경계를 메타데이터로 표현할 수 있다. 관측만 있는 자료는 상태 예측에 사용한다. Behavior Cloning, Goal-conditioned BC, ACT, Diffusion Policy는 검증된 연속 Action과 목표 정의가 필요하다. RL에는 보상·종료 규칙 및 상호작용 환경, ROS 2/Gazebo 연계에는 기구학·제어 인터페이스와 시간 동기화 검증이 필요하다. [LeRobot Dataset v3.0](https://huggingface.co/docs/lerobot/lerobot-dataset-v3)

## 8. 실행 및 재개

결과는 `/workspace/results/aihub_vision/phase4`에 저장했다. 파일럿에서 고른 일반화·자세 후보는 잠정 결과다. 후보별 체크포인트 완료 후 재실행 시 건너뛸 수 있다. 후보 중간에 중단되면 해당 후보의 파일럿부터 다시 실행한다. CR 파일럿 첫 실행에서 Pandas의 읽기 전용 배열에 제자리 갱신을 시도해 실패했고 새 마스크를 할당하도록 수정 후 재실행했다. 완료되기 전 기존 자산은 덮어쓰지 않았다.

실행 예시는 `python aihub_phase4_retrieval.py <extension> <followup> <phase4>`다. 나머지 단계는 대응하는 `aihub_phase4_*.py --help`를 사용한다. 사용한 사전학습 가중치 경로는 `/workspace/models/aihub_vision`이다.

그래프와 데이터 테이블은 실행된 Notebook에 포함된다. 기존 코드·결과 및 원본 ZIP은 보존했다. 실제 연속 궤적, Action 학습, 정책 전송은 미실행이다.

15:11–15:19 UTC 동안 코드 작성, 파일럿 및 산출물 검증을 진행했다. 합성 증강 후보 전체 31.8초, CR 보류 후보 18.4초, 검색 재평가 1.61초였다. CR 보류 세 구간을 포함한 GPU 모니터의 평균 사용률은 69.3%, 최대 장치 메모리 1097 MiB였다. 종료 시 SSD 여유는 약 358 GiB, 4차 결과는 약 3.0 GiB였다. 파일럿 구현은 검색, 증강, j6, 임베딩, 변화량, 잔차, 희소 분류 및 Notebook의 여덟 Python 진입점으로 구성했다.
