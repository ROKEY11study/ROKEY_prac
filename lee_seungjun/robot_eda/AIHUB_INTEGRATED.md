# AI Hub 71713 통합 추론

기존 체크포인트로 단일 프레임에서 행동, 6축 관절 추정, 다음 관측점의 관절 변화량과 상품 이송 실패 점수를 반환한다. 학습과 체크포인트 변경 없이 GPU 추론 경로를 통합했다. 원본 관절값의 단위 및 다음 관측까지의 간격은 입력에 포함하지 않는다. 따라서 출력은 기존 두 관측점 데이터에 대한 추정값이다.

## 실행

저장소의 `lee_seungjun/robot_eda`에서 다음처럼 실행한다. 현재 호스트는 GUI OpenCV의 공유 라이브러리가 없어 이전 실험에서 사용한 headless OpenCV 경로를 재사용한다.

```bash
export PYTHONPATH="/workspace/results/aihub_vision/study/runtime:${PYTHONPATH:-}"
python aihub_integrated_inference.py predict /path/to/frame.jpg
python aihub_integrated_inference.py predict /path/to/frame.jpg --joints J1 J2 J3 J4 J5 J6
python aihub_integrated_inference.py evaluate /workspace/results/aihub_vision/integrated
```

측정 관절값은 학습 데이터와 같은 순서와 단위여야 한다. 측정값이 있으면 관절+RGB+마스크 융합을 적용한다. 카메라만 있는 경우에도 관절 추정과 변화량을 출력하며, 변화량 모델에는 추정 관절값이 들어가므로 오차가 전파된다. 이송 실패 점수는 선택한 행동 분류기의 softmax 값이다. 배포용 경보 임계값은 적용하지 않았다.

파일럿은 Validation에서 일반 512프레임과 이송 실패 37프레임을 사용했다. 변화량은 Validation 442쌍 전체에서 계산했다. 이송 실패 과대표집 때문에 이 파일럿 AP와 임계값을 전체 Validation 또는 기존 Test 결과와 직접 비교할 수 없다. Detector 사용 여부와 관절 정보 유무를 같은 프레임에서 평가했다.

## 결과 및 기본 경로 선택

| 입력·구성 | 행동 Macro F1 | 변화량 RMSE |
|---|---:|---:|
| 측정 관절·RGB·마스크 | 0.8252 | 11.1849 |
| 추정 관절·RGB·마스크 | 0.8208 | 18.2501 |
| RGB 행동 분류 | 0.7487 | — |

로봇팔 ROI가 검출되면 위 파일럿에서 성능이 우세했던 융합 모델을 사용한다. 카메라 단독 입력에서 ROI가 없으면 RGB 행동 분류로 전환한다. 평가한 파일럿에서는 ROI 결측이 없어 이 분기의 성능은 미측정이다. 카메라만으로 추정한 관절값을 넣었을 때 행동 분류 감소 폭은 0.44%p였고 변화량 RMSE는 약 63% 증가했다.

두 평가 경로는 중복 제거한 동일 970개 프레임을 배치 16으로 평가했다. JPEG 디코딩과 두 관절 입력 경로의 추론을 포함한 배치 처리 평균이다.

| ROI 경로 | 관절 MAE | j6 MAE | 처리 시간 / 프레임 | PyTorch 최대 할당 VRAM |
|---|---:|---:|---:|---:|
| Segmentation 상자 공유 | 1.5186 | 2.8914 | 27.91 ms | 598 MiB |
| 별도 Detector | 1.5125 | 2.9083 | 28.64 ms | 686 MiB |

두 경로의 행동 Macro F1은 동일했고, Segmentation 상자 공유의 전체 관절 MAE 증가는 0.0062였다. Segmentation 하나를 기본으로 선택했다. 별도 Detector는 `predict --separate-detector`에서 선택할 수 있다. 하나의 GPU, 하나의 검증 표본 및 한 번의 순차 실행에서 잰 평균이므로 배포 지연시간 보장은 별도 시험이 필요하다.

결과 CSV 및 Parquet와 단일 프레임 JSON 예제는 `/workspace/results/aihub_vision/integrated`에 저장했다.
