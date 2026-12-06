# 로봇 관절 자세 분석 실습

AI Hub 71713의 프레임별 6축 관절 관측으로 EDA, PCA와 군집화, 객체·작업 행동 Softmax 분류, 오류 분석과 후속 비교를 수행했다. [오류 분석 보고서](softmax_error_experiment_results/REPORT.txt), [작업 행동 비교표](softmax_error_experiment_results/behavior/metrics_seed_mean.csv), [실패 검출과 오탐 그래프](softmax_error_experiment_results/behavior/failure_tradeoff.png)에서 결과를 확인할 수 있다.

이 실습의 데이터 출처는 한국지능정보사회진흥원(NIA) 사업 결과물인 [AI Hub 로봇 행동 데이터(소형객체 파지), 데이터셋 71713](https://aihub.or.kr/aihubdata/data/view.do?dataSetSn=71713)이다. 원본 주석, 관측 단위 파생 CSV, 체크포인트는 로컬에서 관리한다. 실제 파일 확보 및 이용 조건은 [AI Hub 이용정책](https://aihub.or.kr/intrcn/guid/usagepolicy.do)과 데이터셋 페이지를 참조한다.

## 재현

저장소의 `lee_seungjun` 디렉터리에서 실행한다. 승인받아 확보한 Training 및 Validation 프레임 라벨 JSON을 각각 `robot_train/`, `robot_validation/`에 둔다. Python 환경에는 NumPy, pandas, SciPy, scikit-learn, Matplotlib, joblib, threadpoolctl과 CUDA를 지원하는 PyTorch가 필요하다.

새 체크아웃에서 아래 명령으로 로컬 전용 입력 산출물을 복원할 수 있다. 복사 대상은 `.gitignore`에 등록돼 있다.

```bash
work=$(mktemp -d)
python robot_eda/analyze.py robot_train "$work/training" --joints-only
python robot_eda/analyze.py robot_validation "$work/validation"
cp "$work/training/frames.csv" robot_eda/training_results/
cp "$work/validation/frames.csv" robot_eda/results/
python robot_eda/pca_practice.py "$work/training/frames.csv" "$work/validation/frames.csv" "$work/pca"
python robot_eda/create_model_splits.py "$work/pca" "$work/splits"
cp "$work/splits/split_manifest.csv" robot_eda/model_splits/
python robot_eda/object_clustering.py "$work/clustering"
cp "$work/clustering/validation_role_manifest.csv" robot_eda/object_clustering_results/
python robot_eda/softmax_experiment.py "$work/softmax"
cp "$work/softmax/object/predictions.csv" robot_eda/softmax_experiment_results/object/
cp "$work/softmax/behavior/predictions.csv" robot_eda/softmax_experiment_results/behavior/
python robot_eda/softmax_error_diagnostics.py "$work/error_diagnostics"
python robot_eda/softmax_error_experiment.py "$work/error_experiment"
```

분할 복원에는 최초 실습과 같은 프레임 라벨 파일이 필요하다. Validation check와 Test는 공식 Validation에서 분리했으며 선행 분석에 사용된 이력이 있다. Test 비교는 탐색적 결과로 해석한다.
