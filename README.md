# Titanic Feature Engineering Pipeline

빅데이터 분석시스템 실습 과제 — 특성 공학 파이프라인 설계와 전처리 전략 비교 (2353808 이재원)

Kaggle *Titanic - Machine Learning from Disaster*의 `train.csv`(891행)로 결측치 처리·인코딩·스케일링·파생 변수·변수 선택 전략을 비교하고,
Logistic Regression / Random Forest / XGBoost / LightGBM 네 모델로 평가했습니다. 모든 전처리는 scikit-learn `Pipeline` 안에서 fold마다 다시 학습됩니다.

## 실행

```bash
pip install -r requirements.txt
jupyter nbconvert --to notebook --execute --inplace titanic_feature_engineering.ipynb
```

- `data/train.csv`가 없으면 노트북이 공개 사본(`datasciencedojo/datasets`)을 자동으로 받습니다. Kaggle에서 받은 `train.csv`를 `data/`에 두면 그 파일을 씁니다.
- CPU 2코어 기준 10~15분. 교차검증 병렬 수는 노트북의 `N_JOBS`로 조정합니다.
- 실행 환경: Python 3.13, pandas 3.0.5, scikit-learn 1.9.1, XGBoost 3.4.1, LightGBM 4.7.0, SHAP 0.54.1, FLAML 2.8.0

## 구성

| 경로 | 내용 |
|---|---|
| `titanic_feature_engineering.ipynb` | 데이터 준비 → EDA → 특성 공학 비교 → 변수 선택 → 모델 평가 → GridSearchCV·SHAP·AutoML (실행 결과 포함) |
| `figures/` | 노트북이 만든 그림 (EDA, 비교 실험, ROC, SHAP, 중요도) |
| `results/` | 모든 실험 결과 CSV (`experiments.csv`가 최종 비교표) |

## 실험 설계

| 실험 | 결측치 처리 | 인코딩 | 스케일링 | Feature Selection |
|---|---|---|---|---|
| Base | 없음 | 없음 | 없음 | 없음 (원본 수치형 5개) |
| Exp-1 | Mean | One-Hot | Standard | X |
| Exp-2 | Median | Label | MinMax | O (RF 중요도 상위 8개) |
| Exp-3 | Most Frequent | One-Hot | Robust | O (RF 중요도 상위 8개) |

- 파생 변수 6개: Title, FamilySize, IsAlone, FarePerPerson, AgeGroup, Deck
- 검증: 학습 712행 5-fold × 3회 반복 층화 교차검증, 테스트 179행 hold-out

## 결과 (CV ROC-AUC / Test ROC-AUC)

| 실험 | LogReg | RandomForest | XGBoost | LightGBM |
|---|---|---|---|---|
| Base | 학습 불가 (NaN 입력) | 0.771 / 0.665 | 0.777 / 0.666 | 0.764 / 0.654 |
| Exp-1 | 0.868 / 0.875 | 0.870 / 0.836 | 0.881 / 0.838 | 0.873 / 0.831 |
| Exp-2 | 0.850 / 0.852 | 0.871 / 0.847 | 0.877 / 0.846 | 0.866 / 0.837 |
| Exp-3 | 0.862 / 0.856 | 0.867 / 0.838 | 0.875 / 0.827 | 0.869 / 0.816 |

- GridSearchCV XGBoost: CV 0.896 / Test 0.817
- AutoML (FLAML, xgboost): CV 0.895 / Test 0.842

자세한 분석과 결론은 제출 보고서(PDF)에 있습니다.
