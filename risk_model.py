"""Mission 23에서 선택된 랜덤 포레스트를 같은 고객 표본으로 복원한다."""

from pathlib import Path

import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline

from preprocessing import FEATURES, make_preprocessor

ROOT = Path(__file__).resolve().parent
DATA_PATH = ROOT / "finance_data.csv"
RESULTS = ROOT / "results"
SEED = 42
THRESHOLD = 0.5


def load_data():
    """원본 행 순서를 보존한다. 인덱스는 분석 사이에서 고객을 연결하는 키다."""
    return pd.read_csv(DATA_PATH)


def fit_forest(data):
    """A5-1의 최적 설정으로 학습하고, 파이프라인과 별도 테스트 표본을 반환한다."""
    train, test = train_test_split(
        data[FEATURES], test_size=0.2, stratify=data["is_overdue"], random_state=SEED
    )
    forest = RandomForestClassifier(
        n_estimators=64, max_depth=None, min_samples_leaf=4,
        class_weight="balanced", random_state=SEED,
    )
    model = make_pipeline(make_preprocessor(), forest)
    model.fit(train, data.loc[train.index, "is_overdue"])
    return model, test
