"""회귀·분류 모델이 공통으로 사용하는 고객 변수 전처리."""

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


FEATURES = [
    "age", "annual_income", "spending_score", "debt_ratio",
    "credit_card_count", "overdue_count_6m",
]


class OverdueBand(TransformerMixin, BaseEstimator):
    """최근 6개월 연체 횟수를 0회, 1회, 반복 연체로 구분한다."""

    def fit(self, X, y=None):
        self.feature_names_in_ = np.asarray(X.columns, dtype=object)
        return self

    def transform(self, X):
        # 허용한 원본 열만 복사해 두 타깃이 들어올 가능성을 차단한다.
        frame = X.loc[:, FEATURES].copy()
        # 횟수와 구간을 함께 보존한다. 횟수가 비어 있으면 구간도 결측으로 두고 뒤에서 대치한다.
        frame["overdue_band"] = pd.cut(
            frame["overdue_count_6m"],
            bins=[-np.inf, 0, 1, np.inf],
            labels=["none", "once", "repeated"],
        ).astype(object)
        return frame

    def get_feature_names_out(self, input_features=None):
        return np.asarray([*FEATURES, "overdue_band"], dtype=object)


def make_preprocessor():
    # 교차검증에서 모델과 함께 폴드마다 새로 적합한다. 검증·테스트 행에는 학습한 통계만 적용한다.
    # 소득과 카드 수처럼 단위가 다른 열을 표준화해야 회귀 계수에 걸리는 규제를 같은 척도에서 비교할 수 있다.
    numeric = Pipeline([
        ("impute", SimpleImputer(strategy="median")),
        ("scale", StandardScaler()),
    ])
    # 훈련에서 본 구간마다 원-핫 열을 만든다. 새로운 구간이 들어오면 이 열들이 모두 0이 된다.
    categorical = Pipeline([
        ("impute", SimpleImputer(strategy="most_frequent")),
        ("encode", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
    ])
    # 모델 입력은 표준화된 원본 여섯 열을 먼저 놓고 연체 구간의 원-핫 열을 오른쪽에 붙인다.
    columns = ColumnTransformer([
        ("numeric", numeric, FEATURES),
        ("categorical", categorical, ["overdue_band"]),
    ], verbose_feature_names_out=False)
    return Pipeline([("derive", OverdueBand()), ("columns", columns)])
