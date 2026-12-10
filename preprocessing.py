"""회귀·분류 모델이 공통으로 사용하는 고객 변수 전처리."""

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


# 군집화·분류·SHAP·대시보드가 공유하는 입력 순서다. 두 타깃은 이 목록에서 제외한다.
FEATURES = [
    "age", "annual_income", "spending_score", "debt_ratio",
    "credit_card_count", "overdue_count_6m",
]


class OverdueBand(TransformerMixin, BaseEstimator):
    """최근 6개월 연체 횟수를 0회, 1회, 반복 연체로 구분한다."""

    def fit(self, X, y=None):
        # 구간 경계는 0회와 1회로 고정되어 있어, 적합 단계에서는 입력 열 이름만 기록한다.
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
        # 다음 변환기가 원본 여섯 열과 새로 만든 연체 구간 열을 이름으로 구분할 수 있게 한다.
        return np.asarray([*FEATURES, "overdue_band"], dtype=object)


def make_preprocessor():
    # A5-1의 모델 입력을 재현한다. 숫자 결측값은 학습 표본의 중앙값으로 채우고,
    # 시험 고객과 대시보드 입력에도 학습 때 구한 평균과 표준편차를 적용한다.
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
