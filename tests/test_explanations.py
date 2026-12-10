import unittest

import numpy as np
import pandas as pd

from analysis_shap import explain_customers, representatives
from risk_model import FEATURES, fit_forest, load_data


class ExplanationTests(unittest.TestCase):
    def test_ungrouped_and_grouped_predictions_agree_in_raw_units(self):
        # 파생된 연체 구간의 기여도를 원래 횟수에 합쳐도 입력값의 단위와 연체 확률이 보존되어야 한다.
        model, test = fit_forest(load_data())
        customers = test.iloc[:15]
        grouped, probabilities = explain_customers(model, customers)
        self.assertEqual(grouped.feature_names, FEATURES)
        np.testing.assert_array_equal(grouped.data, customers.to_numpy())
        pd.testing.assert_index_equal(probabilities.index, customers.index)
        np.testing.assert_array_equal(probabilities, model.predict_proba(customers)[:, 1])
        np.testing.assert_allclose(grouped.base_values + grouped.values.sum(axis=1),
                                   probabilities, atol=1e-9, rtol=0)

    def test_representatives_use_model_threshold_distance_and_source_row(self):
        # 중심 거리가 같은 두 승인 고객과 확률이 정확히 0.5인 고객을 넣어 동점·경계 처리 규칙을 확인한다.
        members = pd.DataFrame({"cluster": [1, 1, 1, 2], "distance": [0.2, 0.2, 0.3, 0.1]},
                               index=[52, 11, 96, 31])
        prob = pd.Series([0.49, 0.3, 0.5, 0.85], index=[52, 11, 96, 31])
        selected = representatives(members, prob)
        self.assertEqual(selected.sort_values(["cluster", "decision"]).source_row.tolist(), [11, 96, 31])
        self.assertEqual(selected.set_index("source_row").loc[96, "decision"], "declined")
