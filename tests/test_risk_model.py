import hashlib
import unittest

import numpy as np
from sklearn.metrics import confusion_matrix, roc_auc_score

from risk_model import DATA_PATH, FEATURES, fit_forest, load_data


class UpstreamModelTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = load_data()
        cls.model, cls.test = fit_forest(cls.data)

    def test_original_csv_and_six_features(self):
        # 파일 해시로 A5-1 원본과 일치하는지 확인하고, 시험 고객의 입력에 두 정답 열이 섞이지 않았는지 검사한다.
        digest = hashlib.sha256(DATA_PATH.read_bytes()).hexdigest()
        self.assertEqual(digest, "4ddf83dd154ee23bb2374a2bbc1aa56d537ef7ad5114c2f162078756542fe1a2")
        self.assertEqual(self.data.shape, (10000, 8))
        self.assertEqual(set(FEATURES), set(self.data) - {"credit_score", "is_overdue"})
        self.assertEqual(list(self.test.columns), FEATURES)

    def test_forest_reproduces_mission_23(self):
        # 혼동 행렬과 AUC는 전체 시험 표본을, 첫 고객의 행 번호와 확률은 개별 예측의 재현 여부를 확인한다.
        scores = self.model.predict_proba(self.test)[:, 1]
        y = self.data.loc[self.test.index, "is_overdue"]
        self.assertEqual(len(y), 2000)
        self.assertEqual(confusion_matrix(y, scores >= 0.5).tolist(), [[1624, 136], [51, 189]])
        self.assertAlmostEqual(roc_auc_score(y, scores), 0.9399621212121213)
        self.assertEqual(self.test.index[0], 5911)
        self.assertAlmostEqual(scores[0], 0.12637221184540212)
        self.assertTrue(np.isfinite(scores).all())
