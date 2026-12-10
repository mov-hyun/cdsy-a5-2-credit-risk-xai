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
        digest = hashlib.sha256(DATA_PATH.read_bytes()).hexdigest()
        self.assertEqual(digest, "4ddf83dd154ee23bb2374a2bbc1aa56d537ef7ad5114c2f162078756542fe1a2")
        self.assertEqual(self.data.shape, (10000, 8))
        self.assertEqual(set(FEATURES), set(self.data) - {"credit_score", "is_overdue"})
        self.assertEqual(list(self.test.columns), FEATURES)

    def test_forest_reproduces_mission_23(self):
        scores = self.model.predict_proba(self.test)[:, 1]
        y = self.data.loc[self.test.index, "is_overdue"]
        self.assertEqual(len(y), 2000)
        self.assertEqual(confusion_matrix(y, scores >= 0.5).tolist(), [[1624, 136], [51, 189]])
        self.assertAlmostEqual(roc_auc_score(y, scores), 0.9399621212121213)
        self.assertEqual(self.test.index[0], 5911)
        self.assertAlmostEqual(scores[0], 0.12637221184540212)
        self.assertTrue(np.isfinite(scores).all())
