import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

from analysis_clustering import run_clustering
from risk_model import FEATURES, load_data


class ClusteringTests(unittest.TestCase):
    def test_membership_uses_only_original_features(self):
        data = load_data().sample(180, random_state=7)
        with TemporaryDirectory() as tmp:
            out = Path(tmp)
            first = run_clustering(data, out)
            members = pd.read_csv(out / "members.csv", index_col="source_row")
            profile = pd.read_csv(out / "profiles.csv", index_col="cluster")
            candidates = pd.read_csv(out / "k_selection.csv")
            self.assertEqual(first["k"], candidates.loc[candidates.silhouette.idxmax(), "k"])
            self.assertEqual(profile.customers.sum(), len(data))
            self.assertTrue(members.index.equals(data.index))
            self.assertTrue((members.distance >= 0).all())
            np.testing.assert_allclose(profile[FEATURES], data[FEATURES].groupby(members.cluster).mean())
            self.assertLessEqual(sum(first["explained_variance"]), 1)
            self.assertEqual(first["comparison"]["sample_size"], len(data))
            # 원단위 제곱거리 기여율을 소표본의 모든 고객 쌍으로 직접 검산한다.
            raw = data[FEATURES].to_numpy()
            squared = ((raw[:, None, :] - raw[None, :, :]) ** 2).sum(axis=(0, 1))
            shares = first["scaling"]["raw_squared_distance_share"]
            np.testing.assert_allclose([shares[f] for f in FEATURES], squared / squared.sum())
            self.assertEqual(sum(p["customers"] for p in first["scaling"]["raw_profiles"]), len(data))
            axes = pd.DataFrame(first["pca_coefficients"])[FEATURES].to_numpy()
            np.testing.assert_allclose(axes @ axes.T, np.eye(2), atol=1e-12)
            # 입력 여섯 열은 그대로 두고 정답만 바꿔서, 군집 배정과 중심까지의 거리에 정답이 쓰이지 않았는지 확인한다.
            run_clustering(data.assign(credit_score=0, is_overdue=1), out)
            pd.testing.assert_frame_equal(members, pd.read_csv(out / "members.csv", index_col="source_row"))
            self.assertEqual(json.loads((out / "clustering.json").read_text())["k"], first["k"])
