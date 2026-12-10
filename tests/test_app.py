import unittest
from pathlib import Path

from streamlit.testing.v1 import AppTest


class DashboardTests(unittest.TestCase):
    def test_presets_and_manual_edit_recalculate_the_decision(self):
        # 대표 고객을 바꾸면 판정이 바뀌고, 같은 고객의 소득만 수정해도 확률과 기여도 표를 다시 계산해야 한다.
        app = AppTest.from_file(str(Path(__file__).resolve().parents[1] / "app.py")).run(timeout=30)
        self.assertFalse(app.exception)
        self.assertEqual([m.value for m in app.metric], ["0.00%", "승인"])
        app.selectbox[0].select_index(3).run(timeout=30)
        self.assertFalse(app.exception)
        self.assertEqual([m.value for m in app.metric], ["52.86%", "거절"])
        next(w for w in app.number_input if "연 소득" in w.label).set_value(12000).run(timeout=30)
        self.assertFalse(app.exception)
        self.assertEqual(app.metric[1].value, "승인")
        self.assertEqual(len(app.dataframe[0].value), 6)
