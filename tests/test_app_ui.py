"""
Stage 3 UI tests for app.py using streamlit.testing.v1.AppTest.
Verifies:
- Clean app startup with zero exceptions.
- Switching across all 5 models and running Predict.
- Loading Green, Amber, Red sample profiles and verifying predicted label & probabilities.
- Manual GPA entry on Vietnam 4.0 scale (auto-converted to 0-100) + Predict.
"""

import unittest
from datetime import datetime, timedelta, timezone
from pathlib import Path
from streamlit.testing.v1 import AppTest

from src.config import CLASS_NAMES
from src.predictor import get_available_models, load_sample_students

APP_PATH = str(Path(__file__).resolve().parent.parent / "app.py")


class TestStreamlitAppStage3(unittest.TestCase):
    def test_01_app_loads_without_exception(self):
        at = AppTest.from_file(APP_PATH, default_timeout=30)
        at.run()
        self.assertFalse(at.exception, f"App raised exception: {at.exception}")

    def test_02_predict_all_5_models_and_3_sample_classes(self):
        at = AppTest.from_file(APP_PATH, default_timeout=30)
        at.run()
        self.assertFalse(at.exception)

        targets = [
            ("Hồ sơ mẫu Green điển hình (từ tập Test)", "Green"),
            ("Hồ sơ mẫu Amber điển hình (từ tập Test)", "Amber"),
            ("Hồ sơ mẫu Red điển hình (từ tập Test)", "Red"),
        ]

        for sample_label, expected_cls in targets:
            at.sidebar.selectbox[1].select(sample_label).run()
            at.sidebar.button[0].click().run()
            self.assertFalse(at.exception)

            at.button[0].click().run()
            self.assertFalse(at.exception)
            res = at.session_state["last_prediction"]
            self.assertEqual(res["predicted_label"], expected_cls)
            self.assertAlmostEqual(sum(res["probabilities"].values()), 1.0, places=6)

        for model_name in get_available_models():
            at.sidebar.selectbox[0].select(model_name).run()
            at.button[0].click().run()
            self.assertFalse(at.exception)
            res = at.session_state["last_prediction"]
            self.assertEqual(res["model_name"], model_name)
            self.assertIn(res["predicted_label"], CLASS_NAMES)
            self.assertAlmostEqual(sum(res["probabilities"].values()), 1.0, places=6)

    def test_03_gpa_scale_4_conversion_and_manual_predict(self):
        at = AppTest.from_file(APP_PATH, default_timeout=30)
        at.run()
        # Default mode is Vietnam 4.0 scale
        self.assertEqual(at.session_state["gpa_scale_mode"], "Thang 4.0 (Việt Nam)")

        # Enter GPA = 3.20 and GPA trend = -0.60 on 4.0 scale -> 80.0 and -15.0 on 100 scale
        at.number_input(key="feat_gpa_scale_4").set_value(3.20).run()
        self.assertAlmostEqual(float(at.session_state["feat_gpa_score_avg"]), 80.0, places=2)
        at.number_input(key="feat_gpa_trend_4").set_value(-0.60).run()
        self.assertAlmostEqual(float(at.session_state["feat_gpa_score_trend"]), -15.0, places=2)

        at.number_input(key="feat_stress_level_scale").set_value(9.5).run()
        at.number_input(key="feat_pass_rate").set_value(0.25).run()
        at.button[0].click().run()
        self.assertFalse(at.exception)
        self.assertEqual(at.session_state["prediction_count"], 1)
        first_res = at.session_state["last_prediction"]

        # Edit inputs again and click Predict a second time -> must recalculate cleanly
        at.number_input(key="feat_stress_level_scale").set_value(1.5).run()
        at.number_input(key="feat_burnout_score").set_value(2.0).run()
        at.number_input(key="feat_pass_rate").set_value(0.95).run()
        at.button[0].click().run()
        self.assertFalse(at.exception)
        self.assertEqual(at.session_state["prediction_count"], 2)
        second_res = at.session_state["last_prediction"]
        self.assertNotEqual(first_res["probabilities"], second_res["probabilities"])

    def test_04_predicted_at_is_vietnam_time(self):
        at = AppTest.from_file(APP_PATH, default_timeout=30)
        at.run()
        at.button[0].click().run()
        self.assertFalse(at.exception)

        shown = datetime.strptime(at.session_state["last_prediction"]["predicted_at"], "%H:%M:%S")
        vn_now = datetime.now(timezone(timedelta(hours=7)))
        shown_sec = shown.hour * 3600 + shown.minute * 60 + shown.second
        vn_sec = vn_now.hour * 3600 + vn_now.minute * 60 + vn_now.second
        gap = abs(vn_sec - shown_sec)
        self.assertLess(min(gap, 86400 - gap), 120)


if __name__ == "__main__":
    unittest.main(verbosity=2)
