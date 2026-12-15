"""
Stage 3 UI tests for app.py using streamlit.testing.v1.AppTest.
Verifies:
- Clean app startup with zero exceptions.
- Switching across all 5 models and running Predict.
- Loading Green, Amber, Red sample profiles and verifying predicted label & probabilities.
- Manual feature editing + Predict + Reset to defaults.
"""

import unittest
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

        samples = load_sample_students()["samples"]
        # Pick 1 typical profile for each class: Green, Amber, Red
        targets = [
            ("Hồ sơ mẫu Green điển hình (từ tập Test)", "Green"),
            ("Hồ sơ mẫu Amber điển hình (từ tập Test)", "Amber"),
            ("Hồ sơ mẫu Red điển hình (từ tập Test)", "Red"),
        ]

        for sample_label, expected_cls in targets:
            # Select sample in sidebar selectbox[1] and click '📥 Nạp mẫu' (sidebar button[0])
            at.sidebar.selectbox[1].select(sample_label).run()
            at.sidebar.button[0].click().run()
            self.assertFalse(at.exception)

            # Click main '🚀 Dự đoán (Predict)' button
            at.button[0].click().run()
            self.assertFalse(at.exception)
            res = at.session_state["last_prediction"]
            self.assertEqual(res["predicted_label"], expected_cls)
            self.assertAlmostEqual(sum(res["probabilities"].values()), 1.0, places=6)

        # Test switching through all 5 models and predicting on the currently loaded Red profile
        for model_name in get_available_models():
            at.sidebar.selectbox[0].select(model_name).run()
            at.button[0].click().run()
            self.assertFalse(at.exception)
            res = at.session_state["last_prediction"]
            self.assertEqual(res["model_name"], model_name)
            self.assertIn(res["predicted_label"], CLASS_NAMES)
            self.assertAlmostEqual(sum(res["probabilities"].values()), 1.0, places=6)

    def test_03_manual_edit_and_reset_form(self):
        at = AppTest.from_file(APP_PATH, default_timeout=30)
        at.run()
        # Manually change a feature via session_state widget key & run Predict
        at.number_input(key="feat_stress_level_scale").set_value(9.5).run()
        at.number_input(key="feat_pass_rate").set_value(0.25).run()
        at.button[0].click().run()
        self.assertFalse(at.exception)
        self.assertIn("last_prediction", at.session_state)

        # Click Reset button in sidebar (button[1])
        at.sidebar.button[1].click().run()
        self.assertFalse(at.exception)
        self.assertNotIn("last_prediction", at.session_state)


if __name__ == "__main__":
    unittest.main(verbosity=2)
