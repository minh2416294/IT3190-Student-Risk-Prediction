"""
Stage 2 unit tests for src/predictor.py.
Covers:
1. Loading & caching all 5 exported .joblib models.
2. Predicting on all 6 real sample student profiles (Green, Amber, Red) across all 5 models.
3. Exact consistency check vs direct joblib.load() Pipeline calls.
4. Input validation errors: missing column, extra column, missing/None/NaN value,
   invalid string/bool type, non-integer for int column, out-of-range values, invalid model name.
"""

import unittest

import joblib
import numpy as np
import pandas as pd

from src.config import CLASS_NAMES, FEATURE_COLS_32, ID_TO_LABEL, MODEL_FILES, MODELS_DIR
from src.predictor import (
    InputValidationError,
    ModelNotFoundError,
    clear_model_cache,
    get_available_models,
    load_all_models,
    load_model,
    load_sample_students,
    predict_batch,
    predict_student,
)


class TestPredictorStage2(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        clear_model_cache()
        cls.samples_payload = load_sample_students()
        cls.samples = cls.samples_payload["samples"]
        cls.model_names = get_available_models()

    def test_01_load_and_cache_all_5_models(self):
        self.assertEqual(len(self.model_names), 5)
        loaded = load_all_models(use_cache=True)
        self.assertEqual(set(loaded.keys()), set(MODEL_FILES.keys()))
        # Verify cache returns exact same object instance
        for name in self.model_names:
            self.assertIs(load_model(name, use_cache=True), loaded[name])

    def test_02_unknown_model_raises(self):
        with self.assertRaises(ModelNotFoundError):
            load_model("UnknownModel-99")

    def test_03_predict_6_samples_all_5_models_and_match_direct_pipeline(self):
        self.assertEqual(len(self.samples), 6)
        sample_dicts = [s["features"] for s in self.samples]
        raw_df = pd.DataFrame(sample_dicts)[FEATURE_COLS_32]

        for model_name in self.model_names:
            direct_pipe = joblib.load(MODELS_DIR / MODEL_FILES[model_name])
            direct_preds = direct_pipe.predict(raw_df)
            direct_probas = direct_pipe.predict_proba(raw_df)

            # Single-record API
            for idx, sample in enumerate(self.samples):
                res = predict_student(sample["features"], model_name=model_name)
                self.assertEqual(res["model_name"], model_name)
                self.assertIn(res["predicted_class_id"], (0, 1, 2))
                self.assertIn(res["predicted_label"], CLASS_NAMES)
                self.assertEqual(res["predicted_class_id"], int(direct_preds[idx]))
                self.assertEqual(res["predicted_label"], ID_TO_LABEL[int(direct_preds[idx])])

                probs = res["probabilities"]
                self.assertEqual(list(probs.keys()), CLASS_NAMES)
                self.assertAlmostEqual(sum(probs.values()), 1.0, places=6)
                for c_idx, cname in enumerate(CLASS_NAMES):
                    self.assertAlmostEqual(probs[cname], float(direct_probas[idx, c_idx]), places=7)

            # Batch API
            batch_res = predict_batch(sample_dicts, model_name=model_name)
            self.assertEqual(len(batch_res), 6)
            for idx, r in enumerate(batch_res):
                self.assertEqual(r["predicted_class_id"], int(direct_preds[idx]))

    def test_04_missing_column_rejected(self):
        bad = dict(self.samples[0]["features"])
        del bad["gpa_score_avg"]
        with self.assertRaises(InputValidationError) as ctx:
            predict_student(bad)
        self.assertIn("thiếu", str(ctx.exception).lower())

    def test_05_extra_column_rejected(self):
        bad = dict(self.samples[0]["features"])
        bad["needs_help_score"] = 0.85  # leakage column
        with self.assertRaises(InputValidationError) as ctx:
            predict_student(bad)
        self.assertIn("cột thừa", str(ctx.exception).lower())

    def test_06_missing_value_none_and_nan_rejected(self):
        bad_none = dict(self.samples[0]["features"])
        bad_none["pass_rate"] = None
        with self.assertRaises(InputValidationError):
            predict_student(bad_none)

        bad_nan = dict(self.samples[0]["features"])
        bad_nan["burnout_score"] = float("nan")
        with self.assertRaises(InputValidationError):
            predict_student(bad_nan)

    def test_07_invalid_data_types_rejected(self):
        # String instead of number
        bad_str = dict(self.samples[0]["features"])
        bad_str["gpa_score_avg"] = "abc"
        with self.assertRaises(InputValidationError):
            predict_student(bad_str)

        # Boolean instead of 0/1 int
        bad_bool = dict(self.samples[0]["features"])
        bad_bool["scholarship_holder"] = True
        with self.assertRaises(InputValidationError):
            predict_student(bad_bool)

        # Non-integer float for integer column
        bad_float_int = dict(self.samples[0]["features"])
        bad_float_int["age"] = 21.5
        with self.assertRaises(InputValidationError):
            predict_student(bad_float_int)

    def test_08_out_of_range_values_rejected(self):
        # Invalid gender code
        bad_gender = dict(self.samples[0]["features"])
        bad_gender["gender_encoded"] = 5
        with self.assertRaises(InputValidationError):
            predict_student(bad_gender)

        # Invalid binary flag
        bad_bin = dict(self.samples[0]["features"])
        bad_bin["tuition_up_to_date"] = 2
        with self.assertRaises(InputValidationError):
            predict_student(bad_bin)

        # pass_rate > 1.0
        bad_pass = dict(self.samples[0]["features"])
        bad_pass["pass_rate"] = 1.5
        with self.assertRaises(InputValidationError):
            predict_student(bad_pass)

        # stress_level_scale > 10
        bad_stress = dict(self.samples[0]["features"])
        bad_stress["stress_level_scale"] = 12.0
        with self.assertRaises(InputValidationError):
            predict_student(bad_stress)

    def test_09_shuffled_key_order_still_matches_exact_pipeline(self):
        """Even if caller passes dict with reversed key order, predictor aligns columns to FEATURE_COLS_32."""
        sample = self.samples[2]["features"]  # Amber typical
        reversed_dict = {k: sample[k] for k in reversed(FEATURE_COLS_32)}
        res_normal = predict_student(sample, model_name="HistGBDT (HGB-4)")
        res_reversed = predict_student(reversed_dict, model_name="HistGBDT (HGB-4)")
        self.assertEqual(res_normal["predicted_class_id"], res_reversed["predicted_class_id"])
        for cname in CLASS_NAMES:
            self.assertAlmostEqual(
                res_normal["probabilities"][cname], res_reversed["probabilities"][cname], places=10
            )


if __name__ == "__main__":
    unittest.main(verbosity=2)
