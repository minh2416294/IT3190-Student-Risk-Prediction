"""
Feature Engineering and two-branch Pipeline builder.
Exact reproduction of StudentFeatureEngineer and build_model_pipeline
from notebook25afb1311a.ipynb (Chapter 2) so saved .joblib pipelines can
be cleanly imported and unpickled from any script or Streamlit app.
"""

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.metrics import confusion_matrix
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.config import BINARY_FLAG_COLS, NOMINAL_COLS


class StudentFeatureEngineer(BaseEstimator, TransformerMixin):
    """Exact copy of StudentFeatureEngineer from notebook25afb1311a.ipynb."""

    def __init__(self, drop_multicollinear: bool = False, eng_trend_quantile: float = 0.995):
        self.drop_multicollinear = drop_multicollinear
        self.eng_trend_quantile = eng_trend_quantile

    def fit(self, X: pd.DataFrame, y=None):
        if "engagement_trend" in X.columns:
            self.eng_trend_cap_ = float(X["engagement_trend"].quantile(self.eng_trend_quantile))
        else:
            self.eng_trend_cap_ = 10.0
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        d = X.copy()

        # (a) Signed log1p for submission_lateness_days on a single axis (Eq. 2.1)
        if "submission_lateness_days" in d.columns:
            x_lat = d["submission_lateness_days"]
            d["submission_lateness_slog"] = np.sign(x_lat) * np.log1p(np.abs(x_lat))

        # (b) 99.5% quantile cap learned on training set + signed log1p (Eq. 2.2 - 2.3)
        if "engagement_trend" in d.columns:
            x_clip = np.minimum(d["engagement_trend"], self.eng_trend_cap_)
            d["engagement_trend_slog"] = np.sign(x_clip) * np.log1p(np.abs(x_clip))
        if "longest_inactivity_gap_days" in d.columns:
            d["inactivity_log"] = np.log1p(np.maximum(d["longest_inactivity_gap_days"], 0.0))

        # (c) 9 interaction features (Table 2.2)
        if {"anxiety_score", "depression_score", "burnout_score"}.issubset(d.columns):
            d["psych_distress_index"] = (
                d["anxiety_score"] + d["depression_score"] + d["burnout_score"]
            )
        if {"burnout_score", "sleep_hours_per_day"}.issubset(d.columns):
            d["burnout_sleep_ratio"] = d["burnout_score"] / (d["sleep_hours_per_day"] + 0.5)
        if {"academic_pressure_score", "social_support_score"}.issubset(d.columns):
            d["pressure_support_ratio"] = d["academic_pressure_score"] / (
                d["social_support_score"] + 1.0
            )
        if {"tuition_up_to_date", "scholarship_holder", "socioeconomic_deprivation_index"}.issubset(
            d.columns
        ):
            d["financial_vulnerability"] = (
                (1.0 - d["tuition_up_to_date"])
                + (1.0 - d["scholarship_holder"])
                + (d["socioeconomic_deprivation_index"] / 10.0)
            )
        if {"missed_submissions_count", "submission_lateness_days"}.issubset(d.columns):
            d["submission_risk"] = d["missed_submissions_count"] * np.log1p(
                np.maximum(d["submission_lateness_days"], 0.0)
            )
        if {"lms_engagement_score", "lms_active_days_ratio"}.issubset(d.columns):
            d["lms_cramming_ratio"] = d["lms_engagement_score"] / (
                d["lms_active_days_ratio"] * 100.0 + 1.0
            )
        if {"gpa_score_avg", "first_assessment_score"}.issubset(d.columns):
            d["grade_trajectory_gap"] = d["gpa_score_avg"] - d["first_assessment_score"]
        if {"gpa_score_avg", "study_hours_per_week"}.issubset(d.columns):
            d["study_efficiency"] = d["gpa_score_avg"] / (d["study_hours_per_week"] + 1.0)
        if "gpa_score_trend" in d.columns:
            d["is_gpa_dropping"] = (d["gpa_score_trend"] < 0).astype(int)

        drop_cols = ["submission_lateness_days", "engagement_trend"]
        if self.drop_multicollinear:
            drop_cols += ["lms_engagement_score", "first_assessment_score"]
        return d.drop(columns=[c for c in drop_cols if c in d.columns])


def build_model_pipeline(model_estimator, family: str = "tree", ref_df: pd.DataFrame = None) -> Pipeline:
    """
    Exact reproduction of build_model_pipeline from notebook25afb1311a.ipynb:
    - family == 'linear_nn': 40 cols after FE -> 42 features (Z-score + One-Hot)
    - family == 'tree'     : 42 cols after FE -> 44 features (raw scale + One-Hot)
    """
    if ref_df is None:
        raise ValueError("ref_df must be provided to determine post-FE column lists.")

    drop_mc = family == "linear_nn"
    sample = StudentFeatureEngineer(drop_multicollinear=drop_mc).fit_transform(ref_df.head(200))
    bin_cols = [c for c in BINARY_FLAG_COLS if c in sample.columns]
    nom_cols = [c for c in NOMINAL_COLS if c in sample.columns]
    cont_cols = [c for c in sample.columns if c not in bin_cols + nom_cols]

    cont_tr = (
        Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler())])
        if family == "linear_nn"
        else SimpleImputer(strategy="median")
    )
    prep = ColumnTransformer(
        [
            ("cont", cont_tr, cont_cols),
            ("bin", SimpleImputer(strategy="most_frequent"), bin_cols),
            (
                "nom",
                Pipeline(
                    [
                        ("imp", SimpleImputer(strategy="most_frequent")),
                        (
                            "ohe",
                            OneHotEncoder(
                                drop="if_binary", handle_unknown="ignore", sparse_output=False
                            ),
                        ),
                    ]
                ),
                nom_cols,
            ),
        ]
    )
    return Pipeline(
        [
            ("fe", StudentFeatureEngineer(drop_multicollinear=drop_mc)),
            ("prep", prep),
            ("model", model_estimator),
        ]
    )


def compute_risk_miss_stats(y_true, y_pred) -> dict:
    """Exact copy of compute_risk_miss_stats from notebook25afb1311a.ipynb."""
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1, 2])
    n_amber, n_red = int(cm[1].sum()), int(cm[2].sum())
    miss_amber, miss_red = int(cm[1, 0]), int(cm[2, 0])
    miss_total = miss_amber + miss_red
    return {
        "amber_to_green_count": miss_amber,
        "amber_to_green_pct": round(miss_amber / n_amber * 100.0, 4) if n_amber > 0 else 0.0,
        "red_to_green_count": miss_red,
        "red_to_green_pct": round(miss_red / n_red * 100.0, 4) if n_red > 0 else 0.0,
        "risk_to_green_count": miss_total,
        "risk_to_green_pct": round(miss_total / (n_amber + n_red) * 100.0, 4)
        if (n_amber + n_red) > 0
        else 0.0,
    }
