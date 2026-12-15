"""
Shared configuration, feature schema, label mappings, and report reference metrics
for IT3190 Group 8 — Student Early Stress Detection.
Synchronized 100% with notebook25afb1311a.ipynb and BTL_IT3190_Nhom8.pdf.
"""

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_PATH = PROJECT_ROOT / "final_student_dataset.csv"
DATA_DICT_PATH = PROJECT_ROOT / "data_dictionary.csv"
ARTIFACTS_DIR = PROJECT_ROOT / "artifacts"
MODELS_DIR = ARTIFACTS_DIR / "models"
METRICS_PATH = ARTIFACTS_DIR / "model_metrics.json"
SAMPLES_PATH = ARTIFACTS_DIR / "sample_students.json"

SEED = 42

TARGET_COL = "needs_help_band"
LEAKAGE_COLS = ["at_risk", "stress_level_3class", "final_score_pct", "needs_help_score"]
META_COLS = ["student_id", "source_dataset"]

# Exact 32 raw input features in the exact column order of final_student_dataset.csv
FEATURE_COLS_32 = [
    "age",
    "gender_encoded",
    "disability_flag",
    "international_student",
    "first_generation",
    "socioeconomic_deprivation_index",
    "scholarship_holder",
    "tuition_up_to_date",
    "admission_grade",
    "prior_qualification_grade",
    "prior_attempts",
    "gpa_score_avg",
    "gpa_score_trend",
    "pass_rate",
    "first_assessment_score",
    "study_hours_per_week",
    "study_load",
    "attendance_rate",
    "lms_engagement_score",
    "lms_active_days_ratio",
    "engagement_trend",
    "longest_inactivity_gap_days",
    "submission_lateness_days",
    "missed_submissions_count",
    "stress_level_scale",
    "anxiety_score",
    "depression_score",
    "burnout_score",
    "sleep_hours_per_day",
    "social_support_score",
    "academic_pressure_score",
    "extracurricular_participation",
]

INT_FEATURE_COLS = {
    "age",
    "gender_encoded",
    "disability_flag",
    "international_student",
    "first_generation",
    "scholarship_holder",
    "tuition_up_to_date",
    "prior_attempts",
    "longest_inactivity_gap_days",
    "missed_submissions_count",
    "extracurricular_participation",
}

BINARY_FLAG_COLS = [
    "disability_flag",
    "international_student",
    "first_generation",
    "scholarship_holder",
    "tuition_up_to_date",
    "extracurricular_participation",
    "is_gpa_dropping",
]

NOMINAL_COLS = ["gender_encoded"]

LABEL_MAP = {"Green": 0, "Amber": 1, "Red": 2}
ID_TO_LABEL = {0: "Green", 1: "Amber", 2: "Red"}
CLASS_NAMES = ["Green", "Amber", "Red"]

LIGHT_WEIGHTS = {0: 1.0, 1: 1.35, 2: 1.05}

MODEL_FILES = {
    "HistGBDT (HGB-4)": "histgbdt.joblib",
    "Random Forest (RF-3)": "random_forest.joblib",
    "ANN (ANN-3)": "ann.joblib",
    "Decision Tree (balanced)": "decision_tree.joblib",
    "Logistic Regression": "logistic_regression.joblib",
}

# Reference results strictly from BTL_IT3190_Nhom8.pdf (Table 4.1, Table 4.2 & Fig 4.2)
REPORT_REFERENCE_METRICS = {
    "HistGBDT (HGB-4)": {
        "val_macro_f1": 0.9362,
        "test_accuracy": 0.9382,
        "test_macro_f1": 0.9348,
        "f1_green": 0.9482,
        "f1_amber": 0.9297,
        "f1_red": 0.9264,
        "recall_amber_pct": 92.75,
        "recall_red_pct": 91.60,
        "missed_risk_pct": 6.71,
        "macro_roc_auc": 0.9917,
        "report_fit_sec": 42.3,
    },
    "Random Forest (RF-3)": {
        "val_macro_f1": 0.9338,
        "test_accuracy": 0.9360,
        "test_macro_f1": 0.9323,
        "f1_green": 0.9466,
        "f1_amber": 0.9267,
        "f1_red": 0.9236,
        "recall_amber_pct": 91.88,
        "recall_red_pct": 91.10,
        "missed_risk_pct": 7.20,
        "macro_roc_auc": 0.9908,
        "report_fit_sec": 63.8,
    },
    "ANN (ANN-3)": {
        "val_macro_f1": 0.9325,
        "test_accuracy": 0.9364,
        "test_macro_f1": 0.9311,
        "f1_green": 0.9470,
        "f1_amber": 0.9211,
        "f1_red": 0.9253,
        "recall_amber_pct": 90.08,
        "recall_red_pct": 91.98,
        "missed_risk_pct": 6.71,
        "macro_roc_auc": 0.9912,
        "report_fit_sec": 55.6,
    },
    "Decision Tree (balanced)": {
        "val_macro_f1": 0.9122,
        "test_accuracy": 0.9187,
        "test_macro_f1": 0.9129,
        "f1_green": 0.9318,
        "f1_amber": 0.9023,
        "f1_red": 0.9048,
        "missed_risk_pct": 7.27,
        "macro_roc_auc": 0.9598,
        "report_fit_sec": 11.2,
    },
    "Logistic Regression": {
        "val_macro_f1": 0.8916,
        "test_accuracy": 0.9137,
        "test_macro_f1": 0.8888,
        "f1_green": 0.9282,
        "f1_amber": 0.8296,
        "f1_red": 0.9086,
        "missed_risk_pct": 10.17,
        "macro_roc_auc": 0.9742,
        "report_fit_sec": 9.0,
    },
}

# Action recommendations strictly from BTL_IT3190_Nhom8.pdf (Table 5.1, page 53)
ACTION_RECOMMENDATIONS = {
    "Green": {
        "title": "Green (0) — An toàn / Ổn định",
        "typical_profile": "Tỷ lệ qua môn cao (> 80%), chuyên cần đều, giấc ngủ và trạng thái tâm lý ổn định.",
        "action": "Không can thiệp làm phiền; duy trì cung cấp tài liệu tự học và thông báo học vụ định kỳ trên LMS.",
        "unit": "Hệ thống LMS tự động",
    },
    "Amber": {
        "title": "Amber (1) — Cảnh báo sớm",
        "typical_profile": "Điểm bài kiểm tra chớm tụt so với đầu kỳ, dấu hiệu học dồn trên LMS, thiếu ngủ và điểm kiệt sức tăng cao.",
        "action": "Gửi tin nhắn/email hỏi thăm cá nhân hóa; nhắc lịch hạn nộp bài; gợi ý tham gia nhóm sinh viên hỗ trợ học tập hoặc điều chỉnh kế hoạch ôn tập.",
        "unit": "Giảng viên cố vấn học tập / Ban cán sự lớp",
    },
    "Red": {
        "title": "Red (2) — Nguy cơ cao",
        "typical_profile": "Tỷ lệ qua môn thấp (< 50%), bỏ nộp nhiều bài, gián đoạn LMS dài ngày kèm mức căng thẳng, lo âu cao.",
        "action": "Mời trao đổi riêng 1-1 (bảo mật thông tin); kết nối phòng tham vấn tâm lý sinh viên; tư vấn giảm tải học phần hoặc hỗ trợ gia hạn học phí.",
        "unit": "Cố vấn học tập, Phòng Công tác SV & Tổ tư vấn tâm lý",
    },
}
