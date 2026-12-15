"""
Stage 2: Prediction layer (src/predictor.py) for IT3190 Group 8 Web Demo.
- Loads and caches all 5 exported .joblib Pipelines from artifacts/models/.
- Strictly validates 32 raw input features (names, types, missing/NaN, domain bounds)
  with user-friendly Vietnamese error messages.
- Passes the raw 32-column DataFrame directly into the Pipeline (no duplicate preprocessing).
"""

import json
import math
from typing import Any, Dict, List, Union

import joblib
import numpy as np
import pandas as pd

from src.config import (
    ACTION_RECOMMENDATIONS,
    CLASS_NAMES,
    FEATURE_COLS_32,
    ID_TO_LABEL,
    INT_FEATURE_COLS,
    METRICS_PATH,
    MODEL_FILES,
    MODELS_DIR,
    SAMPLES_PATH,
)

# In-memory cache: model_name -> fitted sklearn Pipeline
_MODEL_CACHE: Dict[str, Any] = {}

# Domain-valid bounds for the 32 raw input features (aligned with data_dictionary.csv & Table 1.1/1.3)
FEATURE_BOUNDS: Dict[str, tuple] = {
    "age": (10, 100),
    "gender_encoded": (0, 2),
    "disability_flag": (0, 1),
    "international_student": (0, 1),
    "first_generation": (0, 1),
    "socioeconomic_deprivation_index": (1.0, 10.0),
    "scholarship_holder": (0, 1),
    "tuition_up_to_date": (0, 1),
    "admission_grade": (0.0, 100.0),
    "prior_qualification_grade": (0.0, 100.0),
    "prior_attempts": (0, 20),
    "gpa_score_avg": (0.0, 100.0),
    "gpa_score_trend": (-100.0, 100.0),
    "pass_rate": (0.0, 1.0),
    "first_assessment_score": (0.0, 100.0),
    "study_hours_per_week": (0.0, 168.0),
    "study_load": (0.0, 200.0),
    "attendance_rate": (0.0, 100.0),
    "lms_engagement_score": (0.0, 100.0),
    "lms_active_days_ratio": (0.0, 1.0),
    "engagement_trend": (-1.0, 1000.0),
    "longest_inactivity_gap_days": (0, 365),
    "submission_lateness_days": (-365.0, 365.0),
    "missed_submissions_count": (0, 100),
    "stress_level_scale": (0.0, 10.0),
    "anxiety_score": (0.0, 10.0),
    "depression_score": (0.0, 10.0),
    "burnout_score": (0.0, 10.0),
    "sleep_hours_per_day": (0.0, 24.0),
    "social_support_score": (0.0, 10.0),
    "academic_pressure_score": (0.0, 10.0),
    "extracurricular_participation": (0, 1),
}

BINARY_INPUT_COLS = {
    "disability_flag",
    "international_student",
    "first_generation",
    "scholarship_holder",
    "tuition_up_to_date",
    "extracurricular_participation",
}


class InputValidationError(ValueError):
    """Lỗi dữ liệu đầu vào không hợp lệ kèm thông báo tiếng Việt dễ hiểu."""


class ModelNotFoundError(KeyError):
    """Lỗi khi yêu cầu tên mô hình không tồn tại hoặc thiếu file .joblib."""


def get_available_models() -> List[str]:
    """Trả về danh sách tên 5 mô hình chính thức theo thứ tự ưu tiên."""
    return list(MODEL_FILES.keys())


def clear_model_cache() -> None:
    """Xóa bộ nhớ đệm model (phục vụ kiểm thử hoặc giải phóng RAM)."""
    _MODEL_CACHE.clear()


def load_model(model_name: str, use_cache: bool = True):
    """
    Nạp Pipeline đã export từ artifacts/models/ và lưu vào bộ nhớ đệm.
    """
    if model_name not in MODEL_FILES:
        valid_str = ", ".join(MODEL_FILES.keys())
        raise ModelNotFoundError(
            f"Mô hình '{model_name}' không tồn tại. Các mô hình hợp lệ: {valid_str}."
        )

    if use_cache and model_name in _MODEL_CACHE:
        return _MODEL_CACHE[model_name]

    model_path = MODELS_DIR / MODEL_FILES[model_name]
    if not model_path.exists():
        raise FileNotFoundError(
            f"Không tìm thấy file model '{model_path.name}' trong thư mục artifacts/models/. "
            "Vui lòng chạy lại bước export model ở Giai đoạn 1."
        )

    pipeline = joblib.load(model_path)
    if use_cache:
        _MODEL_CACHE[model_name] = pipeline
    return pipeline


def load_all_models(use_cache: bool = True) -> Dict[str, Any]:
    """Nạp toàn bộ 5 mô hình vào cache và trả về từ điển {tên_mô_hình: Pipeline}."""
    return {name: load_model(name, use_cache=use_cache) for name in MODEL_FILES}


def load_model_metrics() -> Dict[str, Any]:
    """Đọc file artifacts/model_metrics.json."""
    if not METRICS_PATH.exists():
        raise FileNotFoundError("Không tìm thấy file artifacts/model_metrics.json.")
    with open(METRICS_PATH, "r", encoding="utf-8") as f:
        return json.load(f)


def load_sample_students() -> Dict[str, Any]:
    """Đọc file artifacts/sample_students.json."""
    if not SAMPLES_PATH.exists():
        raise FileNotFoundError("Không tìm thấy file artifacts/sample_students.json.")
    with open(SAMPLES_PATH, "r", encoding="utf-8") as f:
        return json.load(f)


def _validate_single_record(record: Dict[str, Any], row_idx: int = 0) -> Dict[str, Union[int, float]]:
    """
    Kiểm tra nghiêm ngặt một hồ sơ sinh viên gồm đúng 32 đặc trưng FEATURE_COLS_32.
    """
    if not isinstance(record, dict):
        raise InputValidationError(
            f"Hồ sơ thứ {row_idx + 1} phải có dạng từ điển (dict) ánh xạ tên đặc trưng -> giá trị."
        )

    input_keys = set(record.keys())
    expected_keys = set(FEATURE_COLS_32)

    missing_cols = [c for c in FEATURE_COLS_32 if c not in input_keys]
    extra_cols = sorted(input_keys - expected_keys)

    if missing_cols:
        preview = ", ".join(missing_cols[:5])
        more = f" (và {len(missing_cols) - 5} cột khác)" if len(missing_cols) > 5 else ""
        raise InputValidationError(
            f"Hồ sơ thứ {row_idx + 1} bị thiếu {len(missing_cols)} đặc trưng bắt buộc: {preview}{more}."
        )

    if extra_cols:
        preview = ", ".join(extra_cols[:5])
        more = f" (và {len(extra_cols) - 5} cột khác)" if len(extra_cols) > 5 else ""
        raise InputValidationError(
            f"Hồ sơ thứ {row_idx + 1} chứa {len(extra_cols)} cột thừa không thuộc 32 đặc trưng đầu vào: {preview}{more}."
        )

    cleaned: Dict[str, Union[int, float]] = {}
    for col in FEATURE_COLS_32:
        raw_val = record[col]

        # Kiểm tra thiếu giá trị (None / chuỗi rỗng / NaN)
        if raw_val is None or (isinstance(raw_val, str) and raw_val.strip() == ""):
            raise InputValidationError(
                f"Đặc trưng '{col}' (hồ sơ thứ {row_idx + 1}) đang bị thiếu giá trị."
            )

        # Từ chối kiểu bool (vì trong Python isinstance(True, int) == True)
        if isinstance(raw_val, bool):
            raise InputValidationError(
                f"Đặc trưng '{col}' không chấp nhận kiểu logic (True/False), vui lòng nhập số hợp lệ."
            )

        # Ép kiểu số
        try:
            num_val = float(raw_val)
        except (TypeError, ValueError) as exc:
            raise InputValidationError(
                f"Đặc trưng '{col}' có giá trị '{raw_val}' không phải là số hợp lệ."
            ) from exc

        if math.isnan(num_val) or math.isinf(num_val):
            raise InputValidationError(
                f"Đặc trưng '{col}' chứa giá trị không hợp lệ (NaN hoặc vô cực)."
            )

        # Kiểm tra kiểu số nguyên cho các cột nguyên
        if col in INT_FEATURE_COLS:
            if not float(num_val).is_integer():
                raise InputValidationError(
                    f"Đặc trưng '{col}' yêu cầu số nguyên, nhưng nhận được '{raw_val}'."
                )
            num_val = int(round(num_val))

        # Kiểm tra miền giá trị hợp lệ
        if col in BINARY_INPUT_COLS and num_val not in (0, 1):
            raise InputValidationError(
                f"Đặc trưng nhị phân '{col}' chỉ nhận giá trị 0 hoặc 1 (nhận được: {num_val})."
            )

        if col == "gender_encoded" and num_val not in (0, 1, 2):
            raise InputValidationError(
                f"Đặc trưng 'gender_encoded' chỉ nhận mã 0, 1 hoặc 2 (nhận được: {num_val})."
            )

        low, high = FEATURE_BOUNDS[col]
        if num_val < low or num_val > high:
            raise InputValidationError(
                f"Đặc trưng '{col}' có giá trị {num_val} nằm ngoài miền hợp lệ [{low}, {high}]."
            )

        cleaned[col] = num_val

    return cleaned


def validate_and_build_dataframe(
    data: Union[Dict[str, Any], List[Dict[str, Any]], pd.DataFrame]
) -> pd.DataFrame:
    """
    Validate đầu vào (1 hồ sơ dict, danh sách dict, hoặc DataFrame) và trả về
    pandas.DataFrame có đúng 32 cột theo thứ tự FEATURE_COLS_32.
    Không thực hiện bất kỳ bước Feature Engineering hay chuẩn hóa nào ở đây.
    """
    if isinstance(data, dict):
        records = [data]
    elif isinstance(data, list):
        if len(data) == 0:
            raise InputValidationError("Danh sách hồ sơ đầu vào đang rỗng.")
        records = data
    elif isinstance(data, pd.DataFrame):
        if len(data) == 0:
            raise InputValidationError("Bảng dữ liệu đầu vào (DataFrame) không có dòng nào.")
        # Kiểm tra cột trước trên cấp DataFrame
        input_cols = set(data.columns)
        expected_cols = set(FEATURE_COLS_32)
        missing = [c for c in FEATURE_COLS_32 if c not in input_cols]
        extra = sorted(input_cols - expected_cols)
        if missing:
            raise InputValidationError(
                f"DataFrame bị thiếu {len(missing)} cột bắt buộc: {', '.join(missing[:5])}."
            )
        if extra:
            raise InputValidationError(
                f"DataFrame chứa {len(extra)} cột thừa không hợp lệ: {', '.join(extra[:5])}."
            )
        records = data.to_dict(orient="records")
    else:
        raise InputValidationError(
            "Định dạng đầu vào không được hỗ trợ. Vui lòng truyền dict, list[dict] hoặc pandas DataFrame."
        )

    cleaned_records = [_validate_single_record(rec, idx) for idx, rec in enumerate(records)]
    df = pd.DataFrame(cleaned_records, columns=FEATURE_COLS_32)

    # Đảm bảo kiểu dữ liệu nhất quán với tập huấn luyện
    for col in FEATURE_COLS_32:
        if col in INT_FEATURE_COLS:
            df[col] = df[col].astype(np.int64)
        else:
            df[col] = df[col].astype(np.float64)

    return df


def predict_student(
    student_data: Union[Dict[str, Any], pd.DataFrame],
    model_name: str = "HistGBDT (HGB-4)",
) -> Dict[str, Any]:
    """
    Dự đoán mức cảnh báo cho một hồ sơ sinh viên bằng Pipeline đã lưu.
    Trả về tên mô hình, mã lớp, tên nhãn (Green/Amber/Red), xác suất 3 lớp và khuyến nghị.
    """
    df = validate_and_build_dataframe(student_data)
    if len(df) != 1:
        raise InputValidationError(
            f"Hàm predict_student chỉ nhận đúng 1 hồ sơ sinh viên (nhận được {len(df)} dòng). "
            "Hãy dùng predict_batch() cho nhiều hồ sơ."
        )

    pipeline = load_model(model_name, use_cache=True)
    pred_id = int(pipeline.predict(df)[0])
    proba_row = pipeline.predict_proba(df)[0]

    if pred_id not in ID_TO_LABEL:
        raise RuntimeError(f"Mô hình trả về mã lớp không hợp lệ: {pred_id}.")

    pred_label = ID_TO_LABEL[pred_id]
    probabilities = {CLASS_NAMES[i]: float(proba_row[i]) for i in range(3)}

    return {
        "model_name": model_name,
        "predicted_class_id": pred_id,
        "predicted_label": pred_label,
        "probabilities": probabilities,
        "recommendation": ACTION_RECOMMENDATIONS[pred_label],
    }


def predict_batch(
    records: Union[List[Dict[str, Any]], pd.DataFrame],
    model_name: str = "HistGBDT (HGB-4)",
) -> List[Dict[str, Any]]:
    """Dự đoán đồng loạt nhiều hồ sơ sinh viên."""
    df = validate_and_build_dataframe(records)
    pipeline = load_model(model_name, use_cache=True)

    pred_ids = pipeline.predict(df)
    probas = pipeline.predict_proba(df)

    results = []
    for i in range(len(df)):
        pid = int(pred_ids[i])
        plabel = ID_TO_LABEL[pid]
        results.append(
            {
                "model_name": model_name,
                "predicted_class_id": pid,
                "predicted_label": plabel,
                "probabilities": {CLASS_NAMES[c]: float(probas[i, c]) for c in range(3)},
                "recommendation": ACTION_RECOMMENDATIONS[plabel],
            }
        )
    return results
