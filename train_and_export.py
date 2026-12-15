"""
Stage 1: Retrain and export all 5 official ML Pipelines from notebook25afb1311a.ipynb,
generate artifacts/model_metrics.json and artifacts/sample_students.json,
and run independent post-export verification tests.
"""

import json
import platform
import time
import warnings
from datetime import datetime
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.base import clone
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.tree import DecisionTreeClassifier

from src.config import (
    ARTIFACTS_DIR,
    CLASS_NAMES,
    DATA_PATH,
    FEATURE_COLS_32,
    ID_TO_LABEL,
    INT_FEATURE_COLS,
    LABEL_MAP,
    LEAKAGE_COLS,
    LIGHT_WEIGHTS,
    META_COLS,
    METRICS_PATH,
    MODEL_FILES,
    MODELS_DIR,
    REPORT_REFERENCE_METRICS,
    SAMPLES_PATH,
    SEED,
    TARGET_COL,
)
from src.features import build_model_pipeline, compute_risk_miss_stats

warnings.filterwarnings("ignore")


def get_final_models_spec() -> dict:
    """Exact 5 final model configurations from notebook25afb1311a.ipynb (lines 930-952)."""
    return {
        "HistGBDT (HGB-4)": (
            HistGradientBoostingClassifier(
                max_iter=300,
                max_leaf_nodes=63,
                learning_rate=0.05,
                min_samples_leaf=50,
                l2_regularization=2.0,
                class_weight=LIGHT_WEIGHTS,
                early_stopping=True,
                random_state=SEED,
            ),
            "tree",
        ),
        "Random Forest (RF-3)": (
            RandomForestClassifier(
                n_estimators=150,
                max_depth=20,
                min_samples_leaf=2,
                class_weight="balanced",
                n_jobs=-1,
                random_state=SEED,
            ),
            "tree",
        ),
        "ANN (ANN-3)": (
            MLPClassifier(
                hidden_layer_sizes=(128, 64),
                activation="relu",
                solver="adam",
                alpha=1e-3,
                learning_rate_init=0.001,
                batch_size=256,
                max_iter=50,
                early_stopping=True,
                validation_fraction=0.1,
                n_iter_no_change=6,
                random_state=SEED,
            ),
            "linear_nn",
        ),
        "Decision Tree (balanced)": (
            DecisionTreeClassifier(
                max_depth=15,
                class_weight="balanced",
                random_state=SEED,
            ),
            "tree",
        ),
        "Logistic Regression": (
            LogisticRegression(
                max_iter=500,
                random_state=SEED,
            ),
            "linear_nn",
        ),
    }


def _to_native_record(row: pd.Series) -> dict:
    """Convert a 32-feature DataFrame row to JSON-serializable dict preserving int/float types."""
    rec = {}
    for col in FEATURE_COLS_32:
        val = row[col]
        if col in INT_FEATURE_COLS:
            rec[col] = int(round(float(val)))
        else:
            rec[col] = round(float(val), 4)
    return rec


def build_sample_students_payload(
    X_train_full: pd.DataFrame,
    X_test: pd.DataFrame,
    y_test: np.ndarray,
    hgb_proba: np.ndarray,
) -> dict:
    """
    Build artifacts/sample_students.json:
    - Real representative student profiles from X_test for Green (0), Amber (1), Red (2)
      (only the 32 raw input features, no leakage/target columns inside 'features').
    - Feature statistics (min, max, median/mode) computed on X_train_full for UI defaults.
    """
    samples = []
    # Pick 2 real profiles per class (1 high-confidence typical + 1 moderate/borderline)
    for cls_id, cls_name in enumerate(CLASS_NAMES):
        idx_cls = np.where(y_test == cls_id)[0]
        probs_cls = hgb_proba[idx_cls, cls_id]
        order = np.argsort(probs_cls)

        # High-confidence typical case (around 85th percentile of class probability)
        typical_pos = idx_cls[order[int(len(order) * 0.85)]]
        # Moderate/borderline case (around 35th percentile of class probability)
        border_pos = idx_cls[order[int(len(order) * 0.35)]]

        for tag, pos, desc in [
            (
                f"{cls_name.lower()}_typical",
                typical_pos,
                f"Hồ sơ mẫu {cls_name} điển hình (từ tập Test)",
            ),
            (
                f"{cls_name.lower()}_borderline",
                border_pos,
                f"Hồ sơ mẫu {cls_name} vùng cận ranh giới (từ tập Test)",
            ),
        ]:
            samples.append(
                {
                    "id": tag,
                    "label": desc,
                    "true_class_id": int(cls_id),
                    "true_class_name": cls_name,
                    "features": _to_native_record(X_test.iloc[pos]),
                }
            )

    feature_stats = {}
    for col in FEATURE_COLS_32:
        s = X_train_full[col]
        if col in INT_FEATURE_COLS:
            feature_stats[col] = {
                "dtype": "int",
                "min": int(s.min()),
                "max": int(s.max()),
                "default": int(s.mode().iloc[0]) if s.nunique() <= 10 else int(round(float(s.median()))),
                "median": int(round(float(s.median()))),
            }
        else:
            feature_stats[col] = {
                "dtype": "float",
                "min": round(float(s.min()), 4),
                "max": round(float(s.max()), 4),
                "default": round(float(s.median()), 4),
                "median": round(float(s.median()), 4),
            }

    return {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "feature_order": FEATURE_COLS_32,
        "samples": samples,
        "feature_stats_train_full": feature_stats,
    }


def verify_exported_models(
    final_fitted: dict,
    pre_export_preds: dict,
    pre_export_probas: dict,
    X_test: pd.DataFrame,
    samples_payload: dict,
) -> dict:
    """
    Independent post-export verification (all 9 checks in Stage 1 Section 7):
    1. Reload every .joblib from disk.
    2. Predict on X_test with reloaded model.
    3. Verify exact consistency vs pre-export Pipeline on X_test.
    4. Verify predict() values in {0, 1, 2}.
    5. Verify predict_proba() has 3 columns.
    6. Verify probability row sums ~ 1.0.
    7. Verify prediction on new 32-feature sample DataFrame.
    8. Verify behavior on missing column & invalid data type.
    9. Confirm all 5 models pass.
    """
    print("\n" + "=" * 72)
    print("KIỂM THỬ ĐỘC LẬP SAU KHI EXPORT (9 HẠNG MỤC)")
    print("=" * 72)

    sample_df = pd.DataFrame([s["features"] for s in samples_payload["samples"]])[FEATURE_COLS_32]
    verify_results = {}
    all_passed = True

    for name, filename in MODEL_FILES.items():
        model_path = MODELS_DIR / filename
        loaded_pipe = joblib.load(model_path)

        # Checks 2 & 3: Predict on full X_test and compare with pre-export
        loaded_pred = loaded_pipe.predict(X_test)
        loaded_prob = loaded_pipe.predict_proba(X_test)

        pred_exact_match = bool(np.array_equal(loaded_pred, pre_export_preds[name]))
        prob_max_diff = float(np.max(np.abs(loaded_prob - pre_export_probas[name])))
        prob_exact_match = bool(np.allclose(loaded_prob, pre_export_probas[name], atol=1e-7))

        # Checks 4, 5, 6: Valid labels, 3 proba columns, sum ~ 1
        valid_labels = bool(set(np.unique(loaded_pred)).issubset({0, 1, 2}))
        valid_proba_shape = bool(loaded_prob.shape == (len(X_test), 3))
        prob_sums = loaded_prob.sum(axis=1)
        valid_proba_sum = bool(np.allclose(prob_sums, 1.0, atol=1e-6))

        # Check 7: New 32-feature DataFrame (6 sample students)
        s_pred = loaded_pipe.predict(sample_df)
        s_prob = loaded_pipe.predict_proba(sample_df)
        sample_ok = bool(
            s_pred.shape == (len(sample_df),)
            and set(np.unique(s_pred)).issubset({0, 1, 2})
            and s_prob.shape == (len(sample_df), 3)
            and np.allclose(s_prob.sum(axis=1), 1.0, atol=1e-6)
        )

        # Check 8a: Missing column raises KeyError / ValueError
        missing_col_raised = False
        try:
            loaded_pipe.predict(sample_df.drop(columns=["gpa_score_avg"]))
        except Exception as exc:
            missing_col_raised = True
            missing_col_err = f"{type(exc).__name__}: {str(exc)[:100]}"
        else:
            missing_col_err = "NO_EXCEPTION"

        # Check 8b: Invalid string data type raises ValueError / TypeError
        bad_type_raised = False
        try:
            bad_df = sample_df.copy()
            bad_df["gpa_score_avg"] = "invalid_text"
            loaded_pipe.predict(bad_df)
        except Exception as exc:
            bad_type_raised = True
            bad_type_err = f"{type(exc).__name__}: {str(exc)[:100]}"
        else:
            bad_type_err = "NO_EXCEPTION"

        model_passed = all(
            [
                pred_exact_match,
                prob_exact_match,
                valid_labels,
                valid_proba_shape,
                valid_proba_sum,
                sample_ok,
                missing_col_raised,
                bad_type_raised,
            ]
        )
        all_passed = all_passed and model_passed

        verify_results[name] = {
            "passed": model_passed,
            "pred_exact_match_test": pred_exact_match,
            "prob_max_abs_diff_test": prob_max_diff,
            "valid_labels": valid_labels,
            "valid_proba_shape": valid_proba_shape,
            "valid_proba_sum": valid_proba_sum,
            "sample_6_students_ok": sample_ok,
            "sample_preds": [ID_TO_LABEL[int(x)] for x in s_pred],
            "missing_column_rejected": missing_col_raised,
            "missing_column_error": missing_col_err,
            "invalid_dtype_rejected": bad_type_raised,
            "invalid_dtype_error": bad_type_err,
        }
        status = "PASS" if model_passed else "FAIL"
        print(
            f"[{status}] {name:26s} | ExactMatch={pred_exact_match} (max_dP={prob_max_diff:.2e}) "
            f"| Samples={verify_results[name]['sample_preds']} "
            f"| MissingColErr={missing_col_raised} | BadTypeErr={bad_type_raised}"
        )

    print(f"\n==> TỔNG KẾT KIỂM THỬ 5/5 MÔ HÌNH: {'PASS TẤT CẢ' if all_passed else 'CÓ LỖI'}")
    return {"all_passed": all_passed, "per_model": verify_results}


def main():
    t_global = time.perf_counter()
    MODELS_DIR.mkdir(parents=True, exist_ok=True)

    print("=" * 72)
    print("GIAI ĐOẠN 1: HUẤN LUYỆN LẠI & EXPORT 5 PIPELINE (CHUẨN NOTEBOOK)")
    print("=" * 72)
    print(f"Python       : {platform.python_version()}")
    print(f"NumPy        : {np.__version__}")
    print(f"Pandas       : {pd.__version__}")
    print(f"Scikit-learn : {sklearn.__version__}")
    print(f"Joblib       : {joblib.__version__}")

    # 1. Exact data loading, cleaning, and stratified split from notebook25afb1311a.ipynb
    df_raw = pd.read_csv(DATA_PATH)
    df_clean = df_raw.drop(columns=LEAKAGE_COLS + META_COLS).copy()
    df_clean = df_clean.drop_duplicates(subset=FEATURE_COLS_32).reset_index(drop=True)

    X_all = df_clean[FEATURE_COLS_32]
    y_all = df_clean[TARGET_COL].astype(str).str.strip().map(LABEL_MAP).to_numpy(dtype=np.int64)

    X_train_full, X_test, y_train_full, y_test = train_test_split(
        X_all, y_all, test_size=0.20, random_state=SEED, stratify=y_all
    )
    print(
        f"\n[DATA] Raw: {len(df_raw):,} -> Clean: {len(df_clean):,} | "
        f"Train Full: {len(X_train_full):,} | Test: {len(X_test):,}"
    )
    assert len(df_clean) == 286987, f"Expected 286987 clean rows, got {len(df_clean)}"
    assert len(X_train_full) == 229589, f"Expected 229589 train_full rows, got {len(X_train_full)}"
    assert len(X_test) == 57398, f"Expected 57398 test rows, got {len(X_test)}"

    # 2. Train, evaluate on Hold-out Test, and export all 5 Pipelines
    final_models = get_final_models_spec()
    final_fitted = {}
    pre_export_preds = {}
    pre_export_probas = {}
    models_metrics = {}

    print("\n--- Huấn luyện trên Train Full (229,589 mẫu) & Export .joblib ---")
    for name, (clf, family) in final_models.items():
        pipe = build_model_pipeline(clone(clf), family=family, ref_df=X_train_full)

        t0 = time.perf_counter()
        pipe.fit(X_train_full, y_train_full)
        fit_sec = time.perf_counter() - t0

        y_pred = pipe.predict(X_test)
        y_prob = pipe.predict_proba(X_test)

        final_fitted[name] = pipe
        pre_export_preds[name] = y_pred
        pre_export_probas[name] = y_prob

        # Export full Pipeline (preprocessing + estimator) with compress=3
        out_file = MODELS_DIR / MODEL_FILES[name]
        joblib.dump(pipe, out_file, compress=3)
        file_size_bytes = out_file.stat().st_size
        file_size_mb = round(file_size_bytes / (1024 * 1024), 3)

        # Compute actual metrics on Hold-out Test
        p_cls = precision_score(y_test, y_pred, labels=[0, 1, 2], average=None)
        r_cls = recall_score(y_test, y_pred, labels=[0, 1, 2], average=None)
        f_cls = f1_score(y_test, y_pred, labels=[0, 1, 2], average=None)
        cm = confusion_matrix(y_test, y_pred, labels=[0, 1, 2])
        miss = compute_risk_miss_stats(y_test, y_pred)
        macro_auc = float(roc_auc_score(y_test, y_prob, multi_class="ovr", average="macro"))

        actual_metrics = {
            "accuracy": round(float(accuracy_score(y_test, y_pred)), 4),
            "macro_f1": round(float(f1_score(y_test, y_pred, average="macro")), 4),
            "macro_precision": round(float(precision_score(y_test, y_pred, average="macro")), 4),
            "macro_recall": round(float(recall_score(y_test, y_pred, average="macro")), 4),
            "per_class": {
                CLASS_NAMES[i]: {
                    "precision": round(float(p_cls[i]), 4),
                    "recall": round(float(r_cls[i]), 4),
                    "f1": round(float(f_cls[i]), 4),
                    "support": int(cm[i].sum()),
                }
                for i in range(3)
            },
            "macro_roc_auc": round(macro_auc, 4),
            "confusion_matrix": cm.tolist(),
            "risk_miss_stats": miss,
        }

        # Serialize estimator hyperparameters cleanly
        raw_params = clf.get_params()
        clean_params = {
            k: (v if isinstance(v, (int, float, str, bool, type(None), list, dict)) else str(v))
            for k, v in raw_params.items()
        }

        models_metrics[name] = {
            "model_file": str(Path("artifacts") / "models" / MODEL_FILES[name]),
            "pipeline_family": family,
            "file_size_bytes": file_size_bytes,
            "file_size_mb": file_size_mb,
            "fit_time_sec": round(fit_sec, 2),
            "hyperparameters": clean_params,
            "report_reference": REPORT_REFERENCE_METRICS[name],
            "actual_retrained": actual_metrics,
        }

        ref_f1 = REPORT_REFERENCE_METRICS[name]["test_macro_f1"]
        diff_f1 = actual_metrics["macro_f1"] - ref_f1
        print(
            f"  {name:26s} | Fit={fit_sec:5.1f}s | Size={file_size_mb:6.3f} MB | "
            f"Acc={actual_metrics['accuracy']:.4f} | Macro-F1={actual_metrics['macro_f1']:.4f} "
            f"(vs Report {ref_f1:.4f}: {diff_f1:+.4f}) | F1 Amber={actual_metrics['per_class']['Amber']['f1']:.4f} | "
            f"AUC={actual_metrics['macro_roc_auc']:.4f} | Miss={miss['risk_to_green_pct']:.2f}%"
        )

    # 3. Generate artifacts/sample_students.json
    samples_payload = build_sample_students_payload(
        X_train_full=X_train_full,
        X_test=X_test,
        y_test=y_test,
        hgb_proba=pre_export_probas["HistGBDT (HGB-4)"],
    )
    with open(SAMPLES_PATH, "w", encoding="utf-8") as f:
        json.dump(samples_payload, f, ensure_ascii=False, indent=2)
    print(f"\n[SAVED] {SAMPLES_PATH} ({len(samples_payload['samples'])} sample profiles + 32 feature stats)")

    # 4. Run independent post-export verification
    verification = verify_exported_models(
        final_fitted=final_fitted,
        pre_export_preds=pre_export_preds,
        pre_export_probas=pre_export_probas,
        X_test=X_test,
        samples_payload=samples_payload,
    )

    # 5. Save artifacts/model_metrics.json
    metrics_payload = {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "environment": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "scikit_learn": sklearn.__version__,
            "joblib": joblib.__version__,
            "os": f"{platform.system()} {platform.release()}",
        },
        "dataset": {
            "raw_rows": int(len(df_raw)),
            "clean_rows": int(len(df_clean)),
            "train_full_rows": int(len(X_train_full)),
            "test_rows": int(len(X_test)),
            "n_input_features": len(FEATURE_COLS_32),
            "seed": SEED,
        },
        "models": models_metrics,
        "post_export_verification": verification,
        "total_runtime_sec": round(time.perf_counter() - t_global, 2),
    }
    with open(METRICS_PATH, "w", encoding="utf-8") as f:
        json.dump(metrics_payload, f, ensure_ascii=False, indent=2)
    print(f"[SAVED] {METRICS_PATH}")
    print(f"\nHOÀN TẤT GIAI ĐOẠN 1 trong {time.perf_counter() - t_global:.1f} giây!")


if __name__ == "__main__":
    main()
