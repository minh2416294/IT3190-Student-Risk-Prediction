"""
Web Demo Streamlit — IT3190 Nhóm 8 (SoICT, HUST)
Đề tài: Phát hiện sớm tình trạng căng thẳng và nguy cơ học tập của sinh viên
dựa trên dữ liệu hành vi LMS và tâm lý học đường.

Chạy ứng dụng:
    streamlit run app.py
"""

from datetime import datetime

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
plt.rcParams["font.family"] = "sans-serif"
plt.rcParams["font.sans-serif"] = ["Arial", "DejaVu Sans"]
import pandas as pd
import streamlit as st

from src.config import ACTION_RECOMMENDATIONS, CLASS_NAMES, FEATURE_COLS_32, INT_FEATURE_COLS
from src.predictor import (
    FEATURE_BOUNDS,
    InputValidationError,
    get_available_models,
    load_model,
    load_model_metrics,
    load_sample_students,
    predict_student,
)

# ==============================================================================
# CẤU HÌNH TRANG & GIAO DIỆN HỒNG PASTEL DỄ THƯƠNG, THÂN THIỆN
# ==============================================================================
st.set_page_config(
    page_title="StudentCare 🌸 IT3190 Nhóm 8",
    page_icon="🌸",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
      html, body, [class*="css"], button, input, select, textarea, h1, h2, h3, h4, p, div, span, label {
        font-family: Arial, Helvetica, sans-serif !important;
      }
      html, body, [class*="css"] {
        color: #3B1D2A;
      }

      /* Nền hồng pastel dịu ngọt */
      .stApp {
        background: linear-gradient(180deg, #FFF1F6 0%, #FCE7F3 100%);
      }

      /* Sidebar trắng hồng nhẹ nhàng */
      section[data-testid="stSidebar"] {
        background: linear-gradient(180deg, #FFFFFF 0%, #FFF5F8 100%);
        border-right: 1px solid #FBCFE8;
      }

      /* Top Navbar thân thiện kiểu mạng xã hội tông hồng pastel */
      .fb-navbar {
        background: #FFFFFF;
        border: 1px solid #FBCFE8;
        border-radius: 16px;
        padding: 0.95rem 1.4rem;
        margin-bottom: 1rem;
        box-shadow: 0 4px 16px rgba(236, 72, 153, 0.10);
        display: flex;
        align-items: center;
        justify-content: space-between;
        flex-wrap: wrap;
        gap: 0.75rem;
      }
      .fb-brand {
        display: flex;
        align-items: center;
        gap: 0.9rem;
      }
      .fb-logo {
        width: 48px;
        height: 48px;
        border-radius: 50%;
        background: linear-gradient(135deg, #F472B6 0%, #EC4899 100%);
        color: #FFFFFF;
        display: flex;
        align-items: center;
        justify-content: center;
        font-size: 1.5rem;
        box-shadow: 0 3px 10px rgba(236, 72, 153, 0.35);
        flex-shrink: 0;
      }
      .fb-brand-title {
        font-family: Arial, Helvetica, sans-serif !important;
        font-size: 1.32rem;
        font-weight: 700;
        color: #831843;
        margin: 0;
        line-height: 1.25;
      }
      .fb-brand-sub {
        font-size: 0.86rem;
        color: #9D174D;
        opacity: 0.8;
        margin: 0.15rem 0 0 0;
      }
      .fb-nav-pills {
        display: flex;
        gap: 0.5rem;
        flex-wrap: wrap;
      }
      .fb-pill {
        background: #FCE7F3;
        color: #BE185D;
        border: 1px solid #F9A8D4;
        font-size: 0.8rem;
        font-weight: 700;
        padding: 0.35rem 0.85rem;
        border-radius: 999px;
      }
      .fb-pill-soft {
        background: #FFF5F8;
        color: #831843;
        border: 1px solid #FBCFE8;
        font-size: 0.8rem;
        font-weight: 600;
        padding: 0.35rem 0.85rem;
        border-radius: 999px;
      }

      /* Thẻ hồ sơ sinh viên mini */
      .fb-profile-bar {
        background: #FFFFFF;
        border: 1px solid #FBCFE8;
        border-radius: 16px;
        padding: 0.9rem 1.25rem;
        margin-bottom: 0.95rem;
        box-shadow: 0 3px 12px rgba(236, 72, 153, 0.08);
        display: flex;
        align-items: center;
        justify-content: space-between;
        flex-wrap: wrap;
        gap: 0.8rem;
      }
      .fb-profile-left {
        display: flex;
        align-items: center;
        gap: 0.8rem;
      }
      .fb-avatar {
        width: 46px;
        height: 46px;
        border-radius: 50%;
        background: #FCE7F3;
        color: #DB2777;
        display: flex;
        align-items: center;
        justify-content: center;
        font-size: 1.4rem;
        border: 2px solid #F472B6;
        flex-shrink: 0;
      }
      .fb-profile-name {
        font-size: 0.98rem;
        font-weight: 700;
        color: #831843;
      }
      .fb-profile-meta {
        font-size: 0.8rem;
        color: #6B4F5B;
      }
      .fb-stats-row {
        display: flex;
        flex-wrap: wrap;
        gap: 0.5rem;
      }
      .fb-stat-chip {
        background: #FFF5F8;
        border: 1px solid #FBCFE8;
        border-radius: 12px;
        padding: 0.42rem 0.8rem;
        text-align: center;
        min-width: 105px;
      }
      .fb-stat-chip-label {
        font-size: 0.72rem;
        color: #9D174D;
        font-weight: 600;
      }
      .fb-stat-chip-val {
        font-size: 0.96rem;
        font-weight: 700;
        color: #3B1D2A;
      }

      /* Thẻ model trong sidebar */
      .fb-side-card {
        background: #FFF0F6;
        border: 1px solid #FBCFE8;
        border-radius: 14px;
        padding: 0.85rem 0.95rem;
        margin: 0.45rem 0 0.75rem 0;
      }
      .fb-side-title {
        font-size: 0.82rem;
        font-weight: 700;
        color: #BE185D;
        margin-bottom: 0.5rem;
      }
      .fb-kpi-grid {
        display: grid;
        grid-template-columns: 1fr 1fr;
        gap: 0.45rem;
      }
      .fb-kpi-box {
        background: #FFFFFF;
        border: 1px solid #FCE7F3;
        border-radius: 10px;
        padding: 0.45rem 0.6rem;
      }
      .fb-kpi-lbl {
        font-size: 0.72rem;
        color: #6B4F5B;
      }
      .fb-kpi-num {
        font-size: 1.0rem;
        font-weight: 700;
        color: #3B1D2A;
      }
      .fb-kpi-pink {
        color: #DB2777;
      }

      /* Thẻ kết quả dự đoán thân thiện */
      .fb-result-banner {
        background: #FFFFFF;
        border: 1px solid #FBCFE8;
        border-radius: 16px;
        padding: 1.15rem 1.35rem;
        margin-bottom: 0.9rem;
        box-shadow: 0 4px 14px rgba(236, 72, 153, 0.08);
        border-left: 6px solid;
      }
      .fb-res-green { border-left-color: #22C55E; }
      .fb-res-amber { border-left-color: #F59E0B; }
      .fb-res-red   { border-left-color: #EF4444; }

      .fb-status-badge {
        display: inline-block;
        padding: 0.28rem 0.8rem;
        border-radius: 999px;
        font-size: 0.82rem;
        font-weight: 700;
        margin-bottom: 0.45rem;
      }
      .fb-badge-green { background: #DCFCE7; color: #15803D; }
      .fb-badge-amber { background: #FEF3C7; color: #B45309; }
      .fb-badge-red   { background: #FEE2E2; color: #B91C1C; }

      /* 3 thẻ xác suất */
      .fb-prob-card {
        background: #FFFFFF;
        border: 1px solid #FBCFE8;
        border-radius: 14px;
        padding: 0.85rem 1rem;
        text-align: center;
        box-shadow: 0 2px 8px rgba(236, 72, 153, 0.07);
      }
      .fb-prob-lbl {
        font-size: 0.84rem;
        font-weight: 600;
        color: #6B4F5B;
      }
      .fb-prob-val {
        font-size: 1.5rem;
        font-weight: 800;
        margin-top: 0.15rem;
      }
      .val-green { color: #16A34A; }
      .val-amber { color: #D97706; }
      .val-red   { color: #DC2626; }

      /* Lưu ý thân thiện */
      .fb-notice {
        background: #FFF0F6;
        border: 1px solid #F9A8D4;
        border-radius: 12px;
        padding: 0.75rem 0.95rem;
        font-size: 0.83rem;
        color: #831843;
        line-height: 1.45;
      }

      /* Container trắng bo tròn */
      div[data-testid="stVerticalBlockBorderWrapper"] {
        background: #FFFFFF;
        border-radius: 16px !important;
        border-color: #FBCFE8 !important;
      }

      /* Tabs kiểu pill hồng pastel dễ thương */
      .stTabs [data-baseweb="tab-list"] {
        gap: 0.35rem;
        background: #FFFFFF;
        padding: 0.38rem 0.5rem;
        border-radius: 14px;
        border: 1px solid #FBCFE8;
        box-shadow: 0 2px 8px rgba(236, 72, 153, 0.06);
      }
      .stTabs [data-baseweb="tab"] {
        border-radius: 10px;
        padding: 0.5rem 0.95rem;
        font-weight: 600;
        color: #6B4F5B;
        background: transparent;
      }
      .stTabs [data-baseweb="tab"]:hover {
        background: #FFF1F6;
        color: #BE185D;
      }
      .stTabs [aria-selected="true"] {
        background: #FCE7F3 !important;
        color: #BE185D !important;
      }

      /* Nút bấm màu hồng dâu pastel nổi bật */
      .stButton > button[kind="primary"] {
        background: linear-gradient(135deg, #F472B6 0%, #EC4899 100%) !important;
        border: none !important;
        color: #FFFFFF !important;
        border-radius: 12px !important;
        font-weight: 700 !important;
        padding: 0.58rem 1.25rem !important;
        box-shadow: 0 4px 12px rgba(236, 72, 153, 0.30);
      }
      .stButton > button[kind="primary"]:hover {
        background: linear-gradient(135deg, #EC4899 0%, #DB2777 100%) !important;
      }
      .stButton > button {
        border-radius: 12px !important;
        font-weight: 600 !important;
      }
    </style>
    """,
    unsafe_allow_html=True,
)


# ==============================================================================
# SCHEMA HIỂN THỊ TIẾNG VIỆT CHO 32 ĐẶC TRƯNG CHIA THEO 6 NHÓM NGHIỆP VỤ
# ==============================================================================
FEATURE_GROUPS = [
    (
        "👤 Nhân khẩu & KT-XH",
        [
            ("age", "Độ tuổi sinh viên", "Tuổi của sinh viên (thang dữ liệu 15–70 tuổi)."),
            ("gender_encoded", "Giới tính", "0: Nữ | 1: Nam | 2: Khác / Không tiết lộ (đối chiếu từ dữ liệu gốc OULAD, UCI Dropout và UCI Performance)."),
            ("disability_flag", "Tình trạng khuyết tật / Nhu cầu đặc biệt", "0: Không | 1: Có."),
            ("international_student", "Sinh viên quốc tế / Du học sinh", "0: Trong nước | 1: Quốc tế."),
            ("first_generation", "Thế hệ đầu tiên học đại học", "0: Không | 1: Có."),
            ("socioeconomic_deprivation_index", "Chỉ số thiếu thốn KT-XH (1–10)", "1: Điều kiện thuận lợi → 10: Rất khó khăn."),
        ],
    ),
    (
        "💰 Tài chính",
        [
            ("scholarship_holder", "Đang nhận học bổng hỗ trợ", "0: Không | 1: Có."),
            ("tuition_up_to_date", "Hoàn thành học phí đúng hạn", "0: Đang nợ học phí | 1: Đã đóng đủ."),
        ],
    ),
    (
        "🏫 Học vấn đầu vào",
        [
            ("admission_grade", "Điểm trúng tuyển đầu vào (0–100)", "Điểm xét tuyển đầu vào quy đổi thang 100."),
            ("prior_qualification_grade", "Điểm học lực bậc trước (0–100)", "Điểm học lực trước khi vào đại học (thang 100)."),
            ("prior_attempts", "Số lần từng học lại / thi lại", "Số lần học lại học phần trước đó (0–6+ lần)."),
        ],
    ),
    (
        "📚 Học vụ",
        [
            ("gpa_score_avg", "Điểm GPA trung bình hiện tại", "Nhập theo thang 4.0 (Việt Nam) hoặc thang 100; hệ thống tự quy đổi sang thang 100 khi dự đoán."),
            ("gpa_score_trend", "Biến thiên điểm GPA", "Âm: điểm giảm so với đầu kỳ | Dương: điểm tăng (thang 4.0: -3.99 đến +3.99)."),
            ("pass_rate", "Tỷ lệ môn / tín chỉ đạt yêu cầu (0–1)", "Ví dụ 0.85 tương ứng qua 85% số môn đăng ký."),
            ("first_assessment_score", "Điểm bài đánh giá đầu kỳ (0–100)", "Điểm kiểm tra / đánh giá đầu tiên trong kỳ (thang 100)."),
            ("study_hours_per_week", "Số giờ tự học mỗi tuần", "Thời lượng tự học trung bình hằng tuần (giờ)."),
            ("study_load", "Khối lượng tín chỉ / đơn vị học tập", "Tổng khối lượng học phần đăng ký trong kỳ."),
        ],
    ),
    (
        "💻 Hành vi LMS",
        [
            ("attendance_rate", "Tỷ lệ chuyên cần trên lớp (%)", "Phần trăm số buổi sinh viên tham gia học (0–100%)."),
            ("lms_engagement_score", "Điểm tương tác hệ thống LMS (0–100)", "Điểm tổng hợp cường độ hoạt động trên LMS."),
            ("lms_active_days_ratio", "Tỷ lệ ngày có đăng nhập LMS (0–1)", "Tỷ lệ số ngày sinh viên hoạt động trên LMS."),
            ("engagement_trend", "Xu hướng tương tác LMS", "Âm (-1 đến 0): giảm tương tác | Dương: tăng tương tác."),
            ("longest_inactivity_gap_days", "Chuỗi ngày dài nhất không vào LMS", "Số ngày liên tiếp không truy cập hệ thống LMS."),
            ("submission_lateness_days", "Độ lệch ngày nộp bài so với hạn", "Âm (< 0): nộp sớm trước hạn | Dương (> 0): nộp trễ hạn."),
            ("missed_submissions_count", "Số bài tập bỏ lỡ không nộp", "Tổng số bài tập / đánh giá sinh viên bỏ không nộp."),
        ],
    ),
    (
        "🧠 Tâm lý & Sinh lý - XH",
        [
            ("stress_level_scale", "Mức độ căng thẳng tự đánh giá (0–10)", "Thang điểm căng thẳng tâm lý tự báo cáo (0–10)."),
            ("anxiety_score", "Điểm triệu chứng lo âu (0–10)", "Thang đo mức độ lo âu chuẩn hóa (0–10)."),
            ("depression_score", "Điểm triệu chứng trầm cảm (0–10)", "Thang đo mức độ trầm cảm chuẩn hóa (0–10)."),
            ("burnout_score", "Điểm kiệt sức học đường (0–10)", "Thang đo mức độ kiệt sức học tập (0–10)."),
            ("sleep_hours_per_day", "Số giờ ngủ trung bình mỗi ngày", "Thời lượng ngủ trung bình/ngày (giờ)."),
            ("social_support_score", "Mức độ hỗ trợ xã hội (0–10)", "Sự chia sẻ, hỗ trợ từ gia đình và bạn bè (0–10)."),
            ("academic_pressure_score", "Mức độ áp lực học tập (0–10)", "Áp lực từ chương trình học và kỳ vọng điểm số (0–10)."),
            ("extracurricular_participation", "Tham gia hoạt động ngoại khóa / CLB", "0: Không | 1: Có."),
        ],
    ),
]

BINARY_LABELS = {0: "0 — Không", 1: "1 — Có"}
GENDER_LABELS = {0: "Nữ (0)", 1: "Nam (1)", 2: "Khác / Không tiết lộ (2)"}


# ==============================================================================
# TẢI DỮ LIỆU, CACHE & QUY ĐỔI THANG GPA 4.0 <-> 100
# ==============================================================================
@st.cache_data
def get_metrics_data():
    return load_model_metrics()


@st.cache_data
def get_samples_data():
    return load_sample_students()


@st.cache_resource
def get_cached_model(model_name: str):
    return load_model(model_name, use_cache=True)


def gpa_100_to_4(val_100: float) -> float:
    return round(max(0.0, min(4.0, float(val_100) / 25.0)), 2)


def gpa_4_to_100(val_4: float) -> float:
    return round(max(0.0, min(100.0, float(val_4) * 25.0)), 2)


def trend_100_to_4(val_100: float) -> float:
    return round(max(-3.99, min(3.99, float(val_100) / 25.0)), 2)


def trend_4_to_100(val_4: float) -> float:
    return round(max(-100.0, min(100.0, float(val_4) * 25.0)), 2)


def init_form_state(feature_stats: dict):
    if "active_profile_label" not in st.session_state:
        st.session_state["active_profile_label"] = "Hồ sơ mặc định (thống kê Train Full)"
    if "gpa_scale_mode" not in st.session_state:
        st.session_state["gpa_scale_mode"] = "Thang 4.0 (Việt Nam)"
    for col in FEATURE_COLS_32:
        key = f"feat_{col}"
        if key not in st.session_state:
            val = feature_stats[col]["default"]
            st.session_state[key] = int(val) if col in INT_FEATURE_COLS else float(val)
    if "feat_gpa_scale_4" not in st.session_state:
        st.session_state["feat_gpa_scale_4"] = gpa_100_to_4(st.session_state["feat_gpa_score_avg"])
    if "feat_gpa_trend_4" not in st.session_state:
        st.session_state["feat_gpa_trend_4"] = trend_100_to_4(st.session_state["feat_gpa_score_trend"])


def apply_feature_values(values_dict: dict, profile_label: str):
    for col in FEATURE_COLS_32:
        val = values_dict[col]
        st.session_state[f"feat_{col}"] = int(val) if col in INT_FEATURE_COLS else float(val)
    st.session_state["feat_gpa_scale_4"] = gpa_100_to_4(values_dict["gpa_score_avg"])
    st.session_state["feat_gpa_trend_4"] = trend_100_to_4(values_dict["gpa_score_trend"])
    st.session_state["active_profile_label"] = profile_label
    st.session_state.pop("last_prediction", None)


def on_load_sample(sample_list: list):
    chosen_label = st.session_state.get("selected_sample_label")
    chosen = next((s for s in sample_list if s["label"] == chosen_label), sample_list[0])
    apply_feature_values(chosen["features"], chosen["label"])


def on_gpa_4_change():
    st.session_state["feat_gpa_score_avg"] = gpa_4_to_100(st.session_state["feat_gpa_scale_4"])


def on_gpa_100_change():
    st.session_state["feat_gpa_scale_4"] = gpa_100_to_4(st.session_state["feat_gpa_score_avg"])


def on_trend_4_change():
    st.session_state["feat_gpa_score_trend"] = trend_4_to_100(st.session_state["feat_gpa_trend_4"])


def on_trend_100_change():
    st.session_state["feat_gpa_trend_4"] = trend_100_to_4(st.session_state["feat_gpa_score_trend"])


# ==============================================================================
# BIỂU ĐỒ SẠCH & HÀI HÒA VỚI TÔNG HỒNG PASTEL
# ==============================================================================
def plot_probability_chart(probabilities: dict):
    labels = ["Green\n(An toàn)", "Amber\n(Cảnh báo sớm)", "Red\n(Nguy cơ cao)"]
    values = [probabilities[c] * 100.0 for c in CLASS_NAMES]
    colors = ["#22C55E", "#F59E0B", "#EF4444"]

    fig, ax = plt.subplots(figsize=(6.0, 3.4), dpi=140)
    fig.patch.set_facecolor("#FFFFFF")
    ax.set_facecolor("#FFFFFF")

    bars = ax.bar(labels, values, color=colors, width=0.48, edgecolor="none", zorder=3)
    for bar, v in zip(bars, values):
        ax.text(
            bar.get_x() + bar.get_width() / 2.0,
            min(v + 2.8, 104.0),
            f"{v:.2f}%",
            ha="center",
            va="bottom",
            fontsize=10.5,
            fontweight="bold",
            color="#3B1D2A",
        )
    ax.set_ylim(0, 114)
    ax.set_ylabel("Xác suất (%)", fontsize=9.5, fontweight="bold", color="#831843")
    ax.set_title("Biểu đồ xác suất dự đoán 3 mức cảnh báo", fontsize=11, fontweight="bold", color="#831843", pad=12)
    ax.grid(axis="y", linestyle="--", alpha=0.4, color="#FBCFE8", zorder=0)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("#F9A8D4")
    ax.spines["bottom"].set_color("#F9A8D4")
    ax.tick_params(colors="#6B4F5B", labelsize=9.5)
    plt.tight_layout()
    return fig


def plot_models_comparison_chart(metrics_models: dict):
    names = list(metrics_models.keys())
    actual_f1 = [metrics_models[m]["actual_retrained"]["macro_f1"] for m in names]
    colors = ["#EC4899", "#F472B6", "#FB7185", "#C084FC", "#F9A8D4"]

    fig, ax = plt.subplots(figsize=(7.5, 3.5), dpi=140)
    fig.patch.set_facecolor("#FFFFFF")
    ax.set_facecolor("#FFFFFF")

    y_pos = list(range(len(names)))
    ax.barh(y_pos, actual_f1, color=colors[: len(names)], height=0.55, edgecolor="none", zorder=3)
    ax.set_yticks(y_pos)
    ax.set_yticklabels(names, fontsize=9.5, fontweight="bold", color="#3B1D2A")
    ax.invert_yaxis()
    ax.set_xlim(0.84, 0.96)
    ax.set_xlabel("Test Macro-F1 (thực tế sau huấn luyện lại)", fontsize=9.5, fontweight="bold", color="#831843")
    ax.set_title("So sánh Macro-F1 thực tế của 5 mô hình trên tập Test (57,398 mẫu)", fontsize=11, fontweight="bold", color="#831843", pad=10)
    for i, v in enumerate(actual_f1):
        ax.text(v + 0.0015, i, f"{v:.4f}", va="center", fontsize=9.5, fontweight="bold", color="#3B1D2A")
    ax.grid(axis="x", linestyle="--", alpha=0.4, color="#FBCFE8", zorder=0)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("#F9A8D4")
    ax.spines["bottom"].set_color("#F9A8D4")
    ax.tick_params(colors="#6B4F5B", labelsize=9.5)
    plt.tight_layout()
    return fig


# ==============================================================================
# CHƯƠNG TRÌNH CHÍNH
# ==============================================================================
def main():
    metrics_data = get_metrics_data()
    samples_data = get_samples_data()
    models_metrics = metrics_data["models"]
    feature_stats = samples_data["feature_stats_train_full"]
    sample_list = samples_data["samples"]
    available_models = get_available_models()

    init_form_state(feature_stats)

    # --------------------------------------------------------------------------
    # TOP NAVBAR HỒNG PASTEL DỄ THƯƠNG
    # --------------------------------------------------------------------------
    st.markdown(
        """
        <div class="fb-navbar">
          <div class="fb-brand">
            <div class="fb-logo">🌸</div>
            <div>
              <div class="fb-brand-title">StudentCare • Cảnh báo sớm Căng thẳng & Nguy cơ Học tập</div>
              <div class="fb-brand-sub">Bài tập lớn IT3190 — Nhóm 8, Trường CNTT&TT (SoICT), Đại học Bách khoa Hà Nội</div>
            </div>
          </div>
          <div class="fb-nav-pills">
            <span class="fb-pill">🤖 5 Mô hình ML</span>
            <span class="fb-pill-soft">🌷 286,987 Hồ sơ</span>
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # --------------------------------------------------------------------------
    # SIDEBAR THÂN THIỆN
    # --------------------------------------------------------------------------
    with st.sidebar:
        st.markdown("### 🤖 Chọn mô hình dự đoán")

        selected_model = st.selectbox(
            "Mô hình Machine Learning",
            options=available_models,
            index=0,
            label_visibility="collapsed",
            help="Tất cả 5 mô hình đều được huấn luyện trên 229,589 mẫu Train Full và đánh giá trên 57,398 mẫu Test.",
        )
        _ = get_cached_model(selected_model)

        m_info = models_metrics[selected_model]
        actual_m = m_info["actual_retrained"]
        ref_m = m_info["report_reference"]

        st.markdown(
            f"""
            <div class="fb-side-card">
              <div class="fb-side-title">✨ Hiệu năng thực tế — {selected_model}</div>
              <div class="fb-kpi-grid">
                <div class="fb-kpi-box">
                  <div class="fb-kpi-lbl">Test Macro-F1</div>
                  <div class="fb-kpi-num fb-kpi-pink">{actual_m['macro_f1']:.4f}</div>
                </div>
                <div class="fb-kpi-box">
                  <div class="fb-kpi-lbl">Test Accuracy</div>
                  <div class="fb-kpi-num">{actual_m['accuracy']*100:.2f}%</div>
                </div>
                <div class="fb-kpi-box">
                  <div class="fb-kpi-lbl">F1 lớp Amber</div>
                  <div class="fb-kpi-num">{actual_m['per_class']['Amber']['f1']:.4f}</div>
                </div>
                <div class="fb-kpi-box">
                  <div class="fb-kpi-lbl">Macro ROC-AUC</div>
                  <div class="fb-kpi-num">{actual_m['macro_roc_auc']:.4f}</div>
                </div>
              </div>
              <div style="font-size:0.75rem;color:#6B4F5B;margin-top:0.5rem;">
                Tham khảo báo cáo PDF: Macro-F1 = <b>{ref_m['test_macro_f1']:.4f}</b>
              </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        st.divider()
        st.markdown("### 📋 Hồ sơ sinh viên mẫu")
        sample_labels = [s["label"] for s in sample_list]
        st.selectbox(
            "Chọn hồ sơ mẫu thực tế",
            options=sample_labels,
            index=0,
            key="selected_sample_label",
            label_visibility="collapsed",
        )
        st.button(
            "📥 Nạp hồ sơ mẫu vào form",
            width="stretch",
            type="primary",
            on_click=on_load_sample,
            args=(sample_list,),
        )

        st.divider()
        st.markdown(
            """
            <div class="fb-notice">
              <b>🌷 Lưu ý thân thiện:</b> Kết quả từ mô hình chỉ là <b>gợi ý hỗ trợ sớm</b> cho cố vấn học tập,
              <b>không phải</b> chẩn đoán tâm lý hay kết luận chắc chắn về tình trạng sinh viên.
            </div>
            """,
            unsafe_allow_html=True,
        )

    # --------------------------------------------------------------------------
    # HAI TAB CHÍNH
    # --------------------------------------------------------------------------
    tab_predict, tab_overview = st.tabs(["🔍 Dự đoán mức cảnh báo", "📊 Tổng quan đề tài & 5 mô hình"])

    # ==========================================================================
    # TAB 1: NHẬP DỮ LIỆU & DỰ ĐOÁN
    # ==========================================================================
    with tab_predict:
        cur_gpa_100 = float(st.session_state["feat_gpa_score_avg"])
        cur_gpa_4 = gpa_100_to_4(cur_gpa_100)
        cur_trend_4 = trend_100_to_4(float(st.session_state["feat_gpa_score_trend"]))
        cur_pass = float(st.session_state["feat_pass_rate"]) * 100.0
        cur_burnout = float(st.session_state["feat_burnout_score"])
        cur_stress = float(st.session_state["feat_stress_level_scale"])
        gender_code = int(st.session_state["feat_gender_encoded"])
        avatar_icon = "👩‍🎓" if gender_code == 0 else ("👨‍🎓" if gender_code == 1 else "🧑‍🎓")
        trend_sign = "+" if cur_trend_4 > 0 else ""

        st.markdown(
            f"""
            <div class="fb-profile-bar">
              <div class="fb-profile-left">
                <div class="fb-avatar">{avatar_icon}</div>
                <div>
                  <div class="fb-profile-name">{st.session_state['active_profile_label']}</div>
                  <div class="fb-profile-meta">Mô hình đang dùng: <b>{selected_model}</b> (Macro-F1: {actual_m['macro_f1']:.4f})</div>
                </div>
              </div>
              <div class="fb-stats-row">
                <div class="fb-stat-chip">
                  <div class="fb-stat-chip-label">🎯 GPA (4.0)</div>
                  <div class="fb-stat-chip-val">{cur_gpa_4:.2f} ({trend_sign}{cur_trend_4:.2f})</div>
                </div>
                <div class="fb-stat-chip">
                  <div class="fb-stat-chip-label">📈 Qua môn</div>
                  <div class="fb-stat-chip-val">{cur_pass:.0f}%</div>
                </div>
                <div class="fb-stat-chip">
                  <div class="fb-stat-chip-label">🔥 Kiệt sức</div>
                  <div class="fb-stat-chip-val">{cur_burnout:.1f} / 10</div>
                </div>
                <div class="fb-stat-chip">
                  <div class="fb-stat-chip-label">⚡ Căng thẳng</div>
                  <div class="fb-stat-chip-val">{cur_stress:.1f} / 10</div>
                </div>
              </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        # 6 tab nhập 32 đặc trưng
        group_tabs = st.tabs([g[0] for g in FEATURE_GROUPS])
        for g_tab, (g_title, fields) in zip(group_tabs, FEATURE_GROUPS):
            with g_tab:
                with st.container(border=True):
                    if "Học vụ" in g_title:
                        st.radio(
                            "Thang điểm nhập GPA & Biến thiên GPA",
                            options=["Thang 4.0 (Việt Nam)", "Thang 100 (Gốc dữ liệu)"],
                            horizontal=True,
                            key="gpa_scale_mode",
                            help="Chọn Thang 4.0 để nhập GPA (0.00–4.00) và Biến thiên GPA (-3.99 đến +3.99); hệ thống tự quy đổi sang thang 100 (× 25) khi dự đoán.",
                        )

                    cols_ui = st.columns(2)
                    for idx, (col_name, label_vi, help_text) in enumerate(fields):
                        with cols_ui[idx % 2]:
                            key = f"feat_{col_name}"
                            low, high = FEATURE_BOUNDS[col_name]

                            if col_name == "gpa_score_avg":
                                if st.session_state["gpa_scale_mode"] == "Thang 4.0 (Việt Nam)":
                                    st.number_input(
                                        "Điểm GPA trung bình hiện tại (thang 4.0)",
                                        min_value=0.0,
                                        max_value=4.0,
                                        step=0.05,
                                        format="%.2f",
                                        key="feat_gpa_scale_4",
                                        on_change=on_gpa_4_change,
                                        help="Nhập GPA theo thang 4.0 phổ biến tại đại học Việt Nam. Hệ thống tự quy đổi sang thang 100 (GPA × 25).",
                                    )
                                    st.caption(
                                        f"↳ Tự động quy đổi cho mô hình: **{st.session_state['feat_gpa_score_avg']:.2f} / 100**"
                                    )
                                else:
                                    st.number_input(
                                        "Điểm GPA trung bình hiện tại (thang 0–100)",
                                        min_value=0.0,
                                        max_value=100.0,
                                        step=0.5,
                                        format="%.2f",
                                        key=key,
                                        on_change=on_gpa_100_change,
                                        help=help_text,
                                    )
                                    st.caption(
                                        f"↳ Tương đương thang 4.0 Việt Nam: **{st.session_state['feat_gpa_scale_4']:.2f} / 4.00**"
                                    )
                            elif col_name == "gpa_score_trend":
                                if st.session_state["gpa_scale_mode"] == "Thang 4.0 (Việt Nam)":
                                    st.number_input(
                                        "Biến thiên điểm GPA (thang 4.0: -3.99 đến +3.99)",
                                        min_value=-3.99,
                                        max_value=3.99,
                                        step=0.05,
                                        format="%.2f",
                                        key="feat_gpa_trend_4",
                                        on_change=on_trend_4_change,
                                        help="Độ tăng hoặc giảm GPA so với đầu kỳ trên thang 4.0 (âm: giảm điểm, dương: tăng điểm). Hệ thống tự quy đổi × 25 sang thang 100.",
                                    )
                                    st.caption(
                                        f"↳ Tự động quy đổi cho mô hình: **{st.session_state['feat_gpa_score_trend']:+.2f} / 100**"
                                    )
                                else:
                                    st.number_input(
                                        "Biến thiên điểm GPA (thang 100: -100 đến +100)",
                                        min_value=-100.0,
                                        max_value=100.0,
                                        step=0.5,
                                        format="%.2f",
                                        key=key,
                                        on_change=on_trend_100_change,
                                        help=help_text,
                                    )
                                    st.caption(
                                        f"↳ Tương đương thang 4.0 Việt Nam: **{st.session_state['feat_gpa_trend_4']:+.2f} / 4.00**"
                                    )
                            elif col_name == "gender_encoded":
                                st.selectbox(
                                    label_vi,
                                    options=[0, 1, 2],
                                    format_func=lambda x: GENDER_LABELS[x],
                                    key=key,
                                    help=help_text,
                                )
                            elif col_name in (
                                "disability_flag",
                                "international_student",
                                "first_generation",
                                "scholarship_holder",
                                "tuition_up_to_date",
                                "extracurricular_participation",
                            ):
                                st.selectbox(
                                    label_vi,
                                    options=[0, 1],
                                    format_func=lambda x: BINARY_LABELS[x],
                                    key=key,
                                    help=help_text,
                                )
                            elif col_name in INT_FEATURE_COLS:
                                st.number_input(
                                    label_vi,
                                    min_value=int(low),
                                    max_value=int(high),
                                    step=1,
                                    key=key,
                                    help=help_text,
                                )
                            else:
                                step_val = 0.01 if high <= 1.0 else 0.1
                                st.number_input(
                                    label_vi,
                                    min_value=float(low),
                                    max_value=float(high),
                                    step=step_val,
                                    format="%.2f",
                                    key=key,
                                    help=help_text,
                                )

        out_of_range = []
        for _group_title, fields in FEATURE_GROUPS:
            for col_name, label_vi, _help_text in fields:
                value = st.session_state[f"feat_{col_name}"]
                low, high = feature_stats[col_name]["min"], feature_stats[col_name]["max"]
                if not low <= value <= high:
                    out_of_range.append(f"{label_vi} ({value:g}; dữ liệu huấn luyện: {low:g} đến {high:g})")
        if out_of_range:
            st.warning(
                "Một số giá trị nằm ngoài khoảng của dữ liệu huấn luyện: "
                + "; ".join(out_of_range)
                + ". Mô hình vẫn dự đoán, nhưng kết quả cho hồ sơ này có thể kém tin cậy."
            )

        st.markdown("")
        btn_col1, _ = st.columns([2.4, 4.2])
        with btn_col1:
            predict_clicked = st.button("✨ Dự đoán / Tính lại (Predict)", type="primary", width="stretch")

        # Đồng bộ GPA thang 4.0 -> thang 100 cho snapshot hiện tại
        if st.session_state["gpa_scale_mode"] == "Thang 4.0 (Việt Nam)":
            current_gpa_100 = gpa_4_to_100(st.session_state["feat_gpa_scale_4"])
            current_trend_100 = trend_4_to_100(st.session_state["feat_gpa_trend_4"])
        else:
            current_gpa_100 = float(st.session_state["feat_gpa_score_avg"])
            current_trend_100 = float(st.session_state["feat_gpa_score_trend"])

        current_input = {col: st.session_state[f"feat_{col}"] for col in FEATURE_COLS_32}
        current_input["gpa_score_avg"] = current_gpa_100
        current_input["gpa_score_trend"] = current_trend_100

        if predict_clicked:
            st.session_state["feat_gpa_score_avg"] = current_gpa_100
            st.session_state["feat_gpa_score_trend"] = current_trend_100
            try:
                result = predict_student(current_input, model_name=selected_model)
                run_no = int(st.session_state.get("prediction_count", 0)) + 1
                st.session_state["prediction_count"] = run_no
                result["run_number"] = run_no
                result["predicted_at"] = datetime.now().strftime("%H:%M:%S")
                st.session_state["last_prediction"] = result
                st.session_state["last_prediction_input"] = dict(current_input)
                st.session_state["last_prediction_model"] = selected_model
                st.toast(f"Đã tính kết quả dự đoán (Lần #{run_no} • {result['predicted_label']})", icon="✨")
            except InputValidationError as err:
                st.error(f"Dữ liệu đầu vào chưa hợp lệ: {err}")
            except Exception as err:
                st.error(f"Đã xảy ra lỗi khi dự đoán: {err}")

        # Hiển thị kết quả dự đoán
        if "last_prediction" in st.session_state:
            res = st.session_state["last_prediction"]
            pred_label = res["predicted_label"]
            probs = res["probabilities"]
            rec = res["recommendation"]

            # Nhắc nhẹ nếu người dùng vừa sửa thông số hoặc đổi mô hình sau lần bấm trước
            is_stale = (
                st.session_state.get("last_prediction_input") != current_input
                or st.session_state.get("last_prediction_model") != selected_model
            )
            if is_stale:
                st.info("📝 Bạn vừa thay đổi thông tin sinh viên hoặc mô hình — hãy bấm **✨ Dự đoán / Tính lại (Predict)** để cập nhật kết quả mới nhé!")

            res_cls = {"Green": "fb-res-green", "Amber": "fb-res-amber", "Red": "fb-res-red"}[pred_label]
            badge_cls = {"Green": "fb-badge-green", "Amber": "fb-badge-amber", "Red": "fb-badge-red"}[pred_label]
            badge_icon = {"Green": "🟢", "Amber": "🟠", "Red": "🔴"}[pred_label]

            st.markdown("")
            st.markdown(
                f"""
                <div class="fb-result-banner {res_cls}">
                  <span class="fb-status-badge {badge_cls}">{badge_icon} Lần #{res.get('run_number', 1)} ({res.get('predicted_at', '')}) • {res['model_name']}</span>
                  <h2 style="margin:0 0 0.3rem 0;font-size:1.35rem;color:#3B1D2A;">{rec['title']}</h2>
                  <p style="margin:0;color:#6B4F5B;font-size:0.92rem;">
                    Xác suất lớp dự đoán: <b style="color:#3B1D2A;">{probs[pred_label]*100:.2f}%</b> &nbsp;•&nbsp;
                    GPA: <b style="color:#3B1D2A;">{gpa_100_to_4(st.session_state['last_prediction_input']['gpa_score_avg']):.2f}/4.00</b>
                    ({st.session_state['last_prediction_input']['gpa_score_avg']:.1f}/100) &nbsp;•&nbsp;
                    Biến thiên: <b style="color:#3B1D2A;">{trend_100_to_4(st.session_state['last_prediction_input']['gpa_score_trend']):+.2f}/4.00</b>
                  </p>
                </div>
                """,
                unsafe_allow_html=True,
            )

            p1, p2, p3 = st.columns(3)
            with p1:
                st.markdown(
                    f"""<div class="fb-prob-card">
                      <div class="fb-prob-lbl">🟢 Green — An toàn</div>
                      <div class="fb-prob-val val-green">{probs['Green']*100:.2f}%</div>
                    </div>""",
                    unsafe_allow_html=True,
                )
            with p2:
                st.markdown(
                    f"""<div class="fb-prob-card">
                      <div class="fb-prob-lbl">🟠 Amber — Cảnh báo sớm</div>
                      <div class="fb-prob-val val-amber">{probs['Amber']*100:.2f}%</div>
                    </div>""",
                    unsafe_allow_html=True,
                )
            with p3:
                st.markdown(
                    f"""<div class="fb-prob-card">
                      <div class="fb-prob-lbl">🔴 Red — Nguy cơ cao</div>
                      <div class="fb-prob-val val-red">{probs['Red']*100:.2f}%</div>
                    </div>""",
                    unsafe_allow_html=True,
                )

            st.markdown("")
            chart_col, rec_col = st.columns([1.1, 1.0])
            with chart_col:
                with st.container(border=True):
                    fig = plot_probability_chart(probs)
                    st.pyplot(fig, width="stretch")
                    plt.close(fig)

            with rec_col:
                with st.container(border=True):
                    st.markdown("#### 💡 Gợi ý hỗ trợ cho cố vấn học tập (Bảng 5.1)")
                    st.markdown(
                        f"**Đặc trưng điển hình:** {rec['typical_profile']}\n\n"
                        f"**Hành động đề xuất:** {rec['action']}\n\n"
                        f"**Đơn vị phối hợp:** {rec['unit']}"
                    )
                    st.markdown(
                        """
                        <div class="fb-notice" style="margin-top:0.6rem;">
                          <b>Diễn giải thận trọng:</b> Xác suất trên là ước lượng thống kê của mô hình dựa trên dữ liệu huấn luyện,
                          không phải mức độ chắc chắn tuyệt đối và không thay thế đánh giá thực tế của cố vấn hay chuyên gia tâm lý.
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )

    # ==========================================================================
    # TAB 2: TỔNG QUAN ĐỀ TÀI & 5 MÔ HÌNH
    # ==========================================================================
    with tab_overview:
        with st.container(border=True):
            st.subheader("1. Giới thiệu bài toán & Phương pháp")
            st.markdown(
                """
                - **Đề tài:** Phát hiện sớm tình trạng căng thẳng và nguy cơ học tập của sinh viên dựa trên dữ liệu hành vi LMS và tâm lý học đường (*Student Early Stress Detection*, 286,987 hồ sơ sạch, 32 đặc trưng đầu vào hợp lệ).
                - **Mục tiêu:** Phân loại sớm hồ sơ sinh viên vào 3 mức cảnh báo (`Green`, `Amber`, `Red`) để cố vấn học tập chủ động hỗ trợ từ giữa kỳ.
                - **Phương pháp:** Sử dụng `StudentFeatureEngineer` (nén logarit giữ dấu hai biến hành vi LMS lệch mạnh, kiến tạo 9 đặc trưng tương tác) và **2 nhánh Pipeline** (`linear_nn` 42 biến có chuẩn hóa Z-score; `tree` 44 biến giữ nguyên thang đo), huấn luyện trên `229,589` mẫu `Train Full` và đánh giá trên `57,398` mẫu `Test` (`SEED = 42`).
                """
            )

            c1, c2, c3 = st.columns(3)
            with c1:
                st.markdown(
                    f"""<div class="fb-result-banner fb-res-green" style="margin-bottom:0;">
                    <span class="fb-status-badge fb-badge-green">🟢 Green (0)</span><br/>
                    <small style="color:#3B1D2A;">{ACTION_RECOMMENDATIONS['Green']['typical_profile']}</small></div>""",
                    unsafe_allow_html=True,
                )
            with c2:
                st.markdown(
                    f"""<div class="fb-result-banner fb-res-amber" style="margin-bottom:0;">
                    <span class="fb-status-badge fb-badge-amber">🟠 Amber (1)</span><br/>
                    <small style="color:#3B1D2A;">{ACTION_RECOMMENDATIONS['Amber']['typical_profile']}</small></div>""",
                    unsafe_allow_html=True,
                )
            with c3:
                st.markdown(
                    f"""<div class="fb-result-banner fb-res-red" style="margin-bottom:0;">
                    <span class="fb-status-badge fb-badge-red">🔴 Red (2)</span><br/>
                    <small style="color:#3B1D2A;">{ACTION_RECOMMENDATIONS['Red']['typical_profile']}</small></div>""",
                    unsafe_allow_html=True,
                )

        st.markdown("")
        with st.container(border=True):
            st.subheader("2. Bảng Macro-F1 thực tế của 5 mô hình hỗ trợ")
            st.caption(
                f"Nguồn: `artifacts/model_metrics.json` "
                f"(Python {metrics_data['environment']['python']}, scikit-learn {metrics_data['environment']['scikit_learn']})."
            )

            rows = []
            for mname, info in models_metrics.items():
                act = info["actual_retrained"]
                ref = info["report_reference"]
                rows.append(
                    {
                        "Mô hình": mname,
                        "Nhánh Pipeline": info["pipeline_family"],
                        "Macro-F1 (Thực tế)": round(act["macro_f1"], 4),
                        "Macro-F1 (Báo cáo PDF)": round(ref["test_macro_f1"], 4),
                        "Accuracy (Thực tế)": round(act["accuracy"], 4),
                        "F1 Amber (Thực tế)": round(act["per_class"]["Amber"]["f1"], 4),
                        "Macro ROC-AUC": round(act["macro_roc_auc"], 4),
                        "Bỏ sót R/A→G (%)": round(act["risk_miss_stats"]["risk_to_green_pct"], 2),
                        "Dung lượng (MB)": info["file_size_mb"],
                    }
                )
            df_metrics = pd.DataFrame(rows)
            st.dataframe(df_metrics, width="stretch", hide_index=True)

            fig_cmp = plot_models_comparison_chart(models_metrics)
            st.pyplot(fig_cmp, width="stretch")
            plt.close(fig_cmp)


if __name__ == "__main__":
    main()
