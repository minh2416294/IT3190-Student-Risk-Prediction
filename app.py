"""
Web Demo Streamlit — IT3190 Nhóm 8 (SoICT, HUST)
Đề tài: Phát hiện sớm tình trạng căng thẳng và nguy cơ học tập của sinh viên
dựa trên dữ liệu hành vi LMS và tâm lý học đường.

Chạy ứng dụng:
    streamlit run app.py
"""

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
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
# CẤU HÌNH TRANG & GIAO DIỆN PHONG CÁCH FACEBOOK THÂN THIỆN (FB LIGHT MODE)
# ==============================================================================
st.set_page_config(
    page_title="StudentCare • IT3190 Nhóm 8",
    page_icon="🎓",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
      @import url('https://fonts.googleapis.com/css2?family=Segoe+UI:wght@400;600;700&family=Inter:wght@400;500;600;700;800&display=swap');

      html, body, [class*="css"] {
        font-family: 'Inter', 'Segoe UI', Helvetica, Arial, sans-serif;
        color: #050505;
      }

      /* Nền xám xanh dịu đặc trưng của Facebook */
      .stApp {
        background-color: #F0F2F5;
      }

      /* Sidebar trắng sạch giống thanh shortcut bên trái Facebook */
      section[data-testid="stSidebar"] {
        background-color: #FFFFFF;
        border-right: 1px solid #DADDE1;
      }

      /* Top Navbar giống thanh header Facebook */
      .fb-navbar {
        background: #FFFFFF;
        border-radius: 12px;
        padding: 0.9rem 1.35rem;
        margin-bottom: 1rem;
        box-shadow: 0 1px 2px rgba(0, 0, 0, 0.1), 0 4px 12px rgba(0, 0, 0, 0.04);
        display: flex;
        align-items: center;
        justify-content: space-between;
        flex-wrap: wrap;
        gap: 0.75rem;
      }
      .fb-brand {
        display: flex;
        align-items: center;
        gap: 0.85rem;
      }
      .fb-logo {
        width: 46px;
        height: 46px;
        border-radius: 50%;
        background: #1877F2;
        color: #FFFFFF;
        display: flex;
        align-items: center;
        justify-content: center;
        font-size: 1.45rem;
        box-shadow: 0 2px 6px rgba(24, 119, 242, 0.35);
        flex-shrink: 0;
      }
      .fb-brand-title {
        font-size: 1.25rem;
        font-weight: 800;
        color: #050505;
        margin: 0;
        line-height: 1.2;
      }
      .fb-brand-sub {
        font-size: 0.86rem;
        color: #65676B;
        margin: 0.15rem 0 0 0;
      }
      .fb-nav-pills {
        display: flex;
        gap: 0.5rem;
        flex-wrap: wrap;
      }
      .fb-pill {
        background: #E7F3FF;
        color: #1877F2;
        font-size: 0.8rem;
        font-weight: 600;
        padding: 0.35rem 0.8rem;
        border-radius: 999px;
      }
      .fb-pill-gray {
        background: #F0F2F5;
        color: #050505;
        font-size: 0.8rem;
        font-weight: 600;
        padding: 0.35rem 0.8rem;
        border-radius: 999px;
      }

      /* Thẻ trắng kiểu Facebook Feed Post */
      .fb-card {
        background: #FFFFFF;
        border-radius: 12px;
        padding: 1rem 1.2rem;
        margin-bottom: 0.9rem;
        box-shadow: 0 1px 2px rgba(0, 0, 0, 0.1), 0 2px 6px rgba(0, 0, 0, 0.04);
      }

      /* Thẻ hồ sơ sinh viên đang nhập (giống Profile Header mini của Facebook) */
      .fb-profile-bar {
        background: #FFFFFF;
        border-radius: 12px;
        padding: 0.9rem 1.2rem;
        margin-bottom: 0.9rem;
        box-shadow: 0 1px 2px rgba(0, 0, 0, 0.1);
        display: flex;
        align-items: center;
        justify-content: space-between;
        flex-wrap: wrap;
        gap: 0.8rem;
      }
      .fb-profile-left {
        display: flex;
        align-items: center;
        gap: 0.75rem;
      }
      .fb-avatar {
        width: 44px;
        height: 44px;
        border-radius: 50%;
        background: #E7F3FF;
        color: #1877F2;
        display: flex;
        align-items: center;
        justify-content: center;
        font-size: 1.35rem;
        border: 2px solid #1877F2;
        flex-shrink: 0;
      }
      .fb-profile-name {
        font-size: 0.98rem;
        font-weight: 700;
        color: #050505;
      }
      .fb-profile-meta {
        font-size: 0.8rem;
        color: #65676B;
      }
      .fb-stats-row {
        display: flex;
        flex-wrap: wrap;
        gap: 0.5rem;
      }
      .fb-stat-chip {
        background: #F0F2F5;
        border-radius: 10px;
        padding: 0.4rem 0.75rem;
        text-align: center;
        min-width: 105px;
      }
      .fb-stat-chip-label {
        font-size: 0.72rem;
        color: #65676B;
        font-weight: 600;
      }
      .fb-stat-chip-val {
        font-size: 0.96rem;
        font-weight: 700;
        color: #050505;
      }

      /* Thẻ model trong sidebar kiểu menu Facebook */
      .fb-side-card {
        background: #F0F2F5;
        border-radius: 12px;
        padding: 0.85rem 0.95rem;
        margin: 0.45rem 0 0.75rem 0;
      }
      .fb-side-title {
        font-size: 0.8rem;
        font-weight: 700;
        color: #1877F2;
        margin-bottom: 0.5rem;
      }
      .fb-kpi-grid {
        display: grid;
        grid-template-columns: 1fr 1fr;
        gap: 0.45rem;
      }
      .fb-kpi-box {
        background: #FFFFFF;
        border-radius: 8px;
        padding: 0.45rem 0.6rem;
        box-shadow: 0 1px 2px rgba(0,0,0,0.06);
      }
      .fb-kpi-lbl {
        font-size: 0.72rem;
        color: #65676B;
      }
      .fb-kpi-num {
        font-size: 1.0rem;
        font-weight: 700;
        color: #050505;
      }
      .fb-kpi-blue {
        color: #1877F2;
      }

      /* Thẻ kết quả dự đoán thân thiện */
      .fb-result-banner {
        background: #FFFFFF;
        border-radius: 12px;
        padding: 1.15rem 1.35rem;
        margin-bottom: 0.9rem;
        box-shadow: 0 2px 8px rgba(0, 0, 0, 0.08);
        border-left: 6px solid;
      }
      .fb-res-green { border-left-color: #31A24C; }
      .fb-res-amber { border-left-color: #F59E0B; }
      .fb-res-red   { border-left-color: #E41E3F; }

      .fb-status-badge {
        display: inline-block;
        padding: 0.28rem 0.75rem;
        border-radius: 999px;
        font-size: 0.82rem;
        font-weight: 700;
        margin-bottom: 0.45rem;
      }
      .fb-badge-green { background: #E6F4EA; color: #1E7E34; }
      .fb-badge-amber { background: #FEF3C7; color: #B45309; }
      .fb-badge-red   { background: #FEE2E2; color: #B91C1C; }

      /* 3 thẻ xác suất kiểu Reaction Card */
      .fb-prob-card {
        background: #FFFFFF;
        border-radius: 12px;
        padding: 0.85rem 1rem;
        text-align: center;
        box-shadow: 0 1px 2px rgba(0, 0, 0, 0.1);
      }
      .fb-prob-lbl {
        font-size: 0.84rem;
        font-weight: 600;
        color: #65676B;
      }
      .fb-prob-val {
        font-size: 1.5rem;
        font-weight: 800;
        margin-top: 0.15rem;
      }
      .val-green { color: #31A24C; }
      .val-amber { color: #D97706; }
      .val-red   { color: #E41E3F; }

      /* Lưu ý thân thiện */
      .fb-notice {
        background: #E7F3FF;
        border-radius: 10px;
        padding: 0.75rem 0.95rem;
        font-size: 0.83rem;
        color: #1877F2;
        line-height: 1.45;
      }

      /* Tabs kiểu thanh điều hướng Facebook */
      .stTabs [data-baseweb="tab-list"] {
        gap: 0.35rem;
        background: #FFFFFF;
        padding: 0.35rem 0.5rem;
        border-radius: 12px;
        box-shadow: 0 1px 2px rgba(0, 0, 0, 0.08);
      }
      .stTabs [data-baseweb="tab"] {
        border-radius: 8px;
        padding: 0.5rem 0.95rem;
        font-weight: 600;
        color: #65676B;
        background: transparent;
      }
      .stTabs [data-baseweb="tab"]:hover {
        background: #F0F2F5;
        color: #050505;
      }
      .stTabs [aria-selected="true"] {
        background: #E7F3FF !important;
        color: #1877F2 !important;
      }

      /* Nút bấm màu xanh Facebook thân thiện */
      .stButton > button[kind="primary"] {
        background-color: #1877F2 !important;
        border-color: #1877F2 !important;
        color: #FFFFFF !important;
        border-radius: 8px !important;
        font-weight: 700 !important;
        padding: 0.55rem 1.2rem !important;
        box-shadow: 0 2px 6px rgba(24, 119, 242, 0.25);
      }
      .stButton > button[kind="primary"]:hover {
        background-color: #166FE5 !important;
        border-color: #166FE5 !important;
      }
      .stButton > button {
        border-radius: 8px !important;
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
            ("gpa_score_trend", "Biến thiên điểm GPA (-90 đến +99)", "Âm: điểm giảm so với đầu kỳ | Dương: điểm tăng."),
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


def apply_feature_values(values_dict: dict, profile_label: str):
    for col in FEATURE_COLS_32:
        val = values_dict[col]
        st.session_state[f"feat_{col}"] = int(val) if col in INT_FEATURE_COLS else float(val)
    st.session_state["feat_gpa_scale_4"] = gpa_100_to_4(values_dict["gpa_score_avg"])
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


# ==============================================================================
# BIỂU ĐỒ SẠCH & THÂN THIỆN
# ==============================================================================
def plot_probability_chart(probabilities: dict):
    labels = ["Green\n(An toàn)", "Amber\n(Cảnh báo sớm)", "Red\n(Nguy cơ cao)"]
    values = [probabilities[c] * 100.0 for c in CLASS_NAMES]
    colors = ["#31A24C", "#F59E0B", "#E41E3F"]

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
            color="#050505",
        )
    ax.set_ylim(0, 114)
    ax.set_ylabel("Xác suất (%)", fontsize=9.5, fontweight="bold", color="#65676B")
    ax.set_title("Biểu đồ xác suất dự đoán 3 mức cảnh báo", fontsize=11, fontweight="bold", color="#050505", pad=12)
    ax.grid(axis="y", linestyle="--", alpha=0.35, color="#CCD0D5", zorder=0)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("#DADDE1")
    ax.spines["bottom"].set_color("#DADDE1")
    ax.tick_params(colors="#65676B", labelsize=9.5)
    plt.tight_layout()
    return fig


def plot_models_comparison_chart(metrics_models: dict):
    names = list(metrics_models.keys())
    actual_f1 = [metrics_models[m]["actual_retrained"]["macro_f1"] for m in names]
    colors = ["#1877F2", "#4299E1", "#60A5FA", "#93C5FD", "#CBD5E1"]

    fig, ax = plt.subplots(figsize=(7.5, 3.5), dpi=140)
    fig.patch.set_facecolor("#FFFFFF")
    ax.set_facecolor("#FFFFFF")

    y_pos = list(range(len(names)))
    ax.barh(y_pos, actual_f1, color=colors[: len(names)], height=0.55, edgecolor="none", zorder=3)
    ax.set_yticks(y_pos)
    ax.set_yticklabels(names, fontsize=9.5, fontweight="bold", color="#050505")
    ax.invert_yaxis()
    ax.set_xlim(0.84, 0.96)
    ax.set_xlabel("Test Macro-F1 (thực tế sau huấn luyện lại)", fontsize=9.5, fontweight="bold", color="#65676B")
    ax.set_title("So sánh Macro-F1 thực tế của 5 mô hình trên tập Test (57,398 mẫu)", fontsize=11, fontweight="bold", color="#050505", pad=10)
    for i, v in enumerate(actual_f1):
        ax.text(v + 0.0015, i, f"{v:.4f}", va="center", fontsize=9.5, fontweight="bold", color="#050505")
    ax.grid(axis="x", linestyle="--", alpha=0.35, color="#CCD0D5", zorder=0)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("#DADDE1")
    ax.spines["bottom"].set_color("#DADDE1")
    ax.tick_params(colors="#65676B", labelsize=9.5)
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
    # TOP NAVBAR PHONG CÁCH FACEBOOK
    # --------------------------------------------------------------------------
    st.markdown(
        """
        <div class="fb-navbar">
          <div class="fb-brand">
            <div class="fb-logo">🎓</div>
            <div>
              <div class="fb-brand-title">StudentCare • Cảnh báo sớm Căng thẳng & Nguy cơ Học tập</div>
              <div class="fb-brand-sub">Bài tập lớn IT3190 — Nhóm 8, Trường CNTT&TT (SoICT), Đại học Bách khoa Hà Nội</div>
            </div>
          </div>
          <div class="fb-nav-pills">
            <span class="fb-pill">🤖 5 Mô hình ML</span>
            <span class="fb-pill-gray">📊 286,987 Hồ sơ</span>
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # --------------------------------------------------------------------------
    # SIDEBAR THÂN THIỆN KIỂU MENU FACEBOOK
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
              <div class="fb-side-title">Hiệu năng thực tế — {selected_model}</div>
              <div class="fb-kpi-grid">
                <div class="fb-kpi-box">
                  <div class="fb-kpi-lbl">Test Macro-F1</div>
                  <div class="fb-kpi-num fb-kpi-blue">{actual_m['macro_f1']:.4f}</div>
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
              <div style="font-size:0.75rem;color:#65676B;margin-top:0.5rem;">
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
              <b>💡 Lưu ý thân thiện:</b> Kết quả từ mô hình chỉ là <b>gợi ý hỗ trợ sớm</b> cho cố vấn học tập,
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
        # Thanh hồ sơ sinh viên kiểu Profile Card mini
        cur_gpa_100 = float(st.session_state["feat_gpa_score_avg"])
        cur_gpa_4 = gpa_100_to_4(cur_gpa_100)
        cur_pass = float(st.session_state["feat_pass_rate"]) * 100.0
        cur_burnout = float(st.session_state["feat_burnout_score"])
        cur_stress = float(st.session_state["feat_stress_level_scale"])
        gender_code = int(st.session_state["feat_gender_encoded"])
        avatar_icon = "👩‍🎓" if gender_code == 0 else ("👨‍🎓" if gender_code == 1 else "🧑‍🎓")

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
                  <div class="fb-stat-chip-val">{cur_gpa_4:.2f} / 4.00</div>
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

        # 6 tab nhập 32 đặc trưng trong thẻ trắng sạch
        group_tabs = st.tabs([g[0] for g in FEATURE_GROUPS])
        for g_tab, (g_title, fields) in zip(group_tabs, FEATURE_GROUPS):
            with g_tab:
                with st.container(border=True):
                    if "Học vụ" in g_title:
                        st.radio(
                            "Thang điểm nhập GPA hiện tại",
                            options=["Thang 4.0 (Việt Nam)", "Thang 100 (Gốc dữ liệu)"],
                            horizontal=True,
                            key="gpa_scale_mode",
                            help="Chọn Thang 4.0 để nhập GPA quen thuộc tại Việt Nam (0.00–4.00); hệ thống tự quy đổi sang thang 100 (× 25) khi dự đoán.",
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
                                        help="Nhập GPA theo thang 4.0 phổ biến tại đại học Việt Nam. Hệ thống tự quy đổi sang thang 100 (GPA × 25) để đưa vào mô hình.",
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

        st.markdown("")
        btn_col1, _ = st.columns([2.2, 4.4])
        with btn_col1:
            predict_clicked = st.button("🚀 Dự đoán mức cảnh báo (Predict)", type="primary", width="stretch")

        if predict_clicked:
            if st.session_state["gpa_scale_mode"] == "Thang 4.0 (Việt Nam)":
                st.session_state["feat_gpa_score_avg"] = gpa_4_to_100(st.session_state["feat_gpa_scale_4"])
            student_input = {col: st.session_state[f"feat_{col}"] for col in FEATURE_COLS_32}
            try:
                result = predict_student(student_input, model_name=selected_model)
                st.session_state["last_prediction"] = result
            except InputValidationError as err:
                st.error(f"Dữ liệu đầu vào chưa hợp lệ: {err}")
            except Exception as err:
                st.error(f"Đã xảy ra lỗi khi dự đoán: {err}")

        # Hiển thị kết quả dự đoán kiểu Feed Card thân thiện
        if "last_prediction" in st.session_state:
            res = st.session_state["last_prediction"]
            pred_label = res["predicted_label"]
            probs = res["probabilities"]
            rec = res["recommendation"]

            res_cls = {"Green": "fb-res-green", "Amber": "fb-res-amber", "Red": "fb-res-red"}[pred_label]
            badge_cls = {"Green": "fb-badge-green", "Amber": "fb-badge-amber", "Red": "fb-badge-red"}[pred_label]
            badge_icon = {"Green": "🟢", "Amber": "🟠", "Red": "🔴"}[pred_label]

            st.markdown("")
            st.markdown(
                f"""
                <div class="fb-result-banner {res_cls}">
                  <span class="fb-status-badge {badge_cls}">{badge_icon} Kết quả phân loại từ {res['model_name']}</span>
                  <h2 style="margin:0 0 0.3rem 0;font-size:1.35rem;color:#050505;">{rec['title']}</h2>
                  <p style="margin:0;color:#65676B;font-size:0.92rem;">
                    Xác suất lớp dự đoán: <b style="color:#050505;">{probs[pred_label]*100:.2f}%</b> &nbsp;•&nbsp;
                    GPA đầu vào: <b style="color:#050505;">{gpa_100_to_4(st.session_state['feat_gpa_score_avg']):.2f}/4.00</b>
                    ({st.session_state['feat_gpa_score_avg']:.1f}/100)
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
                    <small style="color:#050505;">{ACTION_RECOMMENDATIONS['Green']['typical_profile']}</small></div>""",
                    unsafe_allow_html=True,
                )
            with c2:
                st.markdown(
                    f"""<div class="fb-result-banner fb-res-amber" style="margin-bottom:0;">
                    <span class="fb-status-badge fb-badge-amber">🟠 Amber (1)</span><br/>
                    <small style="color:#050505;">{ACTION_RECOMMENDATIONS['Amber']['typical_profile']}</small></div>""",
                    unsafe_allow_html=True,
                )
            with c3:
                st.markdown(
                    f"""<div class="fb-result-banner fb-res-red" style="margin-bottom:0;">
                    <span class="fb-status-badge fb-badge-red">🔴 Red (2)</span><br/>
                    <small style="color:#050505;">{ACTION_RECOMMENDATIONS['Red']['typical_profile']}</small></div>""",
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
