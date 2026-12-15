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
# CẤU HÌNH TRANG & GIAO DIỆN HIỆN ĐẠI (MODERN SAAS DASHBOARD)
# ==============================================================================
st.set_page_config(
    page_title="IT3190 Nhóm 8 — Cảnh báo sớm căng thẳng sinh viên",
    page_icon="🎓",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
      @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

      html, body, [class*="css"] {
        font-family: 'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif;
      }

      /* Nền trang sáng nhẹ kiểu SaaS */
      .stApp {
        background-color: #F4F7FB;
      }

      /* Sidebar tinh tế */
      section[data-testid="stSidebar"] {
        background: linear-gradient(180deg, #FFFFFF 0%, #F1F5F9 100%);
        border-right: 1px solid #E2E8F0;
      }

      /* Hero Header hiện đại */
      .hero-banner {
        background: linear-gradient(120deg, #1E3A8A 0%, #2563EB 52%, #0EA5E9 100%);
        color: #FFFFFF;
        padding: 1.4rem 1.75rem;
        border-radius: 16px;
        margin-bottom: 1.1rem;
        box-shadow: 0 10px 25px rgba(37, 99, 235, 0.22);
      }
      .hero-badges {
        display: flex;
        flex-wrap: wrap;
        gap: 0.45rem;
        margin-bottom: 0.6rem;
      }
      .hero-badge {
        background: rgba(255, 255, 255, 0.18);
        border: 1px solid rgba(255, 255, 255, 0.30);
        color: #FFFFFF;
        font-size: 0.76rem;
        font-weight: 600;
        padding: 0.2rem 0.65rem;
        border-radius: 999px;
        backdrop-filter: blur(6px);
      }
      .hero-banner h1 {
        color: #FFFFFF;
        font-size: 1.55rem;
        margin: 0 0 0.3rem 0;
        font-weight: 800;
        letter-spacing: -0.02em;
      }
      .hero-banner p {
        color: #E0F2FE;
        margin: 0;
        font-size: 0.94rem;
      }

      /* Sidebar KPI card */
      .sidebar-kpi {
        background: linear-gradient(145deg, #EFF6FF 0%, #FFFFFF 100%);
        border: 1px solid #BFDBFE;
        border-radius: 12px;
        padding: 0.9rem 1rem;
        margin: 0.5rem 0 0.8rem 0;
        box-shadow: 0 2px 8px rgba(37, 99, 235, 0.08);
      }
      .sidebar-kpi-title {
        font-size: 0.78rem;
        font-weight: 700;
        text-transform: uppercase;
        letter-spacing: 0.04em;
        color: #1D4ED8;
        margin-bottom: 0.5rem;
      }
      .kpi-grid {
        display: grid;
        grid-template-columns: 1fr 1fr;
        gap: 0.45rem;
      }
      .kpi-item {
        background: #FFFFFF;
        border: 1px solid #E2E8F0;
        border-radius: 8px;
        padding: 0.45rem 0.55rem;
      }
      .kpi-label {
        font-size: 0.72rem;
        color: #64748B;
        font-weight: 500;
      }
      .kpi-val {
        font-size: 1.02rem;
        font-weight: 800;
        color: #0F172A;
      }
      .kpi-val-accent {
        color: #2563EB;
      }

      /* Thanh tóm tắt nhanh hồ sơ sinh viên */
      .live-strip {
        display: grid;
        grid-template-columns: repeat(4, 1fr);
        gap: 0.75rem;
        margin-bottom: 1rem;
      }
      .live-chip {
        background: #FFFFFF;
        border: 1px solid #E2E8F0;
        border-top: 3px solid #2563EB;
        border-radius: 12px;
        padding: 0.65rem 0.9rem;
        box-shadow: 0 2px 10px rgba(15, 23, 42, 0.04);
      }
      .live-chip.chip-purple { border-top-color: #7C3AED; }
      .live-chip.chip-amber  { border-top-color: #D97706; }
      .live-chip.chip-rose   { border-top-color: #E11D48; }
      .live-chip-label {
        font-size: 0.76rem;
        color: #64748B;
        font-weight: 600;
      }
      .live-chip-value {
        font-size: 1.18rem;
        font-weight: 800;
        color: #0F172A;
        margin-top: 0.1rem;
      }
      .live-chip-sub {
        font-size: 0.74rem;
        color: #475569;
      }

      /* Card trắng chứa form */
      .section-card {
        background: #FFFFFF;
        border: 1px solid #E2E8F0;
        border-radius: 14px;
        padding: 1rem 1.25rem;
        margin-bottom: 1rem;
        box-shadow: 0 4px 16px rgba(15, 23, 42, 0.04);
      }

      /* Thẻ kết quả dự đoán nổi bật */
      .result-hero {
        border-radius: 14px;
        padding: 1.25rem 1.5rem;
        color: #FFFFFF;
        margin-bottom: 1rem;
        box-shadow: 0 8px 20px rgba(15, 23, 42, 0.12);
      }
      .result-hero-green {
        background: linear-gradient(120deg, #059669 0%, #10B981 100%);
      }
      .result-hero-amber {
        background: linear-gradient(120deg, #D97706 0%, #F59E0B 100%);
      }
      .result-hero-red {
        background: linear-gradient(120deg, #B91C1C 0%, #EF4444 100%);
      }
      .result-hero h2 {
        color: #FFFFFF;
        margin: 0 0 0.3rem 0;
        font-size: 1.38rem;
        font-weight: 800;
      }
      .result-hero p {
        color: rgba(255, 255, 255, 0.93);
        margin: 0;
        font-size: 0.94rem;
      }

      /* 3 thẻ xác suất */
      .prob-card {
        background: #FFFFFF;
        border: 1px solid #E2E8F0;
        border-radius: 12px;
        padding: 0.85rem 1rem;
        text-align: center;
        box-shadow: 0 3px 12px rgba(15, 23, 42, 0.04);
      }
      .prob-green { border-top: 4px solid #16A34A; }
      .prob-amber { border-top: 4px solid #D97706; }
      .prob-red   { border-top: 4px solid #DC2626; }
      .prob-title {
        font-size: 0.82rem;
        font-weight: 600;
        color: #475569;
      }
      .prob-num {
        font-size: 1.55rem;
        font-weight: 800;
        color: #0F172A;
        margin-top: 0.15rem;
      }

      /* Thẻ cấp độ ở tab Tổng quan */
      .level-card {
        border-radius: 12px;
        padding: 1rem 1.1rem;
        border: 1.5px solid;
        height: 100%;
      }
      .level-green { background: #F0FDF4; border-color: #86EFAC; color: #14532D; }
      .level-amber { background: #FFFBEB; border-color: #FCD34D; color: #78350F; }
      .level-red   { background: #FEF2F2; border-color: #FCA5A5; color: #7F1D1D; }

      /* Thẻ lưu ý đạo đức */
      .disclaimer-box {
        background: #EFF6FF;
        border: 1px solid #BFDBFE;
        border-left: 4px solid #2563EB;
        border-radius: 10px;
        padding: 0.75rem 0.95rem;
        font-size: 0.84rem;
        color: #1E3A8A;
      }

      /* Làm đẹp các Tabs kiểu pill hiện đại */
      .stTabs [data-baseweb="tab-list"] {
        gap: 0.4rem;
        background: #E2E8F0;
        padding: 0.3rem;
        border-radius: 12px;
      }
      .stTabs [data-baseweb="tab"] {
        border-radius: 9px;
        padding: 0.45rem 0.9rem;
        font-weight: 600;
        color: #334155;
        background: transparent;
      }
      .stTabs [aria-selected="true"] {
        background: #FFFFFF !important;
        color: #1D4ED8 !important;
        box-shadow: 0 2px 6px rgba(15, 23, 42, 0.08);
      }

      /* Nút bấm bo tròn hiện đại */
      .stButton > button {
        border-radius: 10px;
        font-weight: 600;
        padding: 0.5rem 1rem;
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
    """Quy đổi GPA thang 100 sang thang 4.0 (Việt Nam)."""
    return round(max(0.0, min(4.0, float(val_100) / 25.0)), 2)


def gpa_4_to_100(val_4: float) -> float:
    """Quy đổi GPA thang 4.0 (Việt Nam) sang thang 100 cho mô hình."""
    return round(max(0.0, min(100.0, float(val_4) * 25.0)), 2)


def init_form_state(feature_stats: dict):
    """Khởi tạo giá trị mặc định từ thống kê thực tế trên Train Full trong sample_students.json."""
    if "active_profile_label" not in st.session_state:
        st.session_state["active_profile_label"] = "Giá trị mặc định (thống kê Train Full)"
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
    """Nạp bộ 32 giá trị vào session_state (đồng bộ cả thang 4.0 và thang 100)."""
    for col in FEATURE_COLS_32:
        val = values_dict[col]
        st.session_state[f"feat_{col}"] = int(val) if col in INT_FEATURE_COLS else float(val)
    st.session_state["feat_gpa_scale_4"] = gpa_100_to_4(values_dict["gpa_score_avg"])
    st.session_state["active_profile_label"] = profile_label
    st.session_state.pop("last_prediction", None)


def on_reset_defaults(feature_stats: dict):
    """Callback đặt lại toàn bộ form về mặc định (chạy trước khi widget khởi tạo, không gây lỗi)."""
    defaults = {col: feature_stats[col]["default"] for col in FEATURE_COLS_32}
    apply_feature_values(defaults, "Giá trị mặc định (thống kê Train Full)")


def on_load_sample(sample_list: list):
    """Callback nạp hồ sơ mẫu đang chọn trong sidebar."""
    chosen_label = st.session_state.get("selected_sample_label")
    chosen = next((s for s in sample_list if s["label"] == chosen_label), sample_list[0])
    apply_feature_values(chosen["features"], chosen["label"])


def on_gpa_4_change():
    """Đồng bộ thang 4.0 -> thang 100 ngay khi người dùng chỉnh GPA thang 4.0."""
    st.session_state["feat_gpa_score_avg"] = gpa_4_to_100(st.session_state["feat_gpa_scale_4"])


def on_gpa_100_change():
    """Đồng bộ thang 100 -> thang 4.0 ngay khi người dùng chỉnh GPA thang 100."""
    st.session_state["feat_gpa_scale_4"] = gpa_100_to_4(st.session_state["feat_gpa_score_avg"])


# ==============================================================================
# BIỂU ĐỒ HIỆN ĐẠI
# ==============================================================================
def plot_probability_chart(probabilities: dict):
    """Vẽ biểu đồ cột hiện đại so sánh xác suất 3 lớp Green / Amber / Red."""
    labels = ["Green\n(An toàn)", "Amber\n(Cảnh báo sớm)", "Red\n(Nguy cơ cao)"]
    values = [probabilities[c] * 100.0 for c in CLASS_NAMES]
    colors = ["#10B981", "#F59E0B", "#EF4444"]

    fig, ax = plt.subplots(figsize=(6.2, 3.5), dpi=140)
    fig.patch.set_facecolor("#FFFFFF")
    ax.set_facecolor("#FFFFFF")

    bars = ax.bar(labels, values, color=colors, width=0.50, edgecolor="none", zorder=3)
    for bar, v in zip(bars, values):
        ax.text(
            bar.get_x() + bar.get_width() / 2.0,
            min(v + 2.8, 104.0),
            f"{v:.2f}%",
            ha="center",
            va="bottom",
            fontsize=10.5,
            fontweight="bold",
            color="#0F172A",
        )
    ax.set_ylim(0, 114)
    ax.set_ylabel("Xác suất dự đoán (%)", fontsize=9.5, fontweight="bold", color="#334155")
    ax.set_title("Phân bố xác suất 3 mức cảnh báo", fontsize=11, fontweight="bold", color="#0F172A", pad=12)
    ax.grid(axis="y", linestyle="--", alpha=0.4, color="#CBD5E1", zorder=0)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("#CBD5E1")
    ax.spines["bottom"].set_color("#CBD5E1")
    ax.tick_params(colors="#334155", labelsize=9.5)
    plt.tight_layout()
    return fig


def plot_models_comparison_chart(metrics_models: dict):
    """Vẽ biểu đồ thanh ngang so sánh Macro-F1 thực tế của 5 mô hình."""
    names = list(metrics_models.keys())
    actual_f1 = [metrics_models[m]["actual_retrained"]["macro_f1"] for m in names]
    colors = ["#2563EB", "#0EA5E9", "#6366F1", "#8B5CF6", "#94A3B8"]

    fig, ax = plt.subplots(figsize=(7.6, 3.6), dpi=140)
    fig.patch.set_facecolor("#FFFFFF")
    ax.set_facecolor("#FFFFFF")

    y_pos = list(range(len(names)))
    ax.barh(y_pos, actual_f1, color=colors[: len(names)], height=0.55, edgecolor="none", zorder=3)
    ax.set_yticks(y_pos)
    ax.set_yticklabels(names, fontsize=9.5, fontweight="bold", color="#1E293B")
    ax.invert_yaxis()
    ax.set_xlim(0.84, 0.96)
    ax.set_xlabel("Test Macro-F1 (thực tế sau huấn luyện lại)", fontsize=9.5, fontweight="bold", color="#334155")
    ax.set_title("So sánh Macro-F1 thực tế của 5 mô hình trên tập Test (57,398 mẫu)", fontsize=11, fontweight="bold", color="#0F172A", pad=10)
    for i, v in enumerate(actual_f1):
        ax.text(v + 0.0015, i, f"{v:.4f}", va="center", fontsize=9.5, fontweight="bold", color="#0F172A")
    ax.grid(axis="x", linestyle="--", alpha=0.4, color="#CBD5E1", zorder=0)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("#CBD5E1")
    ax.spines["bottom"].set_color("#CBD5E1")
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
    # HERO HEADER
    # --------------------------------------------------------------------------
    st.markdown(
        """
        <div class="hero-banner">
          <div class="hero-badges">
            <span class="hero-badge">🎓 IT3190 • Nhóm 8 • SoICT — HUST</span>
            <span class="hero-badge">🤖 5 Mô hình Machine Learning</span>
            <span class="hero-badge">📊 286,987 Hồ sơ sinh viên</span>
          </div>
          <h1>Hệ thống Cảnh báo sớm Căng thẳng & Nguy cơ Học tập Sinh viên</h1>
          <p>Phân loại sớm 3 mức cảnh báo (Green • Amber • Red) từ dữ liệu học vụ, hành vi LMS và tâm lý học đường</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # --------------------------------------------------------------------------
    # SIDEBAR: CHỌN MÔ HÌNH & NẠP HỒ SƠ MẪU
    # --------------------------------------------------------------------------
    with st.sidebar:
        st.markdown("### ⚙️ Cấu hình dự đoán")

        selected_model = st.selectbox(
            "Chọn mô hình Machine Learning",
            options=available_models,
            index=0,  # Mặc định HistGBDT (HGB-4)
            help="Tất cả 5 mô hình đều được huấn luyện trên 229,589 mẫu Train Full và đánh giá trên 57,398 mẫu Test.",
        )
        _ = get_cached_model(selected_model)

        m_info = models_metrics[selected_model]
        actual_m = m_info["actual_retrained"]
        ref_m = m_info["report_reference"]

        st.markdown(
            f"""
            <div class="sidebar-kpi">
              <div class="sidebar-kpi-title">Hiệu năng thực tế — {selected_model}</div>
              <div class="kpi-grid">
                <div class="kpi-item">
                  <div class="kpi-label">Test Macro-F1</div>
                  <div class="kpi-val kpi-val-accent">{actual_m['macro_f1']:.4f}</div>
                </div>
                <div class="kpi-item">
                  <div class="kpi-label">Test Accuracy</div>
                  <div class="kpi-val">{actual_m['accuracy']*100:.2f}%</div>
                </div>
                <div class="kpi-item">
                  <div class="kpi-label">F1 lớp Amber</div>
                  <div class="kpi-val">{actual_m['per_class']['Amber']['f1']:.4f}</div>
                </div>
                <div class="kpi-item">
                  <div class="kpi-label">Macro ROC-AUC</div>
                  <div class="kpi-val">{actual_m['macro_roc_auc']:.4f}</div>
                </div>
              </div>
              <div style="font-size:0.74rem;color:#64748B;margin-top:0.45rem;">
                Tham khảo báo cáo PDF: Macro-F1 = <b>{ref_m['test_macro_f1']:.4f}</b>
              </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        st.divider()
        st.markdown("### 📋 Nạp nhanh hồ sơ mẫu")
        sample_labels = [s["label"] for s in sample_list]
        st.selectbox(
            "Chọn hồ sơ sinh viên thực tế (từ tập Test)",
            options=sample_labels,
            index=0,
            key="selected_sample_label",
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
            <div class="disclaimer-box">
              <b>Lưu ý sử dụng:</b> Kết quả từ mô hình chỉ là <b>tín hiệu gợi ý hỗ trợ sớm</b> cho cố vấn học tập,
              <b>không phải</b> chẩn đoán tâm lý hay kết luận chắc chắn về tình trạng sinh viên.
              Quyết định đánh giá cuối cùng luôn thuộc về nhà trường và chuyên gia tư vấn.
            </div>
            """,
            unsafe_allow_html=True,
        )

    # --------------------------------------------------------------------------
    # HAI TAB CHÍNH: DỰ ĐOÁN & TỔNG QUAN
    # --------------------------------------------------------------------------
    tab_predict, tab_overview = st.tabs(["🔍 Dự đoán mức cảnh báo", "📊 Tổng quan đề tài & 5 mô hình"])

    # ==========================================================================
    # TAB 1: NHẬP DỮ LIỆU & DỰ ĐOÁN
    # ==========================================================================
    with tab_predict:
        # Thanh chỉ số nhanh của hồ sơ đang nhập
        cur_gpa_100 = float(st.session_state["feat_gpa_score_avg"])
        cur_gpa_4 = gpa_100_to_4(cur_gpa_100)
        cur_pass = float(st.session_state["feat_pass_rate"]) * 100.0
        cur_burnout = float(st.session_state["feat_burnout_score"])
        cur_stress = float(st.session_state["feat_stress_level_scale"])

        st.markdown(
            f"""
            <div class="live-strip">
              <div class="live-chip">
                <div class="live-chip-label">🎯 GPA hiện tại (thang 4.0)</div>
                <div class="live-chip-value">{cur_gpa_4:.2f} / 4.00</div>
                <div class="live-chip-sub">Quy đổi mô hình: {cur_gpa_100:.1f} / 100</div>
              </div>
              <div class="live-chip chip-purple">
                <div class="live-chip-label">📈 Tỷ lệ qua môn</div>
                <div class="live-chip-value">{cur_pass:.1f}%</div>
                <div class="live-chip-sub">pass_rate = {cur_pass/100:.2f}</div>
              </div>
              <div class="live-chip chip-amber">
                <div class="live-chip-label">🔥 Điểm kiệt sức</div>
                <div class="live-chip-value">{cur_burnout:.1f} / 10</div>
                <div class="live-chip-sub">burnout_score</div>
              </div>
              <div class="live-chip chip-rose">
                <div class="live-chip-label">⚡ Mức căng thẳng</div>
                <div class="live-chip-value">{cur_stress:.1f} / 10</div>
                <div class="live-chip-sub">stress_level_scale</div>
              </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        st.caption(
            f"**Hồ sơ đang mở:** `{st.session_state['active_profile_label']}`  •  "
            f"**Mô hình:** `{selected_model}` (Macro-F1 thực tế: `{actual_m['macro_f1']:.4f}`)"
        )

        group_tabs = st.tabs([g[0] for g in FEATURE_GROUPS])
        for g_tab, (g_title, fields) in zip(group_tabs, FEATURE_GROUPS):
            with g_tab:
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
            predict_clicked = st.button("🚀 Dự đoán (Predict)", type="primary", width="stretch")

        if predict_clicked:
            # Đảm bảo đồng bộ GPA thang 4.0 -> thang 100 nếu đang ở chế độ thang 4.0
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

        # Hiển thị kết quả dự đoán nếu đã bấm Predict
        if "last_prediction" in st.session_state:
            res = st.session_state["last_prediction"]
            pred_label = res["predicted_label"]
            probs = res["probabilities"]
            rec = res["recommendation"]

            hero_cls = {
                "Green": "result-hero-green",
                "Amber": "result-hero-amber",
                "Red": "result-hero-red",
            }[pred_label]
            badge_icon = {"Green": "🟢", "Amber": "🟠", "Red": "🔴"}[pred_label]

            st.divider()
            st.markdown(
                f"""
                <div class="result-hero {hero_cls}">
                  <h2>{badge_icon} Mức cảnh báo dự đoán: {rec['title']}</h2>
                  <p>
                    <b>Mô hình:</b> {res['model_name']} &nbsp;•&nbsp;
                    <b>Xác suất lớp dự đoán:</b> {probs[pred_label]*100:.2f}% &nbsp;•&nbsp;
                    <b>GPA đầu vào:</b> {gpa_100_to_4(st.session_state['feat_gpa_score_avg']):.2f}/4.00 ({st.session_state['feat_gpa_score_avg']:.1f}/100)
                  </p>
                </div>
                """,
                unsafe_allow_html=True,
            )

            p1, p2, p3 = st.columns(3)
            with p1:
                st.markdown(
                    f"""<div class="prob-card prob-green">
                      <div class="prob-title">🟢 Green — An toàn</div>
                      <div class="prob-num">{probs['Green']*100:.2f}%</div>
                    </div>""",
                    unsafe_allow_html=True,
                )
            with p2:
                st.markdown(
                    f"""<div class="prob-card prob-amber">
                      <div class="prob-title">🟠 Amber — Cảnh báo sớm</div>
                      <div class="prob-num">{probs['Amber']*100:.2f}%</div>
                    </div>""",
                    unsafe_allow_html=True,
                )
            with p3:
                st.markdown(
                    f"""<div class="prob-card prob-red">
                      <div class="prob-title">🔴 Red — Nguy cơ cao</div>
                      <div class="prob-num">{probs['Red']*100:.2f}%</div>
                    </div>""",
                    unsafe_allow_html=True,
                )

            st.markdown("")
            chart_col, rec_col = st.columns([1.1, 1.0])
            with chart_col:
                fig = plot_probability_chart(probs)
                st.pyplot(fig, width="stretch")
                plt.close(fig)

            with rec_col:
                st.markdown("#### 💡 Giải thích ý nghĩa & Khuyến nghị hành động (Bảng 5.1)")
                st.info(
                    f"**Đặc trưng nhận diện điển hình:** {rec['typical_profile']}\n\n"
                    f"**Hình thức phản hồi đề xuất:** {rec['action']}\n\n"
                    f"**Đơn vị phối hợp:** {rec['unit']}"
                )
                st.warning(
                    "**Diễn giải thận trọng:** Xác suất hiển thị là ước lượng thống kê của mô hình dựa trên dữ liệu "
                    "huấn luyện, không thể hiện mức độ chắc chắn tuyệt đối và không thay thế đánh giá thực tế "
                    "của cố vấn học tập hay chuyên gia tâm lý."
                )

    # ==========================================================================
    # TAB 2: TỔNG QUAN ĐỀ TÀI & 5 MÔ HÌNH
    # ==========================================================================
    with tab_overview:
        st.subheader("1. Mục tiêu bài toán & Phương pháp")
        st.markdown(
            """
            - **Đề tài:** Phát hiện sớm tình trạng căng thẳng và nguy cơ học tập của sinh viên dựa trên dữ liệu hành vi LMS và tâm lý học đường (*Student Early Stress Detection*, 286,987 hồ sơ sạch, 32 đặc trưng đầu vào hợp lệ).
            - **Mục tiêu:** Phân loại sớm hồ sơ sinh viên vào 3 mức cảnh báo (`Green`, `Amber`, `Red`) để cố vấn học tập chủ động hỗ trợ từ giữa kỳ thay vì chờ điểm cuối kỳ.
            - **Phương pháp:** Toàn bộ 5 mô hình sử dụng chung bộ biến đổi `StudentFeatureEngineer` (nén logarit giữ dấu hai biến hành vi LMS lệch mạnh, kiến tạo 9 đặc trưng tương tác tâm lý – học tập) và tổ chức thành **2 nhánh Pipeline** (`linear_nn` 42 biến có chuẩn hóa Z-score; `tree` 44 biến giữ nguyên thang đo gốc), huấn luyện trên `229,589` mẫu `Train Full` và đánh giá trên `57,398` mẫu `Test` (`SEED = 42`).
            """
        )

        c1, c2, c3 = st.columns(3)
        with c1:
            st.markdown(
                f"""<div class="level-card level-green"><b>🟢 {ACTION_RECOMMENDATIONS['Green']['title']}</b><br/>
                <small>{ACTION_RECOMMENDATIONS['Green']['typical_profile']}</small></div>""",
                unsafe_allow_html=True,
            )
        with c2:
            st.markdown(
                f"""<div class="level-card level-amber"><b>🟠 {ACTION_RECOMMENDATIONS['Amber']['title']}</b><br/>
                <small>{ACTION_RECOMMENDATIONS['Amber']['typical_profile']}</small></div>""",
                unsafe_allow_html=True,
            )
        with c3:
            st.markdown(
                f"""<div class="level-card level-red"><b>🔴 {ACTION_RECOMMENDATIONS['Red']['title']}</b><br/>
                <small>{ACTION_RECOMMENDATIONS['Red']['typical_profile']}</small></div>""",
                unsafe_allow_html=True,
            )

        st.markdown("")
        st.subheader("2. Danh sách 5 mô hình hỗ trợ & Macro-F1 thực tế")
        st.caption(
            f"Nguồn số liệu thực tế: `artifacts/model_metrics.json` "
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
