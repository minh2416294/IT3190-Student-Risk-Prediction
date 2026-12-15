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
# CẤU HÌNH TRANG & GIAO DIỆN XANH DƯƠNG / TRẮNG CHUYÊN NGHIỆP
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
      .main-header {
        background: linear-gradient(135deg, #1E3A8A 0%, #2563EB 100%);
        color: #FFFFFF;
        padding: 1.25rem 1.5rem;
        border-radius: 12px;
        margin-bottom: 1rem;
        box-shadow: 0 4px 12px rgba(30, 58, 138, 0.15);
      }
      .main-header h1 {
        color: #FFFFFF;
        font-size: 1.5rem;
        margin: 0 0 0.25rem 0;
        font-weight: 700;
      }
      .main-header p {
        color: #DBEAFE;
        margin: 0;
        font-size: 0.95rem;
      }
      .info-card {
        background: #F8FAFC;
        border: 1px solid #E2E8F0;
        border-left: 4px solid #2563EB;
        border-radius: 8px;
        padding: 0.9rem 1.1rem;
        margin-bottom: 0.75rem;
      }
      .result-card {
        border-radius: 12px;
        padding: 1.15rem 1.35rem;
        margin-bottom: 1rem;
        border: 1.5px solid;
      }
      .result-green {
        background-color: #F0FDF4;
        border-color: #16A34A;
        color: #14532D;
      }
      .result-amber {
        background-color: #FFFBEB;
        border-color: #D97706;
        color: #78350F;
      }
      .result-red {
        background-color: #FEF2F2;
        border-color: #DC2626;
        color: #7F1D1D;
      }
      .disclaimer-box {
        background: #EFF6FF;
        border: 1px solid #BFDBFE;
        border-radius: 8px;
        padding: 0.75rem 1rem;
        font-size: 0.88rem;
        color: #1E3A8A;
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
        "1. Nhân khẩu & KT-XH",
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
        "2. Tài chính",
        [
            ("scholarship_holder", "Đang nhận học bổng hỗ trợ", "0: Không | 1: Có."),
            ("tuition_up_to_date", "Hoàn thành học phí đúng hạn", "0: Đang nợ học phí | 1: Đã đóng đủ."),
        ],
    ),
    (
        "3. Học vấn đầu vào",
        [
            ("admission_grade", "Điểm trúng tuyển đầu vào (0–100)", "Điểm xét tuyển đầu vào quy đổi thang 100."),
            ("prior_qualification_grade", "Điểm học lực bậc trước (0–100)", "Điểm học lực trước khi vào đại học (thang 100)."),
            ("prior_attempts", "Số lần từng học lại / thi lại", "Số lần học lại học phần trước đó (0–6+ lần)."),
        ],
    ),
    (
        "4. Học vụ",
        [
            ("gpa_score_avg", "Điểm GPA trung bình hiện tại (0–100)", "Điểm trung bình tích lũy quy đổi thang 100."),
            ("gpa_score_trend", "Biến thiên điểm GPA (-90 đến +99)", "Âm: điểm giảm so với đầu kỳ | Dương: điểm tăng."),
            ("pass_rate", "Tỷ lệ môn / tín chỉ đạt yêu cầu (0–1)", "Ví dụ 0.85 tương ứng qua 85% số môn đăng ký."),
            ("first_assessment_score", "Điểm bài đánh giá đầu kỳ (0–100)", "Điểm kiểm tra / đánh giá đầu tiên trong kỳ."),
            ("study_hours_per_week", "Số giờ tự học mỗi tuần", "Thời lượng tự học trung bình hằng tuần (giờ)."),
            ("study_load", "Khối lượng tín chỉ / đơn vị học tập", "Tổng khối lượng học phần đăng ký trong kỳ."),
        ],
    ),
    (
        "5. Hành vi LMS",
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
        "6. Tâm lý & Sinh lý - XH",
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
# TẢI DỮ LIỆU & CACHE ARTIFACT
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


def init_form_state(feature_stats: dict):
    """Khởi tạo giá trị mặc định từ thống kê thực tế trên Train Full trong sample_students.json."""
    if "active_profile_label" not in st.session_state:
        st.session_state["active_profile_label"] = "Giá trị mặc định (thống kê Train Full)"
    for col in FEATURE_COLS_32:
        key = f"feat_{col}"
        if key not in st.session_state:
            val = feature_stats[col]["default"]
            st.session_state[key] = int(val) if col in INT_FEATURE_COLS else float(val)


def apply_feature_values(values_dict: dict, profile_label: str):
    """Nạp một bộ 32 giá trị vào session_state của form."""
    for col in FEATURE_COLS_32:
        val = values_dict[col]
        st.session_state[f"feat_{col}"] = int(val) if col in INT_FEATURE_COLS else float(val)
    st.session_state["active_profile_label"] = profile_label


def reset_to_defaults(feature_stats: dict):
    defaults = {col: feature_stats[col]["default"] for col in FEATURE_COLS_32}
    apply_feature_values(defaults, "Giá trị mặc định (thống kê Train Full)")


def plot_probability_chart(probabilities: dict):
    """Vẽ biểu đồ cột so sánh xác suất 3 lớp Green / Amber / Red."""
    labels = ["Green\n(An toàn)", "Amber\n(Cảnh báo sớm)", "Red\n(Nguy cơ cao)"]
    values = [probabilities[c] * 100.0 for c in CLASS_NAMES]
    colors = ["#16A34A", "#D97706", "#DC2626"]

    fig, ax = plt.subplots(figsize=(6.2, 3.4), dpi=130)
    bars = ax.bar(labels, values, color=colors, width=0.52, edgecolor="#1E293B", linewidth=0.8)
    for bar, v in zip(bars, values):
        ax.text(
            bar.get_x() + bar.get_width() / 2.0,
            min(v + 2.5, 103.0),
            f"{v:.2f}%",
            ha="center",
            va="bottom",
            fontsize=10,
            fontweight="bold",
            color="#0F172A",
        )
    ax.set_ylim(0, 112)
    ax.set_ylabel("Xác suất dự đoán (%)", fontsize=10, fontweight="bold")
    ax.set_title("Phân bố xác suất dự đoán của 3 mức cảnh báo", fontsize=11, fontweight="bold", pad=10)
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    plt.tight_layout()
    return fig


def plot_models_comparison_chart(metrics_models: dict):
    """Vẽ biểu đồ so sánh Macro-F1 thực tế của 5 mô hình."""
    names = list(metrics_models.keys())
    actual_f1 = [metrics_models[m]["actual_retrained"]["macro_f1"] for m in names]
    colors = ["#1D4ED8" if i == 0 else "#60A5FA" for i in range(len(names))]

    fig, ax = plt.subplots(figsize=(7.5, 3.6), dpi=130)
    y_pos = list(range(len(names)))
    ax.barh(y_pos, actual_f1, color=colors, height=0.55, edgecolor="#1E293B", linewidth=0.7)
    ax.set_yticks(y_pos)
    ax.set_yticklabels(names, fontsize=9.5, fontweight="bold")
    ax.invert_yaxis()
    ax.set_xlim(0.84, 0.96)
    ax.set_xlabel("Test Macro-F1 (thực tế sau huấn luyện lại)", fontsize=10, fontweight="bold")
    ax.set_title("So sánh Macro-F1 thực tế của 5 mô hình trên tập Test (57,398 mẫu)", fontsize=11, fontweight="bold")
    for i, v in enumerate(actual_f1):
        ax.text(v + 0.0015, i, f"{v:.4f}", va="center", fontsize=9.5, fontweight="bold", color="#0F172A")
    ax.grid(axis="x", linestyle="--", alpha=0.35)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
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
    # HEADER
    # --------------------------------------------------------------------------
    st.markdown(
        """
        <div class="main-header">
          <h1>🎓 Hệ thống Cảnh báo sớm Căng thẳng & Nguy cơ Học tập Sinh viên</h1>
          <p>Đồ án môn Học máy & Khai phá dữ liệu (IT3190) — Nhóm 8, Trường CNTT&TT (SoICT), Đại học Bách khoa Hà Nội</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # --------------------------------------------------------------------------
    # SIDEBAR: CHỌN MÔ HÌNH & NẠP HỒ SƠ MẪU
    # --------------------------------------------------------------------------
    with st.sidebar:
        st.header("⚙️ Cấu hình dự đoán")

        selected_model = st.selectbox(
            "Chọn mô hình Machine Learning",
            options=available_models,
            index=0,  # Mặc định HistGBDT (HGB-4)
            help="Tất cả 5 mô hình đều được huấn luyện trên cùng 229,589 mẫu Train Full và đánh giá trên 57,398 mẫu Test.",
        )

        # Nạp trước model vào cache
        _ = get_cached_model(selected_model)

        m_info = models_metrics[selected_model]
        actual_m = m_info["actual_retrained"]
        ref_m = m_info["report_reference"]

        st.markdown(
            f"""
            <div class="info-card">
              <b>Mô hình đang chọn:</b> {selected_model}<br/>
              <b>Test Macro-F1 (thực tế):</b> <code>{actual_m['macro_f1']:.4f}</code><br/>
              <b>Test Accuracy:</b> <code>{actual_m['accuracy']*100:.2f}%</code><br/>
              <b>F1 lớp Amber:</b> <code>{actual_m['per_class']['Amber']['f1']:.4f}</code><br/>
              <b>Macro ROC-AUC:</b> <code>{actual_m['macro_roc_auc']:.4f}</code><br/>
              <span style="font-size:0.82rem;color:#475569;">(Tham khảo trong báo cáo PDF: Macro-F1 = {ref_m['test_macro_f1']:.4f})</span>
            </div>
            """,
            unsafe_allow_html=True,
        )

        st.divider()
        st.subheader("📋 Nạp nhanh hồ sơ mẫu")
        sample_labels = [s["label"] for s in sample_list]
        chosen_sample_label = st.selectbox(
            "Chọn hồ sơ sinh viên thực tế (từ tập Test)",
            options=sample_labels,
            index=0,
        )
        chosen_sample = next(s for s in sample_list if s["label"] == chosen_sample_label)

        col_s1, col_s2 = st.columns(2)
        with col_s1:
            if st.button("📥 Nạp mẫu", use_container_width=True, type="primary"):
                apply_feature_values(chosen_sample["features"], chosen_sample["label"])
                st.session_state.pop("last_prediction", None)
                st.rerun()
        with col_s2:
            if st.button("🔄 Đặt lại", use_container_width=True):
                reset_to_defaults(feature_stats)
                st.session_state.pop("last_prediction", None)
                st.rerun()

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
        st.caption(
            f"**Nguồn dữ liệu đang hiển thị trong form:** `{st.session_state['active_profile_label']}`  |  "
            f"**Mô hình:** `{selected_model}` (Macro-F1 thực tế: `{actual_m['macro_f1']:.4f}`)"
        )

        group_tabs = st.tabs([g[0] for g in FEATURE_GROUPS])
        for g_tab, (_, fields) in zip(group_tabs, FEATURE_GROUPS):
            with g_tab:
                cols_ui = st.columns(2)
                for idx, (col_name, label_vi, help_text) in enumerate(fields):
                    with cols_ui[idx % 2]:
                        key = f"feat_{col_name}"
                        low, high = FEATURE_BOUNDS[col_name]

                        if col_name == "gender_encoded":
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
        btn_col1, btn_col2, _ = st.columns([2, 1.4, 3])
        with btn_col1:
            predict_clicked = st.button("🚀 Dự đoán (Predict)", type="primary", use_container_width=True)
        with btn_col2:
            if st.button("🔄 Đặt lại form mặc định", use_container_width=True, key="reset_main_btn"):
                reset_to_defaults(feature_stats)
                st.session_state.pop("last_prediction", None)
                st.rerun()

        if predict_clicked:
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

            css_cls = {
                "Green": "result-green",
                "Amber": "result-amber",
                "Red": "result-red",
            }[pred_label]
            badge_icon = {"Green": "🟢", "Amber": "🟠", "Red": "🔴"}[pred_label]

            st.divider()
            st.subheader("Kết quả dự đoán từ mô hình")

            st.markdown(
                f"""
                <div class="result-card {css_cls}">
                  <h3 style="margin:0 0 0.35rem 0;">{badge_icon} Mức cảnh báo dự đoán: {rec['title']}</h3>
                  <p style="margin:0;">
                    <b>Mô hình thực hiện:</b> {res['model_name']} &nbsp;|&nbsp;
                    <b>Xác suất lớp dự đoán:</b> {probs[pred_label]*100:.2f}%
                  </p>
                </div>
                """,
                unsafe_allow_html=True,
            )

            m_col1, m_col2, m_col3 = st.columns(3)
            m_col1.metric("🟢 Xác suất Green (An toàn)", f"{probs['Green']*100:.2f}%")
            m_col2.metric("🟠 Xác suất Amber (Cảnh báo sớm)", f"{probs['Amber']*100:.2f}%")
            m_col3.metric("🔴 Xác suất Red (Nguy cơ cao)", f"{probs['Red']*100:.2f}%")

            chart_col, rec_col = st.columns([1.15, 1.0])
            with chart_col:
                fig = plot_probability_chart(probs)
                st.pyplot(fig, use_container_width=True)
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
                f"""<div class="result-card result-green"><b>🟢 {ACTION_RECOMMENDATIONS['Green']['title']}</b><br/>
                <small>{ACTION_RECOMMENDATIONS['Green']['typical_profile']}</small></div>""",
                unsafe_allow_html=True,
            )
        with c2:
            st.markdown(
                f"""<div class="result-card result-amber"><b>🟠 {ACTION_RECOMMENDATIONS['Amber']['title']}</b><br/>
                <small>{ACTION_RECOMMENDATIONS['Amber']['typical_profile']}</small></div>""",
                unsafe_allow_html=True,
            )
        with c3:
            st.markdown(
                f"""<div class="result-card result-red"><b>🔴 {ACTION_RECOMMENDATIONS['Red']['title']}</b><br/>
                <small>{ACTION_RECOMMENDATIONS['Red']['typical_profile']}</small></div>""",
                unsafe_allow_html=True,
            )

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
        st.dataframe(df_metrics, use_container_width=True, hide_index=True)

        fig_cmp = plot_models_comparison_chart(models_metrics)
        st.pyplot(fig_cmp, use_container_width=True)
        plt.close(fig_cmp)


if __name__ == "__main__":
    main()
