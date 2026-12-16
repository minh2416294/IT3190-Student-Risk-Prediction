# Web Demo — Phát hiện sớm Căng thẳng và Nguy cơ Học tập Sinh viên (IT3190 – Nhóm 8)

Ứng dụng Web Demo bằng **Streamlit** phục vụ trình diễn Bài tập lớn học phần *Nhập môn Học máy và Khai phá dữ liệu (IT3190)* — Trường CNTT&TT (SoICT), Đại học Bách khoa Hà Nội.

## 1. Cấu trúc thư mục dự án

```text
archive/
├── BTL_IT3190_Nhom8.pdf           # Báo cáo chính thức (không có trong repo, bị .gitignore bỏ qua)
├── notebook25afb1311a.ipynb       # Notebook thực nghiệm chính thức
├── final_student_dataset.csv      # Bộ dữ liệu gốc (289,161 bản ghi, 39 cột); không có trong repo, bị .gitignore bỏ qua
├── data_dictionary.csv            # Từ điển mô tả thuộc tính
├── src/
│   ├── __init__.py
│   ├── config.py                  # Danh sách 32 đặc trưng, nhãn, thông số tham khảo & Bảng 5.1
│   ├── features.py                # StudentFeatureEngineer & build_model_pipeline (2 nhánh)
│   └── predictor.py               # Tầng nạp/cache 5 model, validate 32 đầu vào & dự đoán
├── artifacts/
│   ├── models/                    # 5 Pipeline hoàn chỉnh (.joblib, compress=3)
│   │   ├── histgbdt.joblib
│   │   ├── random_forest.joblib
│   │   ├── ann.joblib
│   │   ├── decision_tree.joblib
│   │   └── logistic_regression.joblib
│   ├── model_metrics.json         # Chỉ số đánh giá thực tế & tham khảo báo cáo
│   └── sample_students.json       # 6 hồ sơ mẫu thực tế (Green/Amber/Red) + thống kê mặc định
├── tests/
│   ├── test_predictor.py          # 9 kiểm thử đơn vị cho tầng dự đoán
│   └── test_app_ui.py             # Kiểm thử giao diện bằng Streamlit AppTest
├── train_and_export.py            # Script huấn luyện lại & xuất 5 Pipeline
├── app.py                         # Ứng dụng Web Demo Streamlit
├── requirements.txt               # Danh sách thư viện tương thích
└── README.md
```

## 2. Yêu cầu môi trường & Cài đặt

- **Python:** 3.13 (đã kiểm thử trên `Python 3.13.1`, `scikit-learn 1.9.1`).
- Cài đặt các thư viện cần thiết:

```bash
pip install -r requirements.txt
```

> **Lưu ý đồng bộ thư viện:** Các file `.joblib` trong `artifacts/models/` được xuất bằng `scikit-learn==1.9.1`. Cần sử dụng đúng phiên bản này khi chạy web; nếu đổi phiên bản `scikit-learn`, chạy lại `python train_and_export.py` để tái xuất 5 file `.joblib` tương thích.

## 3. Hướng dẫn chạy ứng dụng trên máy local

Tại thư mục gốc của dự án, chạy lệnh:

```bash
streamlit run app.py
```

Sau khi khởi động, mở trình duyệt tại địa chỉ hiển thị trên terminal (mặc định `http://localhost:8501`).

## 4. Hướng dẫn sử dụng Web Demo

1. **Chọn mô hình (thanh bên trái):** Chọn 1 trong 5 mô hình (`HistGBDT (HGB-4)` mặc định, `Random Forest (RF-3)`, `ANN (ANN-3)`, `Decision Tree (balanced)`, `Logistic Regression`). Chỉ số **Test Macro-F1 thực tế** của mô hình đang chọn được hiển thị ngay bên dưới.
2. **Nạp hồ sơ mẫu nhanh:** Ở mục *Hồ sơ sinh viên mẫu* (thanh bên trái), chọn 1 trong 6 hồ sơ sinh viên thực tế thuộc 3 mức `Green`, `Amber`, `Red` rồi nhấn **Nạp hồ sơ mẫu vào form** để tự động điền toàn bộ 32 trường.
3. **Chỉnh sửa hoặc nhập tay 32 đặc trưng:** Chuyển qua 6 tab nghiệp vụ (*Nhân khẩu & KT-XH*, *Tài chính*, *Học vấn đầu vào*, *Học vụ*, *Hành vi LMS*, *Tâm lý & Sinh lý - XH*) để điều chỉnh bất kỳ giá trị nào. Ở tab *Học vụ*, chọn **Thang 4.0 (Việt Nam)** hoặc **Thang 100 (Gốc dữ liệu)** để nhập GPA và biến thiên GPA. Ở thang 4.0, web nhân 25 để đổi sang thang 100 trước khi đưa vào mô hình. Muốn quay về hồ sơ mặc định, hãy tải lại trang.
4. **Thực hiện dự đoán:** Nhấn nút **Dự đoán / Tính lại (Predict)** để xem nhãn cảnh báo (`Green` / `Amber` / `Red`), xác suất cả 3 lớp, biểu đồ cột so sánh và khuyến nghị hành động dành cho cố vấn học tập (theo Bảng 5.1 của báo cáo).
5. **Xem tổng quan đề tài & 5 mô hình:** Chuyển sang tab **Tổng quan đề tài & 5 mô hình** để xem bảng so sánh và biểu đồ Macro-F1 thực tế.

## 5. Kiểm thử tự động

Chạy toàn bộ kiểm thử, gồm tầng dự đoán (`test_predictor.py`) và giao diện (`test_app_ui.py`):

```bash
python -m unittest discover -s tests -v
```

## 6. Một số lỗi thường gặp & cách xử lý

- **Lỗi `ModuleNotFoundError: No module named 'streamlit'`:** Chạy `pip install -r requirements.txt` đúng môi trường Python đang dùng.
- **Lỗi `FileNotFoundError` thiếu file `.joblib`:** Chạy `python train_and_export.py` để tạo lại thư mục `artifacts/`. Script này cần file `final_student_dataset.csv` ở thư mục gốc. File đó không có trong repo, nên cần lấy từ nhóm (bộ dữ liệu gốc trên Kaggle) trước khi chạy.
- **Cảnh báo `InconsistentVersionWarning` của `scikit-learn`:** Cài đúng `scikit-learn==1.9.1` hoặc chạy lại `python train_and_export.py` trên môi trường hiện tại.
- **Cổng 8501 đang được sử dụng:** Chạy trên cổng khác bằng lệnh `streamlit run app.py --server.port 8502`.
