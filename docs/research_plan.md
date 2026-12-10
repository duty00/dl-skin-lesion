# Kế hoạch nghiên cứu — HAM10000 (CO3133 Deep Learning Bootcamp)

> Tài liệu **Bước 1 – Bước 4** theo đúng rubric đồ án, đã cập nhật số liệu thực nghiệm kiểm tra trực tiếp từ bộ dữ liệu tại `D:\DL FINAL\data\` (lưu tại [eda_summary.json](../reports/eda_summary.json) và [split_summary.json](../reports/split_summary.json)).

---

## 1. Dữ liệu thực tế & Bài toán (Step 1)
- **Tác vụ:** Phân loại 7 loại tổn thương da trên ảnh soi da (dermatoscopy) kết hợp thông tin lâm sàng bệnh nhân (`age`, `sex`, `localization`) từ bộ dữ liệu **HAM10000**.
- **Kết quả kiểm tra toàn vẹn dữ liệu (`scripts/inspect_ham10000.py`):**
  - Tổng số mẫu ảnh khớp hoàn toàn với metadata: **10.015 ảnh** (`600×450`, RGB, 0 ảnh thiếu, 0 ảnh mồ côi, 0 tên trùng).
  - Số tổn thương duy nhất (`unique lesion_id`): **7.470 tổn thương**, **0** tổn thương bị mâu thuẫn nhãn `dx`.
  - **Rủi ro rò rỉ dữ liệu thực tế:** Có **1.956 tổn thương (26,18%)** có từ 2 đến **6 ảnh** chụp cùng một vị trí tổn thương → chia ngẫu nhiên theo ảnh chắc chắn gây data leakage giữa `train / val / test`.
- **Phân bố lớp & Mất cân bằng thực tế:**
  - `nv`: 6.705 ảnh (66,95%) | 5.403 tổn thương (72,33%)
  - `mel`: 1.113 ảnh (11,11%) | 614 tổn thương (8,22%)
  - `bkl`: 1.099 ảnh (10,97%) | 727 tổn thương (9,73%)
  - `bcc`: 514 ảnh (5,13%) | 327 tổn thương (4,38%)
  - `akiec`: 327 ảnh (3,27%) | 228 tổn thương (3,05%)
  - `vasc`: 142 ảnh (1,42%) | 98 tổn thương (1,31%)
  - `df`: 115 ảnh (1,15%) | 73 tổn thương (0,98%)
  - **Tỷ lệ lệch lớp (`max / min`):** **58,3×** ở mức ảnh và **74,01×** ở mức tổn thương duy nhất.
- **Chất lượng Metadata lâm sàng (`age`, `sex`, `localization`):**
  - `age`: thiếu **57 mẫu (0,57%)**; phạm vi hợp lệ 0,0 – 85,0 tuổi (trung bình **51,86**).
  - `sex`: giá trị `unknown` **57 mẫu (0,57%)** (`male`: 5.406, `female`: 4.552).
  - `localization`: giá trị `unknown` **234 mẫu (2,34%)** (15 giá trị vùng giải phẫu gồm cả `unknown`).
  - `dx_type` (chỉ dùng phân tích nguồn gốc nhãn, **không** đưa vào làm feature đầu vào vì là thông tin quy trình chẩn đoán hậu kiểm): `histo` 5.340, `follow_up` 3.704, `consensus` 902, `confocal` 69.

---

## 2. Câu hỏi nghiên cứu & Giả thuyết kiểm chứng được
- **Câu hỏi nghiên cứu (RQ):** Trên cùng backbone nhẹ (`ConvNeXt-Tiny` hoặc `EfficientNet-B0`) và cùng ngân sách huấn luyện, một cơ chế **Reliability-Aware Metadata-Guided Cross-Attention / FiLM Fusion** kết hợp **Logit-Adjusted Focal Loss** và **Modality Dropout** có giúp cải thiện **Macro-F1** và **Recall của các lớp ác tính (`mel`, `bcc`, `akiec`)** so với mô hình chỉ dùng ảnh và mô hình ghép nối thông thường (naive concatenation), đồng thời giữ được độ ổn định khi thiếu metadata ở tập test hay không?
- **Giả thuyết kiểm chứng được (Testable Hypothesis):**
  - **H1 (Hiệu năng lớp hiếm & ác tính):** Mô hình đề xuất tăng **Macro-F1** và **Malignant Recall** so với baseline Image-only và Naive Concatenation trên tập test tách theo `lesion_id` dưới cùng ngân sách huấn luyện.
  - **H2 (Độ bền khi thiếu metadata):** Nhờ **Modality Dropout + Reliability Gate**, khi ẩn 50%–100% metadata ở tập test, mức sụt giảm Macro-F1 của mô hình đề xuất nhỏ hơn rõ rệt so với Naive Concatenation và không tụt xuống dưới baseline Image-only.

---

## 3. Giao thức chống rò rỉ & Chia tập đã chốt (Step 2)
- **Tập chia cố định (`data/processed/splits.csv`, `seed=42`):** Phân tầng theo `dx` và nhóm chặt theo `lesion_id` (`70% / 15% / 15%`), kiểm tra chồng lấn `lesion_id` và `image_id` giữa 3 tập đạt **PASSED (0 giao nhau)**:
  - **Train:** **7.027 ảnh** (70,16%) | **5.230 tổn thương** (70,01%)
  - **Validation:** **1.503 ảnh** (15,01%) | **1.120 tổn thương** (14,99%)
  - **Test:** **1.485 ảnh** (14,83%) | **1.120 tổn thương** (14,99%)
- **Chống rò rỉ tiền xử lý:**
  - Bộ mã hóa metadata (chuẩn hóa `age`, điền giá trị thiếu bằng median tập train + cờ báo thiếu, one-hot/embedding cho `sex` và `localization`) chỉ **fit trên tập `train`**, sau đó transform sang `val` và `test`.
  - Không dùng `dx_type` làm input feature.
  - Chọn hyperparameter và checkpoint tốt nhất dựa trên `val`; tập `test` chỉ đánh giá sau khi chốt mô hình.
- **Chiến lược chạy trên 2 môi trường:**
  - **Local (RTX 2050 4GB):** Chạy ở độ phân giải `224×224`, `batch_size=16`, `AMP (fp16)` và `grad_accum` để debug nhanh pipeline và kiểm tra gradient/shape.
  - **Colab / Kaggle GPU:** Chạy full training, ablation và lặp 3 random seeds với cùng cấu hình YAML cố định.

---

## 4. Độ đo đánh giá & Hạn chế (Step 3)
- **Metric chính:**
  - **Macro-F1** (coi trọng đều 7 lớp dù chênh lệch 58,3× ở mức ảnh).
  - **Balanced Accuracy** (trung bình Recall của 7 lớp).
- **Metric phụ:**
  - **Per-class Recall & F1** (theo dõi sát 3 lớp tiền ung thư / ung thư: `mel`, `bcc`, `akiec`).
  - **Macro One-vs-Rest AUROC** và **Expected Calibration Error (ECE)**.
  - **Hiệu năng suy luận:** Số tham số (Params), VRAM đỉnh và Latency (ms/ảnh) đo trên cùng phần cứng và batch size.
- **Hạn chế của metric được nêu rõ:**
  - Accuracy bị chi phối bởi lớp `nv` (66,95% mẫu test/train) nên không phản ánh năng lực nhận diện ca hiếm.
  - Macro-F1 gán trọng số bằng nhau cho mọi lỗi nhầm lớp, chưa phản ánh chi phí lâm sàng bất đối xứng (bỏ sót `mel` nghiêm trọng hơn nhầm `nv` sang `bkl`) → báo cáo bắt buộc đi kèm Recall lớp ác tính và Confusion Matrix.

---

## 5. Ma trận thực nghiệm & Ablation dự kiến (Step 4)

| ID | Mô hình / Cấu hình | Mục tiêu kiểm chứng |
| :--- | :--- | :--- |
| **B1** | Image-only `ConvNeXt-Tiny` + Cross-Entropy | Baseline chuẩn không dùng metadata, không xử lý lệch lớp |
| **B2** | Image-only `ConvNeXt-Tiny` + Logit-Adjusted Focal Loss | Cô lập tác dụng riêng của hàm loss cân bằng lớp |
| **B3** | Naive Fusion (Image + Metadata MLP Concat) + Logit-Adjusted Focal Loss | Baseline đa phương thức phổ biến để so sánh trực tiếp |
| **P1 (Proposed)** | **Reliability-Aware Gated Metadata Fusion (FiLM / Cross-Attention) + Logit-Adjusted Focal Loss + Modality Dropout** | Phương pháp đề xuất hoàn chỉnh |
| **A1** | P1 bỏ Modality Dropout | Kiểm chứng vai trò của Modality Dropout khi thiếu metadata |
| **A2** | P1 thay Logit-Adjusted Focal Loss bằng CE thường | Kiểm chứng vai trò xử lý long-tail |
| **A3** | P1 bỏ Reliability Gate (chỉ giữ FiLM/Attention cố định) | Kiểm chứng cơ chế tự điều tiết trọng số khi metadata nhiễu/thiếu |

### Các bài test tổng quát hóa & phân tích lỗi (Step 4)
1. **Stress-test thiếu metadata ở tập test:** Đánh giá B3 vs. P1 ở các mức thiếu metadata `0%`, `25%`, `50%`, `100%` (mask toàn bộ metadata thành unknown).
2. **Stress-test nhiễu ảnh:** Kiểm tra độ bền với thay đổi ánh sáng, làm mờ nhẹ, che nhiễu tóc/viền kính soi da (vignette).
3. **Độ ổn định theo seed:** Chạy các cấu hình chính (`B1`, `B3`, `P1`) với **3 random seeds** và báo cáo `mean ± std`.
4. **Phân tích lỗi định tính (Error Analysis):** Dùng **Grad-CAM** trực quan hóa các ca dự đoán đúng nhờ metadata và các ca thất bại tiêu biểu (ví dụ `mel` bị nhận nhầm thành `nv`/`bkl`) để đưa vào báo cáo LNCS.
