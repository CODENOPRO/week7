# Bài tập Tuần 7 — Giới thiệu Trí tuệ nhân tạo (AIT1001)

Báo cáo hoàn thành phần **Thảo luận** và **Hoạt động thực hành phân loại hoa Iris bằng `scikit-learn`** (Slide Buổi 7, trang 78–83).

---

## Phần 1: Trả lời câu hỏi thảo luận

### 1. Khi nào nên dùng Hệ chuyên gia thay vì Học máy?

Dựa trên bảng so sánh ba phương pháp (Hệ chuyên gia, Học máy, Học sâu):

| Tiêu chí | Hệ chuyên gia (Expert System) | Học máy (Machine Learning) | Học sâu (Deep Learning) |
| :--- | :--- | :--- | :--- |
| **Nguồn tri thức** | Luật do chuyên gia viết | Học từ dữ liệu có cấu trúc | Tự học đặc trưng từ dữ liệu thô |
| **Dữ liệu cần** | Ít | Vừa phải | Rất nhiều |
| **Khả năng giải thích** | Rõ ràng (truy vết theo luật) | Trung bình | Khó (hộp đen) |
| **Chi phí cập nhật** | Sửa luật thủ công | Huấn luyện lại | Huấn luyện lại, cần GPU |
| **Phù hợp với** | Luật ổn định, phạm vi hẹp | Dữ liệu bảng, nhãn đủ | Ảnh, tiếng nói, ngôn ngữ |

**Nên dùng Hệ chuyên gia thay vì Học máy khi:**
1. **Bài toán có tập luật rõ ràng, ổn định và phạm vi hẹp:** Tri thức miền (domain knowledge) đã được chuyên gia chuẩn hóa thành các quy tắc `IF ... THEN ...` (ví dụ: hệ thống kiểm tra điều kiện tốt nghiệp, tính thuế, chẩn đoán lỗi thiết bị theo quy trình cố định).
2. **Thiếu dữ liệu lịch sử hoặc dữ liệu có nhãn:** Không đủ dữ liệu để huấn luyện mô hình học máy, hoặc chi phí thu thập/gán nhãn dữ liệu quá cao.
3. **Yêu cầu tính giải thích (explainability) và kiểm toán cao:** Các lĩnh vực như y tế, tài chính, pháp lý cần truy vết chính xác *vì sao* hệ thống đưa ra quyết định đó dựa trên từng điều kiện cụ thể.
4. **Hành vi cần kiểm soát chặt chẽ, tất định:** Không chấp nhận sai số thống kê ngẫu nhiên mà cần kết quả nhất quán 100% theo quy định.

---

### 2. Vì sao Học sâu (Deep Learning) cần rất nhiều dữ liệu và năng lực tính toán lớn?

1. **Số lượng tham số (parameters) khổng lồ:**
   - Mạng nơ-ron sâu gồm nhiều tầng ẩn nối tiếp nhau, chứa hàng triệu đến hàng tỷ trọng số cần học. Nếu dữ liệu ít, mô hình rất dễ bị **học vẹt (overfitting)** — nhớ máy móc tập huấn luyện nhưng dự đoán kém trên dữ liệu mới.
2. **Tự động học đặc trưng (feature learning) từ dữ liệu thô:**
   - Khác với Học máy truyền thống (con người tự thiết kế đặc trưng trên dữ liệu bảng), Học sâu nhận đầu vào thô (pixel ảnh, sóng âm, chuỗi văn bản) và tự học các đặc trưng từ thấp đến cao (cạnh → hình khối → vật thể). Quá trình này đòi hỏi lượng mẫu đa dạng và đủ lớn để tổng quát hóa.
3. **Chi phí tính toán cực lớn trong quá trình huấn luyện:**
   - Mỗi bước huấn luyện (lan truyền thuận + lan truyền ngược `backpropagation` + cập nhật gradient) thực hiện hàng loạt phép nhân ma trận kích thước lớn qua nhiều epoch trên tập dữ liệu khổng lồ.
   - Do đó, CPU thông thường xử lý quá chậm; cần phần cứng chuyên dụng có khả năng tính toán song song cao như **GPU** hoặc **TPU**.

---

### 3. Sự khác biệt cốt lõi giữa các phương pháp

- **Hệ chuyên gia:** Con người mã hóa tri thức thành luật tường minh → dễ giải thích, cần ít dữ liệu, nhưng khó mở rộng khi bài toán phức tạp hoặc luật thay đổi liên tục.
- **Học máy truyền thống (k-NN, Decision Tree, SVM...):** Học quy luật từ dữ liệu bảng đã trích xuất đặc trưng → hiệu quả với dữ liệu vừa phải, chi phí tính toán thấp, một số mô hình (như cây quyết định) vẫn dễ giải thích.
- **Học sâu (MLP, CNN, Transformer...):** Tự học biểu diễn phân cấp từ dữ liệu thô → đạt độ chính xác vượt trội với dữ liệu phi cấu trúc (ảnh, âm thanh, văn bản) nhưng cần rất nhiều dữ liệu, phần cứng mạnh (GPU/TPU) và khó giải thích.

---

## Phần 2: Thực hành phân loại hoa Iris bằng `scikit-learn`

### 1. Thiết lập thí nghiệm
- **Bộ dữ liệu:** `load_iris()` (150 mẫu, 4 đặc trưng: chiều dài/rộng đài hoa và cánh hoa; 3 lớp: `setosa`, `versicolor`, `virginica`).
- **Chia dữ liệu:** 70% huấn luyện (105 mẫu) – 30% kiểm tra (45 mẫu, `stratify=y`, `random_state=42`).
- **Tiền xử lý:** Chuẩn hóa đặc trưng bằng `StandardScaler`.
- **Mô hình so sánh:**
  - `DecisionTreeClassifier(max_depth=3, random_state=0)`
  - `KNeighborsClassifier(n_neighbors=5)`
  - `MLPClassifier(hidden_layer_sizes=(64, 32), max_iter=1000, random_state=42)`

### 2. Kết quả chạy thực tế (`python iris_comparison.py`)

#### a) Kiểm tra chéo 5 phần (5-Fold Cross-Validation)
| Mô hình | Độ chính xác trung bình ± Độ lệch chuẩn |
| :--- | :---: |
| **Decision Tree** (`max_depth=3`) | `0.9600 ± 0.0249` |
| **k-NN** (`k=5`) | `0.9600 ± 0.0249` |
| **MLP** (`(64, 32)`) | `0.9667 ± 0.0298` |

#### b) Đánh giá trên tập kiểm tra (45 mẫu)
| Mô hình | Accuracy | Số mẫu đúng | Nhận xét lỗi |
| :--- | :---: | :---: | :--- |
| **Decision Tree** | **93.33%** | 42 / 45 | 1 `versicolor` → `virginica`, 2 `virginica` → `versicolor` |
| **k-NN (k=5)** | **91.11%** | 41 / 45 | 4 `virginica` → `versicolor` |
| **MLP (64, 32)** | **93.33%** | 42 / 45 | 1 `versicolor` → `virginica`, 2 `virginica` → `versicolor` |

![Confusion Matrices](results/confusion_matrices.png)

### 3. Nhận xét
- Lớp **`setosa`** tách biệt hoàn toàn với 2 lớp còn lại, cả 3 mô hình đều đạt **Precision = 1.00, Recall = 1.00, F1 = 1.00**.
- Sự nhầm lẫn chủ yếu xảy ra ở ranh giới giữa **`versicolor`** và **`virginica`** vì hai loài này có kích thước đài/cánh hoa giao thoa nhau.
- Trên tập dữ liệu nhỏ và sạch như Iris (150 mẫu), **MLP** đạt điểm Cross-Validation cao nhất (`96.67%`), trong khi **Decision Tree** và **MLP** cùng đạt `93.33%` trên tập kiểm tra (45 mẫu).

---

## Cách chạy mã nguồn

```bash
pip install -r requirements.txt
python iris_comparison.py
```
