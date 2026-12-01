# 6451071033_Lab3 — Khai phá dữ liệu (Data Mining) — LAB 3

Tổng hợp các bài thực hành **LAB 3** môn **Khai phá dữ liệu (Data Mining)**, bao gồm **Phần 1: Phân lớp dữ liệu bằng Neural Network** (Bài 1–4, kết hợp đối chiếu với Decision Tree, Naïve Bayes và KNN) và **Phần 2: Gom cụm dữ liệu bằng thuật toán k-Means** (4 bài: Bài 2 Trang 18–19, Bài 5 Trang 26, Bài 6 Trang 26–28 và Bài 5 Trang 29).

## Thông tin sinh viên

- **Họ và tên:** Nguyễn Phạm Bảo Khanh
- **MSSV:** `6451071033`
- **Môn học:** Khai phá dữ liệu (Data Mining)
- **Repository:** [https://github.com/kats205/6451071033_Lab3](https://github.com/kats205/6451071033_Lab3)

---

## Danh sách bài thực hành

### Phần 1: Phân lớp dữ liệu với Neural Network

| Bài | Notebook | Tài liệu tham chiếu | Tập dữ liệu | Nội dung & Kết quả chính |
|---|---|---|---|---|
| **Bài 1** | [`6451071033_LAB3_Bai1.ipynb`](./6451071033_LAB3_Bai1.ipynb) | Phần 1 — Trang 1–4 | `sklearn.datasets.load_iris()` (`150 × 4`, `3` lớp) | Chuẩn hóa dữ liệu bằng `X / X_max`, chia Train/Test tỷ lệ `8:2` (`120` train / `30` test). Xây dựng và so sánh 4 mô hình phân lớp: **Decision Tree**, **Gaussian Naïve Bayes**, **KNN** (`k = 5`) và **Keras Neural Network** (`10 → 20 → 3`, `333` tham số, `100` epochs, `batch_size = 1`). Cả 4 mô hình đều đạt Accuracy **`1.0000`** (Macro F1 **`1.0000`**) trên tập kiểm thử; dự đoán 3 mẫu mới đã chuẩn hóa đều đồng thuận 100%: **`[versicolor, setosa, virginica]`**. |
| **Bài 2** | [`6451071033_LAB3_Bai2.ipynb`](./6451071033_LAB3_Bai2.ipynb) | Phần 1 — Trang 5–7 | `keras.datasets.mnist` (`60,000` train / `10,000` test, ảnh `28×28`) | Chuẩn hóa pixel về `[0, 1]`, chia Train – Validation tỷ lệ `8:2` (`48,000` / `12,000`). Xây dựng mạng nơ-ron `Flatten → Dense(128, ReLU) → Dropout(0.2) → Dense(10, Softmax)` (`101,770` tham số, `5` epochs, `batch_size = 32`). Đạt Validation Accuracy **`0.9732`** (`val_loss = 0.0899`), Test Accuracy **`0.9745`** (`9,745/10,000`), Macro F1 **`0.9744`**. Dự đoán 5 ảnh đầu tập Test đúng **`5/5`**, kèm trực quan hóa 5 ảnh phân lớp sai đầu tiên tại các chỉ số `[151, 247, 321, 340, 359]`. |
| **Bài 3** | [`6451071033_LAB3_Bai3.ipynb`](./6451071033_LAB3_Bai3.ipynb) | Phần 1 — Trang 7–8 | `keras.datasets.mnist` (`60,000` train / `10,000` test, ảnh `28×28`) | Định nghĩa hàm `create_model()` (kiến trúc giống Bài 2) và thực hiện **10-Fold Cross Validation** trên tập huấn luyện MNIST: Mean Accuracy **`0.9737 ± 0.0020`**, Mean Loss **`0.0873 ± 0.0077`**. Mô hình tốt nhất tại **Fold 4** (`idx = 3`, Validation Accuracy **`0.9775`**) đạt Test Accuracy **`0.9772`** (`9,772/10,000`) và Macro F1 **`0.9771`**; kiểm thử 5 ảnh đầu tập Test đúng **`5/5`**. |
| **Bài 4** | [`6451071033_LAB3_Bai4.ipynb`](./6451071033_LAB3_Bai4.ipynb) | Phần 1 — Trang 9 | `sklearn.datasets.load_iris()` (`150 × 4`, `3` lớp) | Chuẩn hóa dữ liệu Iris về `[0, 1]`, định nghĩa hàm `create_model()` (kiến trúc giống Bài 1) và đánh giá bằng **10-Fold Cross Validation**: Average Accuracy **`0.9600 ± 0.0442`**, Precision **`0.9647`**, Recall **`0.9589`**, F1-score **`0.9555`**; F1 theo từng lớp: `setosa` **`1.0000`**, `versicolor` **`0.9317`**, `virginica` **`0.9349`**. Mô hình F1 tốt nhất (**Fold 2**, `F1 = 1.0000`) dự đoán 3 mẫu mới đã chuẩn hóa: **`[versicolor (0.9536), setosa (0.9979), virginica (0.9914)]`**. |

### Phần 2: Gom cụm dữ liệu với thuật toán k-Means

| Bài | Notebook | Tài liệu tham chiếu | Tập dữ liệu | Nội dung & Kết quả chính |
|---|---|---|---|---|
| **Bài 2 (Trang 18–19)** | [`6451071033_LAB3_Bai2_Trang18.ipynb`](./6451071033_LAB3_Bai2_Trang18.ipynb) | Phần 2 — Trang 18–24 | `Mall_Customers.csv` (`200 × 5`) | Khảo sát dữ liệu khách hàng (`0` giá trị thiếu; `112` Female / `88` Male), trực quan hóa Histogram, thống kê giới tính và Scatter. Áp dụng k-Means kết hợp Elbow & Silhouette trên 3 bài toán: **Câu 6–8 (`Age × Spending Score`)** với `k = 4` (Inertia `28165.58`, Silhouette **`0.4997`**); **Câu 9a (`Annual Income × Spending Score`)** với `k = 5` (Inertia `44448.46`, Silhouette **`0.5539`**); **Câu 9b (3D `Age × Annual Income × Spending Score`)** với `k = 6` (Inertia `58302.41`, Silhouette **`0.4524`**) kèm biểu đồ tương tác 3D bằng **Plotly**. |
| **Bài 5 (Trang 26)** | [`6451071033_LAB3_Bai5_Trang26.ipynb`](./6451071033_LAB3_Bai5_Trang26.ipynb) | Phần 2 — Trang 26 | `sklearn.datasets.load_digits()` (`1,797 × 64`, ảnh `8×8`) | Chuẩn hóa pixel `/ 16.0`, gom cụm bằng `KMeans(k = 10)` và gán nhãn cụm bằng cả **Majority Vote** lẫn thuật toán 1-1 **Hungarian** (`scipy.optimize.linear_sum_assignment` — hai phương pháp cho ánh xạ trùng khớp hoàn toàn). Đạt Accuracy **`79.35%`** (`1,426/1,797`), Macro F1 **`0.7898`**, Silhouette **`0.1825`**, ARI **`0.6687`**, NMI **`0.7445`**. |
| **Bài 6 (Trang 26–28)** | [`6451071033_LAB3_Bai6.ipynb`](./6451071033_LAB3_Bai6.ipynb) | Phần 2 — Trang 26–28 | `Dataset/dog.png` (`900 × 450`, `35,608` màu, `377,981` B) | Ứng dụng `KMeans(k = 32)` giảm số màu ảnh (Color Quantization) từ `35,608` màu xuống còn **32 màu đại diện**: đạt **MSE `18.96`**, **PSNR `35.35 dB`**. Ảnh nén `Output/compressed_dog_32.png` giảm dung lượng còn **`70,710` bytes** (**`-81.29%`** / nén **`5.35×`** so với ảnh gốc, kiểm chứng tải lại khớp tuyệt đối `max_diff = 0`). |
| **Bài 5 (Trang 29)** | [`6451071033_LAB3_Bai5_Trang29.ipynb`](./6451071033_LAB3_Bai5_Trang29.ipynb) | Phần 2 — Trang 29 | `Dataset/breast_cancer/wdbc.data` (`569 × 32`) | Gom cụm khối u lành tính (`Benign`) và ác tính (`Malignant`) trên Breast Cancer Wisconsin (Diagnostic): chuẩn hóa `StandardScaler`, Elbow và Silhouette đều xác nhận tối ưu **`k = 2`** (Silhouette **`0.3450`**). `KMeans(k = 2)` đạt Accuracy **`91.04%`** (`518/569`), lớp `Malignant` có Precision **`92.59%`** / Recall **`82.55%`** / F1 **`0.8728`**, Macro F1 **`0.9018`**, ARI **`0.6707`**, NMI **`0.5546`**, kèm biểu đồ chiếu **PCA 2D** giải thích **`63.24%`** phương sai. |

---

## Cấu trúc thư mục

```text
6451071033_Lab3/
├── .gitignore
├── Truy cập dataset.txt
├── README.md
├── 6451071033_LAB3_Bai1.ipynb
├── 6451071033_LAB3_Bai2.ipynb
├── 6451071033_LAB3_Bai3.ipynb
├── 6451071033_LAB3_Bai4.ipynb
├── 6451071033_LAB3_Bai2_Trang18.ipynb
├── 6451071033_LAB3_Bai5_Trang26.ipynb
├── 6451071033_LAB3_Bai6.ipynb
├── 6451071033_LAB3_Bai5_Trang29.ipynb
├── Dataset/                            # Bỏ qua khi push Git (xem .gitignore), tự tải hoặc tải thủ công từ Drive
│   ├── Mall_Customers.csv
│   ├── dog.png                         # Ảnh trích xuất từ trang 27 tài liệu LAB 3 (dùng cho Bài 6)
│   ├── breast+cancer+wisconsin+diagnostic.zip
│   └── breast_cancer/
│       ├── wdbc.data
│       └── wdbc.names
└── Output/                             # Bỏ qua khi push Git (xem .gitignore), sinh tự động khi chạy Bài 6
    └── compressed_dog_32.png
```

> **Lưu ý về `.gitignore`:** Môi trường ảo cục bộ (`.venv/`), thư mục dữ liệu (`Dataset/`, `Dataset-*.zip`), thư mục ảnh đầu ra (`Output/`), tài liệu PDF khóa học (`Tài liệu LAB3.pdf`, `*.pdf`), tệp báo cáo Word (`6451071033_LAB3_N2.docx`, `*.docx`, `~$*`) và các thư mục/tệp tạm (`.ipynb_checkpoints/`, `__pycache__/`, `*.tmp`) được loại trừ khỏi Git để giữ repository gọn nhẹ.

---

## Nguồn dữ liệu (Dataset)

Các tập dữ liệu ngoài của LAB 3 được lưu tại Google Drive (xem thêm trong [`Truy cập dataset.txt`](./Truy%20c%E1%BA%ADp%20dataset.txt)):

- **Google Drive:** [Thư mục Dataset LAB 3](https://drive.google.com/drive/folders/11cbz4e_1jq89C6tpzwVZsHPYIrackRXB?usp=sharing)

Cụ thể theo từng bài thực hành:
- **Dữ liệu tích hợp sẵn trong thư viện (`sklearn` / `keras`):**
  - `sklearn.datasets.load_iris()` — dùng cho **Bài 1** và **Bài 4**.
  - `keras.datasets.mnist` — dùng cho **Bài 2** và **Bài 3**.
  - `sklearn.datasets.load_digits()` — dùng cho **Bài 5 (Trang 26)**.
- **Dữ liệu ngoài trong thư mục `./Dataset/`:**
  - `Mall_Customers.csv` — dùng cho **Bài 2 (Trang 18–19)**.
  - `breast_cancer/wdbc.data` (giải nén từ `breast+cancer+wisconsin+diagnostic.zip`) — dùng cho **Bài 5 (Trang 29)**.
  - `Dataset/dog.png` — ảnh mẫu (`900 × 450`) được trích xuất từ trang 27 của tài liệu LAB 3, dùng cho **Bài 6 (Trang 26–28)**.

Các notebook sử dụng tệp ngoài đều hỗ trợ tìm dữ liệu linh hoạt theo thứ tự ưu tiên:
1. Đọc trực tiếp từ thư mục cục bộ `./Dataset/` nếu đã có sẵn.
2. Nếu chạy trên **Google Colab**, tự động mount Google Drive và tìm trong `/content/drive/MyDrive/Dataset/`.
3. Nếu chưa có ở cả hai nơi trên, tự động tải từ Google Drive bằng `gdown`.

---

## Yêu cầu môi trường & Hướng dẫn chạy

### Thư viện sử dụng

Các notebook đã được chạy và kiểm chứng trên môi trường **Python 3.12.16** với các thư viện chính:

- `tensorflow` (`2.22.0`) & `keras` (`3.15.1`, mạng nơ-ron nhân tạo ở Bài 1–4)
- `scikit-learn` (`1.9.1`, `DecisionTreeClassifier`, `GaussianNB`, `KNeighborsClassifier`, `KMeans`, `StandardScaler`, `PCA`, `KFold`, `metrics`, `datasets`)
- `pandas` (`3.1.2`) & `numpy` (`2.5.5`)
- `matplotlib` (`3.11.2`), `seaborn` (`0.13.2`) & `plotly` (`7.2.0`, biểu đồ 3D tương tác ở Bài 2 Trang 18–19)
- `Pillow` (`13.0.0`, đọc và lưu ảnh nén PNG ở Bài 6)
- `scipy` (`1.18.1`, thuật toán ghép cặp tối ưu Hungarian ở Bài 5 Trang 26)
- `gdown` (`6.5.2`, hỗ trợ tải dataset tự động từ Google Drive)

### Các bước chạy cục bộ

1. **Clone repository:**
   ```bash
   git clone https://github.com/kats205/6451071033_Lab3.git
   cd 6451071033_Lab3
   ```

2. **Tạo môi trường ảo (khuyến nghị Python 3.12) và cài đặt thư viện cần thiết:**
   ```bash
   python -m venv .venv
   # Windows (PowerShell):
   .venv\Scripts\Activate.ps1
   # Linux / macOS:
   # source .venv/bin/activate

   pip install tensorflow keras scikit-learn pandas numpy matplotlib seaborn plotly Pillow scipy gdown jupyter
   ```

3. **Chuẩn bị dữ liệu (tùy chọn):**
   - Tải thư mục `Dataset` từ link Google Drive ở trên và đặt vào thư mục gốc của dự án (`./Dataset/`), **hoặc** chạy trực tiếp các notebook để `gdown` tự động tải về.
   - Riêng **Bài 6**, đặt tệp ảnh `dog.png` (trích từ trang 27 tài liệu LAB 3) vào `./Dataset/dog.png` trước khi chạy; ảnh kết quả nén 32 màu sẽ được lưu tại `./Output/compressed_dog_32.png`.

4. **Mở và chạy notebook:**
   - Mở bằng VS Code / JupyterLab / Jupyter Notebook (chọn kernel từ môi trường `.venv`), hoặc tải các tệp `.ipynb` lên **Google Colab** để chạy trực tiếp.
