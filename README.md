# Dry Bean Classification với PyTorch (MLP)

Dự án Deep Learning phân lớp dữ liệu dạng bảng (**Tabular Classification**) trên bộ dữ liệu **Dry Bean Dataset** (Kaggle / UCI Machine Learning Repository) bằng **PyTorch**, xây dựng gọn gàng trong một file Jupyter Notebook duy nhất.

## Tổng quan bài toán

- **Bộ dữ liệu**: Dry Bean Dataset (13,611 mẫu ban đầu; 13,543 mẫu sau khi loại bỏ 68 dòng trùng lặp).
- **Đặc trưng đầu vào**: 16 đặc trưng hình thái trích xuất từ ảnh hạt đậu (`Area`, `Perimeter`, `MajorAxisLength`, `MinorAxisLength`, `AspectRation`, `Eccentricity`, `ConvexArea`, `EquivDiameter`, `Extent`, `Solidity`, `roundness`, `Compactness`, `ShapeFactor1`, `ShapeFactor2`, `ShapeFactor3`, `ShapeFactor4`).
- **Nhãn mục tiêu (`Class`)**: 7 giống đậu khô (`BARBUNYA`, `BOMBAY`, `CALI`, `DERMASON`, `HOROZ`, `SEKER`, `SIRA`).

## Cấu trúc dự án

```text
.
├── dry_bean_classification.ipynb   # Notebook chính chứa toàn bộ pipeline
├── data/
│   ├── Dry_Bean_Dataset.csv        # Dữ liệu dạng CSV (tự động tải nếu chưa có)
│   └── Dry_Bean_Dataset.xlsx       # Dữ liệu gốc định dạng Excel
├── models/
│   └── best_model.pt               # Trọng số mô hình tốt nhất (EarlyStopping)
├── Images/
│   ├── class_distribution.png      # Phân bố 7 lớp dữ liệu
│   ├── correlation_heatmap.png     # Ma trận tương quan 16 đặc trưng
│   ├── training_curves.png         # Biểu đồ Train/Val Loss & Accuracy
│   ├── confusion_matrix.png        # Ma trận nhầm lẫn trên tập Test
│   └── per_class_f1.png            # F1-Score theo từng lớp trên tập Test
├── requirements.txt                # Danh sách thư viện cần thiết
├── .gitignore
└── README.md
```

## Pipeline thực hiện

1. **Tải dữ liệu & Cố định Seed**: Tự động đọc từ `data/` (hoặc tự tải từ UCI ML Repository nếu chưa có), cố định `SEED = 42`.
2. **Kiểm tra dữ liệu (EDA)**: Kiểm tra kiểu dữ liệu, giá trị thiếu, loại bỏ dòng trùng lặp trước khi chia tập để tránh data leakage; vẽ phân bố lớp và ma trận tương quan.
3. **Chia tập có Stratify & Chuẩn hóa**: Chia 70% Train / 15% Validation / 15% Test với `stratify=y`. Cả `LabelEncoder` và `StandardScaler` đều chỉ `fit` trên tập Train, sau đó `transform` cho Val và Test.
4. **PyTorch Dataset & DataLoader**: Đóng gói dữ liệu bằng `DryBeanDataset(Dataset)` và `DataLoader(batch_size=64)`, bật `drop_last=True` trên tập Train để đảm bảo ổn định cho `BatchNorm1d`.
5. **Kiến trúc mô hình (`DryBeanMLP`)**:
   - `Linear(16 → 128) → BatchNorm1d → ReLU → Dropout(0.2)`
   - `Linear(128 → 64) → BatchNorm1d → ReLU → Dropout(0.2)`
   - `Linear(64 → 32) → BatchNorm1d → ReLU`
   - `Linear(32 → 7)`
6. **Huấn luyện & EarlyStopping**: Dùng `CrossEntropyLoss`, `AdamW`, `ReduceLROnPlateau` và `EarlyStopping` theo dõi `val_loss` để lưu mô hình tốt nhất vào `models/best_model.pt` (kèm `class_names`, `feature_cols`, `scaler_mean`, `scaler_scale` để sẵn sàng inference độc lập).
7. **Đánh giá trên tập Test & Inference**: Nạp lại `models/best_model.pt`, báo cáo Accuracy, Macro F1, Weighted F1, Classification Report, lưu Confusion Matrix vào `Images/` và kiểm thử dự đoán trực tiếp từ dữ liệu thô.

## Hướng dẫn cài đặt & chạy

```bash
# 1. Tạo và kích hoạt môi trường ảo
python -m venv .venv

# Windows (PowerShell)
.\.venv\Scripts\Activate.ps1

# Linux / macOS
source .venv/bin/activate

# 2. Cài đặt thư viện
pip install -r requirements.txt

# 3. Mở và chạy toàn bộ notebook
jupyter notebook dry_bean_classification.ipynb
```

## Kết quả trên tập Test

Mô hình hội tụ ổn định và dừng sớm tại epoch 88 (trọng số tốt nhất tại epoch 73 với `Val Loss = 0.1981`, tổng số tham số: `13,191`).

| Chỉ số (Metric) | Giá trị |
| --- | --- |
| **Test Accuracy** | **92.72%** (`0.9272`) |
| **Test Macro F1** | **0.9400** |
| **Test Weighted F1** | **0.9274** |

| Lớp (Class) | Precision | Recall | F1-Score | Support |
| --- | ---: | ---: | ---: | ---: |
| `BARBUNYA` | 0.9307 | 0.9495 | 0.9400 | 198 |
| `BOMBAY` | 1.0000 | 1.0000 | 1.0000 | 78 |
| `CALI` | 0.9542 | 0.9347 | 0.9443 | 245 |
| `DERMASON` | 0.9302 | 0.9023 | 0.9160 | 532 |
| `HOROZ` | 0.9500 | 0.9534 | 0.9517 | 279 |
| `SEKER` | 0.9570 | 0.9507 | 0.9538 | 304 |
| `SIRA` | 0.8551 | 0.8939 | 0.8741 | 396 |

### Biểu đồ minh họa

![Training Curves](Images/training_curves.png)

![Confusion Matrix](Images/confusion_matrix.png)

![Per-Class F1](Images/per_class_f1.png)
