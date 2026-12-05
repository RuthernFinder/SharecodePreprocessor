# Phân tích thông số kỹ thuật GPU – BTL Xác suất Thống kê (MT2013)

Mã nguồn bài tập lớn môn Xác suất và Thống kê, Trường Đại học Bách khoa – ĐHQG-HCM (lớp L15, nhóm 8).
Dữ liệu: `All_GPUs.csv` từ bộ [Computer Parts – CPUs and GPUs](https://www.kaggle.com/datasets/iliassekkaf/computerparts) trên Kaggle. Biến mục tiêu là băng thông bộ nhớ `Memory_Bandwidth_GBs`.

## Cấu trúc thư mục

```
code/
├── All_GPUs.csv                          Dữ liệu gốc (34 thuộc tính)
├── GPU_10_Features_Processed_Final.csv   Dữ liệu sạch dùng cho các phần phân tích
├── Preprocessing/                        1. Tiền xử lý số liệu (+ các file CSV trung gian)
├── DescriptiveStatistics/                2. Thống kê mô tả (+ hình kết quả)
├── InferentialStatistics/                3. Thống kê suy diễn
│   ├── multiple_linear_regression_memory_bandwidth.ipynb   Hồi quy tuyến tính bội
│   ├── Anova/                            ANOVA hai yếu tố
│   ├── KruskalWallis/                    Kruskal-Wallis + hậu định Dunn
│   └── Spearman/                         Tương quan Spearman
└── References/                           Tài liệu tham khảo (PDF)
```

## Cài đặt

```bash
pip install pandas numpy scipy matplotlib seaborn statsmodels jupyter
```

## Cách chạy

Code dùng đường dẫn tương đối, nên **chạy mỗi file từ đúng thư mục ghi ở cột "Chạy từ"**.

### 1. Tiền xử lý (`Preprocessing/`)

| Thứ tự | File | Chạy từ | Việc làm |
|---|---|---|---|
| 1 | `preprocessor.py` | `Preprocessing/` | Thống kê và vẽ tỷ lệ khuyết của 34 thuộc tính |
| 2 | `filter_GPU.py` | `Preprocessing/` | Chọn 10 thuộc tính → `GPU_10_Features.csv` |
| 3 | `standardlizaiton.py` | `Preprocessing/` | Chuẩn hóa định dạng, loại trùng → `GPU_10_Features_Clean_NaN.csv` |
| 4 | `Datachecking.py` | `code/` | Kiểm tra kiểu dữ liệu từng cột |
| 5 | `finalprocessing.py` | `Preprocessing/` | Loại trùng, kiểm tra logic → `GPU_10_Features_Processed_Final.csv` |

```bash
cd Preprocessing
python preprocessor.py
python filter_GPU.py
python standardlizaiton.py
python finalprocessing.py
cd ..
python Preprocessing/Datachecking.py
```

### 2. Thống kê mô tả (`DescriptiveStatistics/`), chạy từ `code/`

| File | Việc làm |
|---|---|
| `DataCharacteristics.py` | Bảng giá trị đặc trưng (mean, s², tứ phân vị, min, max) |
| `FrequencyDistribution.py` | Biểu đồ phân phối tần số |
| `StandardNormalDistribution.py` | QQ-plot kiểm tra phân phối chuẩn |
| `Relation.py` | Ma trận tương quan, scatter plot, boxplot |

```bash
python DescriptiveStatistics/DataCharacteristics.py
python DescriptiveStatistics/FrequencyDistribution.py
python DescriptiveStatistics/StandardNormalDistribution.py
python DescriptiveStatistics/Relation.py
```

### 3. Thống kê suy diễn (`InferentialStatistics/`)

| Phần | File | Chạy từ |
|---|---|---|
| Hồi quy tuyến tính bội | `multiple_linear_regression_memory_bandwidth.ipynb` | mở bằng Jupyter |
| ANOVA hai yếu tố | `Anova/Anova.py` | `code/` |
| Kruskal-Wallis | `KruskalWallis/ppnc.py`, `kruskall.py`, `imageforsta.py` | `InferentialStatistics/KruskalWallis/` |
| Spearman | `Spearman/spearman-paragraph.py` | `InferentialStatistics/Spearman/` |

```bash
jupyter notebook InferentialStatistics/multiple_linear_regression_memory_bandwidth.ipynb

python InferentialStatistics/Anova/Anova.py

cd InferentialStatistics/KruskalWallis
python ppnc.py          # thống kê sơ bộ 5 nhóm chuẩn bộ nhớ
python kruskall.py      # kiểm định Kruskal-Wallis + Dunn (Bonferroni)
python imageforsta.py   # vẽ hình, lưu vào figures/
cd ../..
```

**Lưu ý với Spearman:** `spearman-paragraph.py` đọc file tên `GPU_10_Features_Processed_Final (2).csv`. Trước khi chạy, chép file dữ liệu sạch vào thư mục `Spearman` với tên đó:

```bash
cd InferentialStatistics/Spearman
cp "../../GPU_10_Features_Processed_Final.csv" "GPU_10_Features_Processed_Final (2).csv"
python spearman-paragraph.py
```

Chi tiết các bước Kruskal-Wallis xem trong `InferentialStatistics/KruskalWallis/infor.md`.

## Thành viên

| Họ và tên | MSSV |
|---|---|
| Nguyễn Trần Minh Khoa (nhóm trưởng) | 2510330 |
| Huỳnh Thanh Hòa | 2510306 |
| Nguyễn Nguyên Hưng | 2411365 |
| Vũ Đức Dũng | 2510056 |
| Nguyễn Đỗ Gia Huy | 2510314 |
