# Data

Dataset: dair-ai/emotion (Hugging Face Hub, cấu hình "split").

Dữ liệu không được nộp kèm. Lần chạy đầu tiên, src/data.py tự tải dataset bằng thư viện datasets và lưu cache thành data/raw/train.csv, data/raw/validation.csv, data/raw/test.csv (cột text, label).

| split | n | sadness | joy | love | anger | fear | surprise |
|---|---|---|---|---|---|---|---|
| train | 16000 | 4666 | 5362 | 1304 | 2159 | 1937 | 572 |
| validation | 2000 | 550 | 704 | 178 | 275 | 212 | 81 |
| test | 2000 | 581 | 695 | 159 | 275 | 224 | 66 |

Mã nhãn: 0 sadness, 1 joy, 2 love, 3 anger, 4 fear, 5 surprise.

Sử dụng split:

- train: huấn luyện mô hình.
- validation: chọn siêu tham số (C, class_weight, learning rate) và chọn epoch tốt nhất.
- test: chỉ dùng để báo cáo kết quả cuối, không dùng cho bất kỳ lựa chọn nào.

Thí nghiệm E3 lấy mẫu con phân tầng theo nhãn từ tập train (src/data.py, hàm stratified_fraction), seed lấy mẫu bằng seed huấn luyện.

Lưu ý: nhãn được gán tự động qua hashtag nên có nhiễu, đây là một nguồn lỗi được phân tích trong error_analysis.md.
