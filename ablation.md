# Ablation: pretrained weights

## Thiết lập

- Full system: distilbert-base-uncased, nạp trọng số pretrained, fine-tune trên 16000 câu train.
- Ablated: cùng kiến trúc DistilBERT (6 layer, hidden 768, cùng tokenizer), nhưng khởi tạo ngẫu nhiên (AutoModelForSequenceClassification.from_config), tức là bỏ thành phần pretraining.
- Giữ nguyên: dữ liệu, tokenizer, max_length 128, batch 32, 3 epoch, AdamW, weight decay 0.01, warmup 10%, chọn epoch tốt nhất trên validation.
- Learning rate chọn riêng cho từng hệ thống trên validation trong {2e-5, 5e-5, 1e-4}, để bản scratch không bị thiệt vì dùng lr của bản pretrained. Cả hai đều chọn 5e-5 (results/tables/tuning_transformer.csv).
- 3 seed {1, 2, 3}, báo cáo mean ± std trên test.

## Kết quả

| System | Val macro-F1 | Test accuracy | Test macro-F1 |
|---|---|---|---|
| DistilBERT pretrained (full) | 0.918 | 0.930 ± 0.003 | 0.888 ± 0.005 |
| DistilBERT scratch (no pretrained) | 0.883 | 0.894 ± 0.002 | 0.849 ± 0.008 |
| Chênh lệch | +0.035 | +0.036 | +0.038 |

Per-class F1 (seed 1):

| | sadness | joy | love | anger | fear | surprise |
|---|---|---|---|---|---|---|
| Pretrained | 0.96 | 0.95 | 0.84 | 0.92 | 0.88 | 0.74 |
| Scratch | 0.93 | 0.92 | 0.77 | 0.89 | 0.86 | 0.71 |

Để so sánh: TF-IDF word + LR đạt 0.840, BiLSTM (random init) đạt 0.869 ± 0.006.

Với lr = 2e-5, bản scratch chỉ đạt val macro-F1 0.619, so với 0.912 của bản pretrained. Mô hình không có pretraining nhạy hơn nhiều với learning rate.

## Diễn giải

- Bỏ pretrained weights làm giảm 3.8 điểm macro-F1. Mức giảm lớn hơn khoảng 5 lần độ lệch chuẩn giữa các seed, nên pretraining có đóng góp thật trong thiết lập này.
- Mức giảm lớn nhất ở lớp love (-0.07), là lớp dễ nhầm với joy. Kiến thức ngôn ngữ từ pretraining giúp phân biệt sắc thái gần nhau.
- Tuy vậy, bản scratch vẫn đạt 0.849, cao hơn TF-IDF + LR (0.840). Phần lớn tín hiệu của bài toán nằm ở từ cảm xúc, nên mô hình học từ đầu trên 16000 câu vẫn học được.
- Bản scratch thấp hơn BiLSTM (0.849 so với 0.869). Khi không có pretraining, Transformer 66M tham số không có lợi thế so với một LSTM nhỏ trên dữ liệu cỡ này. Lợi thế của DistilBERT trong project chủ yếu đến từ pretraining, không đến từ kiến trúc Transformer.
- Giới hạn của ablation: bản scratch chỉ được huấn luyện 3 epoch giống bản pretrained, nhưng vẫn chưa hội tụ: train loss ở epoch 3 là 0.18 so với 0.08 của bản pretrained, và val macro-F1 vẫn đang tăng (0.559 -> 0.862 -> 0.880, seed 1). Với nhiều epoch hơn, khoảng cách có thể nhỏ hơn. Ablation trả lời câu hỏi "với cùng ngân sách huấn luyện", không phải "với huấn luyện tối ưu cho từng mô hình".
