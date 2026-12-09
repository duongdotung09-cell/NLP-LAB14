# Project Proposal - Emotion Classification for Short English Texts

Track: B - Transformer Classification (TF-IDF baseline -> Transformer -> Fine-tuning)

## 1. Problem

Cho một câu tiếng Anh ngắn do người dùng viết trên mạng xã hội, hệ thống cần xác định cảm xúc chính mà người viết thể hiện.
Tập nhãn gồm 6 cảm xúc: sadness, joy, love, anger, fear, surprise.
Mỗi câu chỉ có đúng một nhãn, nên đây là bài toán single-label multi-class text classification.
Dữ liệu lệch lớp mạnh (joy chiếm khoảng 33%, surprise chỉ khoảng 3.6%), nên cần metric không bị lớp lớn chi phối.
Nhiều câu có dấu hiệu cảm xúc tinh tế hoặc chứa phủ định ("i didnt feel humiliated"), nên chỉ đếm từ khóa có thể không đủ.
Project so sánh một baseline cổ điển (TF-IDF + Logistic Regression) với mô hình Transformer pretrained được fine-tune, và kiểm tra xem Transformer có thực sự cải thiện bài toán này hay không.

## 2. Motivation

Phân loại cảm xúc tự động giúp theo dõi phản hồi khách hàng, ưu tiên xử lý các tin nhắn tiêu cực (anger, fear, sadness) trong hệ thống hỗ trợ, hoặc phát hiện sớm các bài viết có dấu hiệu tiêu cực trên cộng đồng mạng.
Khối lượng văn bản lớn nên không thể đọc thủ công.
Bài toán cũng phù hợp để kiểm tra kiến thức khóa học: biểu diễn văn bản (TF-IDF, embedding), mô hình chuỗi (LSTM) và Transformer pretrained.

## 3. Input / Output

x = một câu tiếng Anh (chuỗi ký tự, trung bình khoảng 19 từ)

y ∈ {sadness, joy, love, anger, fear, surprise}

Hệ thống trả về nhãn dự đoán và độ tin cậy (xác suất softmax).

## 4. Dataset

- Nguồn: dair-ai/emotion trên Hugging Face Hub (cấu hình "split"), gồm các tweet tiếng Anh được gán nhãn cảm xúc dựa trên hashtag (Saravia et al., 2018).
- Số lượng: 20000 câu.
- Train / validation / test: 16000 / 2000 / 2000, dùng đúng split chính thức của dataset, không trộn lại.
- Labels (train): sadness 4666, joy 5362, love 1304, anger 2159, fear 1937, surprise 572.
- Preprocessing: chuyển chữ thường, bỏ URL và token "href/http", gộp khoảng trắng. Văn bản gốc đã được chuyển chữ thường và bỏ dấu câu. TF-IDF và BiLSTM dùng tách từ bằng regex, DistilBERT dùng WordPiece tokenizer của mô hình.

## 5. Baseline

TF-IDF (word unigram + bigram, sublinear tf) + Logistic Regression, chọn C và class_weight theo macro-F1 trên validation.
Thêm một baseline tầm thấp: majority class (luôn dự đoán joy) để biết mức sàn.

## 6. Main method

Fine-tune distilbert-base-uncased cho sequence classification (6 lớp), learning rate chọn trên validation trong {2e-5, 5e-5, 1e-4}, 3 epoch, chọn epoch tốt nhất theo macro-F1 validation.

## 7. Evaluation

- Accuracy
- Macro-Precision, Macro-Recall, Macro-F1 (metric chính vì dữ liệu lệch lớp)
- Per-class F1 và Confusion Matrix
- Latency (ms/câu)
- Mean ± std trên 3 seed {1, 2, 3} cho các mô hình neural, McNemar test giữa baseline và mô hình chính

## 8. Main hypothesis

Fine-tuning DistilBERT pretrained sẽ cải thiện Macro-F1 trên test so với TF-IDF + Logistic Regression, và mức cải thiện lớn hơn ở các lớp ít dữ liệu (love, surprise) cũng như khi dữ liệu huấn luyện ít.

Đây là hypothesis, sẽ được kiểm tra bằng thí nghiệm.

## 9. Planned experiments

- E1 (representation): TF-IDF word vs TF-IDF char vs sentence embedding MiniLM đóng băng, cùng bộ phân loại Logistic Regression.
- E2 (model): BiLSTM huấn luyện từ đầu vs DistilBERT fine-tuning, 3 seed.
- E3 (data size): TF-IDF + LR vs DistilBERT khi dùng 10%, 25%, 50%, 100% tập train.
- Ablation: DistilBERT có pretrained weights vs cùng kiến trúc khởi tạo ngẫu nhiên.

## 10. Expected contribution

Một pipeline có thể tái lập, đánh giá có kiểm soát câu hỏi "pretrained Transformer có thực sự giúp phân loại cảm xúc câu ngắn không, giúp ở đâu và với chi phí bao nhiêu", kèm phân tích lỗi theo lớp, theo phủ định và theo độ dài câu.
