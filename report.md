# LAB 14 Final Report - Emotion Classification: Does a Pretrained Transformer Really Help?

Track B - Transformer Classification. Mọi số liệu lấy từ experiments/*.csv và results/ (một lần chạy trên Google Colab, GPU T4).

## 1. Problem Definition

Bài toán: cho một câu tiếng Anh ngắn trên mạng xã hội, xác định cảm xúc chính của người viết trong 6 lớp: sadness, joy, love, anger, fear, surprise. Ứng dụng: theo dõi phản hồi khách hàng, ưu tiên các tin nhắn tiêu cực trong hệ thống hỗ trợ.

Formulation:

D = {(x_i, y_i)}, i = 1..N, N = 20000

x_i là một câu (trung bình 19 từ, dài nhất 66 từ), y_i ∈ {0..5}. Mô hình học f: x -> phân phối xác suất trên 6 lớp, dự đoán y_hat = argmax f(x).

Evaluation criteria: macro-F1 là metric chính vì dữ liệu lệch lớp (surprise chỉ chiếm 3.6%), nên accuracy có thể cao dù mô hình bỏ qua lớp nhỏ. Báo cáo thêm accuracy, macro precision/recall, per-class F1, confusion matrix và latency.

Câu hỏi nghiên cứu chính: fine-tune một Transformer pretrained có thực sự tốt hơn TF-IDF + Logistic Regression trên bài toán này không, tốt hơn ở đâu và với chi phí bao nhiêu?

## 2. Related NLP Concepts

- TF-IDF (LAB 01): biểu diễn sparse theo tần suất từ / n-gram, trọng số giảm cho các từ phổ biến.
- Embedding (LAB 03): sentence embedding MiniLM, vector dense 384 chiều, được dùng ở dạng đóng băng.
- Classification (LAB 04): Logistic Regression multinomial trên các biểu diễn khác nhau.
- RNN/LSTM (LAB 05): BiLSTM với max pooling, học từ đầu.
- Transformer và pretraining/fine-tuning (LAB 07, 08): DistilBERT (6 layer self-attention, WordPiece) được pretrain bằng masked language modeling + distillation, sau đó fine-tune toàn bộ với một classification head trên token [CLS].
- Thực nghiệm: baseline, controlled experiment, ablation, error analysis, repeated runs với nhiều seed.

## 3. Dataset

- Nguồn: dair-ai/emotion (Hugging Face, cấu hình "split"), tweet tiếng Anh được gán nhãn tự động theo từ cảm xúc / hashtag.
- Split chính thức: train 16000, validation 2000, test 2000.

| split | sadness | joy | love | anger | fear | surprise |
|---|---|---|---|---|---|---|
| train | 4666 | 5362 | 1304 | 2159 | 1937 | 572 |
| validation | 550 | 704 | 178 | 275 | 212 | 81 |
| test | 581 | 695 | 159 | 275 | 224 | 66 |

- Preprocessing: chữ thường, bỏ URL / token "href/http", gộp khoảng trắng. TF-IDF và BiLSTM dùng tách từ bằng regex, DistilBERT và MiniLM dùng tokenizer riêng của mô hình, max_length 128.
- Sử dụng split: train để huấn luyện. Validation để chọn C, class_weight, learning rate và epoch tốt nhất. Test chỉ để báo cáo, không dùng cho bất kỳ lựa chọn nào. Seed dùng cho error analysis và demo (seed 1) được cố định trong config trước khi chạy.

## 4. Baseline

- Majority class (luôn dự đoán joy): macro-F1 0.086, accuracy 0.348. Đây là mức sàn.
- Baseline chính: TF-IDF word 1-2 gram (min_df 2, sublinear tf) + Logistic Regression. Grid trên validation: C ∈ {0.3, 1, 3, 10, 30} x class_weight ∈ {none, balanced}. Tốt nhất: C = 3, balanced, val macro-F1 0.861.
- Kết quả test: accuracy 0.881, macro-F1 0.840, 0.04 ms/câu trên CPU.

Nếu không dùng Transformer, hệ thống đã đạt macro-F1 0.84. Đây là mức mà phương pháp chính cần vượt qua.

## 5. Proposed System

```
Text -> normalize -> WordPiece tokenizer (max 128) -> DistilBERT (pretrained) -> [CLS] -> Linear -> softmax -> nhãn + confidence
```

- Mô hình: distilbert-base-uncased (66M tham số) + classification head 6 lớp.
- Huấn luyện: AdamW, weight decay 0.01, linear warmup 10%, 3 epoch, batch 32, mixed precision fp16, gradient clipping 1.0.
- Learning rate chọn trên validation (seed 1): 2e-5 -> 0.912, 5e-5 -> 0.922, 1e-4 -> 0.918. Chọn 5e-5.
- Chọn epoch có val macro-F1 cao nhất (đều là epoch 3).
- Ứng dụng (src/application.py): nhận văn bản, trả về nhãn, confidence, top-3, kèm dự đoán của baseline để đối chiếu. Kết quả chạy demo ở demo/demo_output.txt.

## 6. Experimental Design

### E1 - Representation

- Research Question: với cùng bộ phân loại tuyến tính, biểu diễn nào phù hợp nhất cho phân loại cảm xúc?
- Independent Variable: biểu diễn (TF-IDF word 1-2 gram, TF-IDF char_wb 2-5 gram, MiniLM sentence embedding đóng băng).
- Controlled Variables: Logistic Regression, cùng grid C x class_weight chọn trên validation, cùng split.
- Dependent Variable: test macro-F1, accuracy, latency.
- Prediction: MiniLM embedding > TF-IDF word > TF-IDF char.
- Reason: embedding dense nắm được đồng nghĩa ("furious" ~ "angry") mà TF-IDF không làm được.

### E2 - Model (LSTM vs Transformer)

- Research Question: Transformer pretrained fine-tune có tốt hơn mô hình chuỗi học từ đầu không?
- Independent Variable: BiLSTM (embedding 128, hidden 128, random init, 10 epoch, chọn epoch theo validation) vs DistilBERT fine-tuned.
- Controlled Variables: cùng train/validation/test, cùng tiêu chí chọn epoch (val macro-F1), seed {1, 2, 3}.
- Dependent Variable: test macro-F1 (mean ± std), accuracy, thời gian huấn luyện, latency.
- Prediction: DistilBERT hơn BiLSTM ít nhất 2 điểm macro-F1.
- Reason: pretraining cung cấp tri thức ngôn ngữ, self-attention xử lý câu dài tốt hơn.

### E3 - Training data size

- Research Question: lợi thế của pretrained Transformer so với TF-IDF thay đổi thế nào khi có ít dữ liệu gán nhãn?
- Independent Variable: tỉ lệ train {10%, 25%, 50%, 100%} (1600, 3999, 8000, 16000 câu), lấy mẫu phân tầng.
- Controlled Variables: validation và test đầy đủ, siêu tham số DistilBERT cố định (lr 5e-5, 3 epoch), LR chọn lại C/class_weight trên validation cho mỗi tỉ lệ, seed {1, 2, 3} (seed quyết định cả mẫu con và khởi tạo).
- Dependent Variable: test macro-F1 (mean ± std).
- Prediction: khoảng cách DistilBERT - TF-IDF lớn nhất ở 10% và thu hẹp dần khi tăng dữ liệu.
- Reason: pretrained model đã biết nghĩa từ nên cần ít ví dụ hơn, còn TF-IDF chỉ biết các từ đã thấy trong train.

### Ablation

DistilBERT pretrained vs cùng kiến trúc khởi tạo ngẫu nhiên. Chi tiết trong ablation.md.

## 7. Results

### Bảng kết quả chính (test set, results/final_results.csv)

| System | Runs | Val macro-F1 | Test accuracy | Test macro-F1 | Latency (ms/câu) |
|---|---|---|---|---|---|
| Majority class | 1 | 0.087 | 0.348 | 0.086 | 0.006 (CPU) |
| TF-IDF word + LR (baseline) | 1 | 0.861 | 0.881 | 0.840 | 0.04 (CPU) |
| TF-IDF char + LR | 1 | 0.851 | 0.864 | 0.820 | 0.28 (CPU) |
| MiniLM embedding (frozen) + LR | 1 | 0.634 | 0.686 | 0.604 | 0.51 (GPU) |
| BiLSTM (random init) | 3 | 0.899 | 0.912 ± 0.004 | 0.869 ± 0.006 | 0.04 (GPU) |
| DistilBERT scratch | 3 | 0.883 | 0.894 ± 0.002 | 0.849 ± 0.008 | 0.44 (GPU) |
| DistilBERT fine-tuned (main) | 3 | 0.918 | 0.930 ± 0.003 | 0.888 ± 0.005 | 0.44 (GPU) |

Latency là thời gian suy luận theo batch chia cho số câu (batch 128-256). Các hệ thống tuyến tính chạy trên CPU, các mô hình neural chạy trên GPU T4, nên latency giữa hai nhóm không so sánh trực tiếp được. Mô hình tuyến tính là run tất định duy nhất (không có std).

### Bảng theo experiment

| Experiment | Setting | Metric | Result |
|---|---|---|---|
| E1 | TF-IDF word + LR | macro-F1 | 0.840 |
| E1 | TF-IDF char + LR | macro-F1 | 0.820 |
| E1 | MiniLM frozen + LR | macro-F1 | 0.604 |
| E2 | BiLSTM | macro-F1 | 0.869 ± 0.006 |
| E2 | DistilBERT fine-tuned | macro-F1 | 0.888 ± 0.005 |
| E3 | 10% - TF-IDF / DistilBERT | macro-F1 | 0.581 ± 0.014 / 0.661 ± 0.009 |
| E3 | 25% - TF-IDF / DistilBERT | macro-F1 | 0.738 ± 0.013 / 0.867 ± 0.014 |
| E3 | 50% - TF-IDF / DistilBERT | macro-F1 | 0.793 ± 0.010 / 0.879 ± 0.005 |
| E3 | 100% - TF-IDF / DistilBERT | macro-F1 | 0.840 ± 0.000 / 0.888 ± 0.005 |
| Ablation | pretrained / scratch | macro-F1 | 0.888 ± 0.005 / 0.849 ± 0.008 |

Hình: results/figures/main_results.png, exp03_data_size.png, per_class_f1.png, confusion_baseline.png, confusion_main.png.

### E1 - kết quả

- Observed Result: TF-IDF word (0.840) > TF-IDF char (0.820) >> MiniLM (0.604).
- Prediction Correct? Không. MiniLM kém nhất, thấp hơn TF-IDF 24 điểm.
- Why? MiniLM được huấn luyện cho semantic similarity, nên vector câu mã hóa chủ đề / nội dung ("đi học", "mua đồ") nhiều hơn từ cảm xúc cụ thể. Khi đóng băng và chỉ dùng bộ phân loại tuyến tính, thông tin từ cảm xúc bị pha loãng. Nhãn của dataset lại gắn chặt với một từ cảm xúc cụ thể, nên TF-IDF bắt tín hiệu này trực tiếp. Char n-gram không thêm lợi ích vì văn bản ít lỗi chính tả, mà lại có nhiều đặc trưng nhiễu hơn.
- Interpretation: embedding dense không tự động tốt hơn TF-IDF. Embedding chỉ có ích khi được huấn luyện cho đúng tác vụ (xem E2: DistilBERT fine-tune toàn bộ).

### E2 - kết quả

- Observed Result: DistilBERT 0.888 ± 0.005 so với BiLSTM 0.869 ± 0.006, chênh +1.8 điểm macro-F1. Huấn luyện mất khoảng 105 giây so với 17 giây, suy luận chậm hơn khoảng 11 lần trên GPU.
- Prediction Correct? Đúng một phần. Chiều kết quả đúng và khoảng cách lớn hơn khoảng 3 lần std, nhưng mức chênh nhỏ hơn 2 điểm đã dự đoán.
- Why? BiLSTM 1.2M tham số (vocab 7399 từ) học từ đầu đã bắt được phần lớn tín hiệu từ khóa cảm xúc. Lợi thế còn lại của DistilBERT nằm ở các câu dài và câu nhiều cảm xúc lẫn lộn (error_analysis.md, S1-S3).
- Interpretation: Transformer pretrained tốt hơn, nhưng chi phí tăng nhiều so với mức cải thiện. Nếu cần chạy trên CPU với latency thấp, BiLSTM là lựa chọn hợp lý.

### E3 - kết quả

- Observed Result: DistilBERT tốt hơn ở mọi tỉ lệ. Khoảng cách: +7.9 (10%), +12.9 (25%), +8.5 (50%), +4.8 (100%) điểm macro-F1.
- Prediction Correct? Đúng một phần. Khoảng cách thu hẹp từ 25% đến 100%, nhưng lớn nhất ở 25% chứ không phải 10%.
- Why? Ở 10% (130 câu love, 57 câu surprise), DistilBERT với 3 epoch (150 bước cập nhật) và không có class weight gần như bỏ qua các lớp nhỏ: F1 của surprise chỉ 0.11-0.35, F1 của love 0.20-0.46, trong khi vẫn đạt accuracy 0.82. TF-IDF + LR dùng class_weight balanced (chọn trên validation) nên giữ được các lớp nhỏ tốt hơn tương đối.
- Interpretation: pretraining giúp nhiều nhất khi dữ liệu ở mức vừa phải (vài nghìn câu). Ở mức rất ít dữ liệu, xử lý mất cân bằng lớp quan trọng không kém việc chọn mô hình.

### Kiểm định hypothesis chính

- Hypothesis: fine-tune DistilBERT cải thiện macro-F1 so với TF-IDF + LR, và cải thiện nhiều hơn ở các lớp nhỏ.
- Phần 1 được ủng hộ trên test set này: +4.8 điểm macro-F1 (0.888 ± 0.005 so với 0.840). McNemar giữa baseline và DistilBERT seed 1: 152 câu chỉ DistilBERT đúng, 61 câu chỉ baseline đúng, p ≈ 7e-10.
- Phần 2 chỉ đúng một phần (per-class F1, seed 1). Love tăng nhiều nhất (0.768 -> 0.840), nhưng surprise tăng ít nhất (0.709 -> 0.735) và vẫn là lớp yếu nhất.

## 8. Error Analysis

Chi tiết 5 case đúng, 5 case sai trong error_analysis.md. Tóm tắt:

- DistilBERT sai 147/2000 câu, baseline sai 238/2000. 83 lỗi của DistilBERT trùng với lỗi của baseline.
- Cụm lỗi chính: joy/love (51 câu, 35% số lỗi), fear/surprise (26 câu), sadness/anger (22 câu).
- DistilBERT tốt hơn nhiều ở câu dài trên 25 từ (accuracy 0.917 so với 0.817), nhưng không tốt hơn ở câu ngắn đến 10 từ (0.922 so với 0.930).
- Loại lỗi: Label ambiguity / nhãn nhiễu (F1, F4), Rare word (F2), Ambiguous text giữa hai lớp gần nhau (F3, F5).
- Phát hiện quan trọng: nhãn được gán theo từ cảm xúc, kể cả khi từ đó bị phủ định ("not feeling particularly sociable" -> joy). Mô hình học theo quy luật này. Trong demo, "i dont feel happy at all about how things turned out" được dự đoán joy với confidence 0.999. Do đó accuracy cao trên test không có nghĩa là mô hình hiểu phủ định.

## 9. Ablation Study

Chi tiết trong ablation.md. Bỏ pretrained weights (cùng kiến trúc, cùng ngân sách 3 epoch, lr chọn riêng trên validation) làm macro-F1 giảm từ 0.888 ± 0.005 xuống 0.849 ± 0.008 (-3.8 điểm), giảm nhiều nhất ở lớp love. DistilBERT scratch còn kém hơn BiLSTM (0.869). Vậy lợi thế của hệ thống chính đến từ pretraining, không đến từ riêng kiến trúc Transformer.

## 10. Limitations

1. Nhãn nhiễu và mang tính artifact: dataset được gán nhãn tự động theo từ cảm xúc, nên các case F1, F4, S5 cho thấy nhãn gold có thể trái với nghĩa câu. Test accuracy 0.93 đo mức khớp với quy luật gán nhãn, không phải độ chính xác so với đánh giá của con người. Project chưa gán nhãn lại thủ công tập nào để đo khoảng cách này.
2. Phủ định không được kiểm tra đúng cách: không có tập test nào mà nhãn phản ánh đúng phủ định. Câu demo "i dont feel happy at all..." bị dự đoán joy với confidence 0.999, nên không thể triển khai cho các ứng dụng cần phát hiện cảm xúc tiêu cực được diễn đạt bằng phủ định.
3. Domain hẹp: chỉ có tweet tiếng Anh, viết thường, không dấu câu, phần lớn có dạng "i feel ...". Kết quả có thể không đúng với review sản phẩm, email, văn bản tiếng Việt, hoặc câu không chứa từ "feel".
4. Single-label: mỗi câu chỉ có một nhãn trong khi nhiều câu có hai cảm xúc (S2: sadness và fear). Macro-F1 phạt cả những dự đoán hợp lý về mặt nghĩa.
5. Lớp surprise chỉ có 66 câu test, nên F1 của surprise (0.735) có độ bất định lớn: chỉ cần 5 câu đúng/sai khác đi là F1 thay đổi vài điểm. Các kết luận per-class cho surprise và love chỉ dựa trên seed 1.
6. Số seed nhỏ: mean ± std chỉ tính trên 3 seed. McNemar và error analysis chỉ dùng seed 1. Mô hình tuyến tính là một run duy nhất, và std = 0 của TF-IDF ở 100% không phản ánh biến thiên khi đổi tập train.
7. Ngân sách huấn luyện cố định: DistilBERT chỉ chạy 3 epoch, không có class weight, và chỉ dò 3 learning rate. Bản scratch và kết quả 10% dữ liệu có thể cải thiện nếu huấn luyện lâu hơn hoặc cân bằng lớp, nên mức chênh trong ablation và E3 chỉ đúng với ngân sách này.
8. Latency không cùng phần cứng: baseline đo trên CPU, DistilBERT đo trên GPU T4 với batch 128. Latency của DistilBERT cho từng câu đơn lẻ trên CPU (trường hợp triển khai phổ biến) chưa được đo.
9. Confidence chưa được hiệu chỉnh: 27 trong 147 lỗi có confidence > 0.9, nên không thể dùng confidence làm ngưỡng tin cậy khi chưa calibrate (ví dụ temperature scaling trên validation).

## 11. AI Usage

Xem ai_usage.md.

## 12. Conclusion

Trên test set chính thức gồm 2000 câu của dair-ai/emotion, với các thiết lập thí nghiệm ở trên, DistilBERT fine-tuned đạt macro-F1 0.888 ± 0.005 (3 seed), so với 0.840 của baseline TF-IDF + Logistic Regression và 0.869 ± 0.006 của BiLSTM. Cải thiện so với baseline có ý nghĩa thống kê theo McNemar (seed 1, p ≈ 7e-10). Cải thiện tập trung ở câu dài (accuracy +10 điểm), ở lớp love và ở mức dữ liệu vừa phải (+12.9 điểm macro-F1 khi chỉ có 4000 câu train).

Ablation cho thấy pretraining đóng góp khoảng 3.8 điểm macro-F1, và không có pretraining thì kiến trúc Transformer không tốt hơn BiLSTM. Biểu diễn sentence embedding đóng băng (MiniLM) kém hơn TF-IDF rất nhiều, trái với dự đoán ban đầu.

Tuy nhiên, lỗi vẫn còn ở ranh giới joy/love và fear/surprise, ở các từ cảm xúc hiếm, và mô hình bỏ qua phủ định vì nhãn của dataset cũng bỏ qua phủ định. Vậy câu trả lời cho câu hỏi của Track B là: trên dataset này, pretrained Transformer có cải thiện, nhưng ở mức vừa phải (khoảng 5 điểm macro-F1 so với TF-IDF, 1.8 điểm so với BiLSTM), đổi lại thời gian suy luận chậm hơn khoảng 11 lần so với BiLSTM trên cùng GPU. Kết quả không chứng minh mô hình hiểu cảm xúc tốt hơn theo nghĩa của con người.
