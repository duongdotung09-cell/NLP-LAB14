# Error Analysis

Mô hình phân tích: DistilBERT fine-tuned, seed 1 (cố định trước khi chạy), so với baseline TF-IDF word + LR. Dữ liệu: test set 2000 câu. Toàn bộ dự đoán nằm trong results/tables/test_predictions.csv (cột test_idx dùng để tra cứu).

## 1. Tổng quan lỗi

| | Baseline TF-IDF + LR | DistilBERT (seed 1) |
|---|---|---|
| Số câu sai | 238 | 147 |
| Accuracy | 0.881 | 0.9265 |
| Macro-F1 | 0.840 | 0.882 |

- 152 câu chỉ DistilBERT đúng, 61 câu chỉ baseline đúng (McNemar chi2 = 38.0, p ≈ 7e-10).
- 83 trong 147 lỗi của DistilBERT trùng đúng nhãn sai với baseline, tức hơn một nửa lỗi là chung cho cả hai cách biểu diễn.
- 27 lỗi của DistilBERT có confidence > 0.9, nên confidence cao không đảm bảo dự đoán đúng.

Các cặp nhầm lẫn nhiều nhất của DistilBERT (results/tables/confusion_counts_main.csv):

| Gold -> Predicted | Số câu |
|---|---|
| joy -> love | 29 |
| love -> joy | 22 |
| fear -> surprise | 14 |
| sadness -> anger | 13 |
| surprise -> fear | 12 |
| anger -> sadness | 9 |

Hai cụm lỗi chính là joy/love (51 câu, 35% số lỗi) và fear/surprise (26 câu, 18%). Đây là các cặp cảm xúc gần nhau về nghĩa.

Phân tích theo lát cắt (results/tables/slice_analysis.csv):

| Slice | n | Acc baseline | Acc DistilBERT |
|---|---|---|---|
| Có phủ định | 488 | 0.861 | 0.918 |
| Không phủ định | 1512 | 0.888 | 0.929 |
| Ngắn (<= 10 từ) | 502 | 0.930 | 0.922 |
| Trung bình (11-25 từ) | 983 | 0.889 | 0.934 |
| Dài (> 25 từ) | 515 | 0.817 | 0.917 |

DistilBERT cải thiện nhiều nhất ở câu dài (+10 điểm accuracy). Với câu ngắn, DistilBERT không tốt hơn baseline (0.922 so với 0.930, chỉ 1 seed nên chưa kết luận được là kém hơn).

## 2. Năm case đúng

### S1 - test_idx 915

- Input: "i felt really bad because claudia and i have always had an amazing time in la and i could feel that she was disappointed that this trip was not turning out to be as fun and amazing as it could have been"
- Prediction: sadness (0.999). Baseline: joy (0.32)
- Ground Truth: sadness
- Why correct: câu có nhiều từ tích cực ("amazing" 2 lần, "fun") nên baseline dựa trên túi từ nghiêng về joy. DistilBERT dùng ngữ cảnh: "felt really bad", "disappointed", "not turning out".
- Error Type (của baseline): Negation + Long document
- Possible Improvement: với baseline có thể thêm đặc trưng đánh dấu phạm vi phủ định (NOT_fun); với DistilBERT không cần sửa.

### S2 - test_idx 1576

- Input: "i cant do a simple math question and guess what i broke down in front of my tuition teacher whom i have known for almost years now feeling pressured and i feel so bad bout myself"
- Prediction: fear (0.998). Baseline: sadness (0.63)
- Ground Truth: fear
- Why correct: baseline bị chi phối bởi "broke down", "feel so bad" (thường là sadness). DistilBERT nhận ra cụm "feeling pressured", là từ cảm xúc thuộc nhóm fear quyết định nhãn.
- Error Type (của baseline): Ambiguous text (hai cảm xúc trong cùng một câu)
- Possible Improvement: không cần với DistilBERT. Câu này thực chất có cả sadness và fear, nên bài toán multi-label sẽ phù hợp hơn.

### S3 - test_idx 1860

- Input: "i feel so dirty but after spending a day at the mk show me and a buddy decided we would get the two player starter between us luckily for us both i liked the everblight and he liked the circle maybe a tad to much so it all worked out well"
- Prediction: sadness (0.999). Baseline: love (0.70)
- Ground Truth: sadness
- Why correct: phần lớn câu nói về việc mua đồ chơi ("liked" 2 lần, "luckily", "worked out well") nên baseline chọn love. DistilBERT giữ được cụm cảm xúc chính ở đầu câu "i feel so dirty".
- Error Type (của baseline): Long document (từ cảm xúc bị pha loãng bởi nội dung không liên quan)
- Possible Improvement: không cần với DistilBERT.

### S4 - test_idx 1306

- Input: "i feel a bit dazed but so excited i am going to be so protective she is not going to be let out until she is"
- Prediction: surprise (0.992). Baseline: joy (0.36)
- Ground Truth: surprise
- Why correct: surprise là lớp nhỏ nhất (66 câu test). "excited" kéo baseline về joy, DistilBERT gắn "feel a bit dazed" với surprise.
- Error Type (của baseline): Rare class + Ambiguous text
- Possible Improvement: không cần với DistilBERT. Lớp surprise vẫn có F1 thấp nhất (0.735), xem F3.

### S5 - test_idx 62

- Input: "i spent wandering around still kinda dazed and not feeling particularly sociable but because id been in hiding for a couple for days and it was getting to be a little unhealthy i made myself go down to the cross and hang out with folks"
- Prediction: joy (0.999). Baseline: surprise (0.44)
- Ground Truth: joy
- Why correct: theo nhãn thì đúng, nhưng người đọc khó gọi câu này là joy, vì người viết nói rõ "not feeling particularly sociable". Nhãn joy đến từ từ "sociable" đứng sau "feeling". Dataset được gán nhãn tự động dựa trên từ cảm xúc, và DistilBERT đã học đúng quy luật gán nhãn này, kể cả khi từ đó bị phủ định.
- Error Type: không có lỗi theo nhãn, nhưng đây là annotation artifact (Label ambiguity)
- Possible Improvement: gán nhãn lại thủ công một mẫu test để đo xem mô hình đúng với cảm xúc thật hay chỉ đúng với quy luật gán nhãn. Demo cho thấy cùng vấn đề: "i dont feel happy at all about how things turned out" được dự đoán joy với confidence 0.999.

## 3. Năm case sai

### F1 - test_idx 1270

- Input: "i feel very saddened that the king whom i once quite respected as far as monarchs go was ineffectual at best"
- Prediction: sadness (0.995). Baseline: joy (0.62)
- Ground Truth: joy
- Why wrong: câu rõ ràng thể hiện sadness ("very saddened"). Nhãn joy nhiều khả năng là nhiễu do gán nhãn tự động (từ "respected" thuộc nhóm tích cực). Ở đây mô hình đúng với nghĩa, còn nhãn gold sai.
- Error Type: Label ambiguity (nhãn nhiễu)
- Possible Improvement: làm sạch nhãn (ví dụ đánh dấu các câu mà mô hình rất tự tin nhưng trái nhãn để kiểm tra lại thủ công).

### F2 - test_idx 150

- Input: "im feeling rather angsty and listless"
- Prediction: joy (0.996). Baseline: sadness (0.76)
- Ground Truth: sadness
- Why wrong: "angsty" và "listless" là từ hiếm. WordPiece tách "angsty" thành các mảnh, không mang nghĩa cảm xúc rõ ràng, và mô hình rơi về lớp phổ biến nhất (joy) với confidence rất cao. Baseline đúng vì "listless" xuất hiện trong train với nhãn sadness.
- Error Type: Rare word
- Possible Improvement: tăng dữ liệu cho từ cảm xúc hiếm (thay thế đồng nghĩa), dùng mô hình pretrained lớn hơn có từ vựng phong phú hơn, hoặc ensemble với baseline TF-IDF khi DistilBERT gặp nhiều token hiếm.

### F3 - test_idx 1273

- Input: "i feel this strange sort of liberation"
- Prediction: fear (0.57). Baseline: surprise (0.50)
- Ground Truth: surprise
- Why wrong: trong dữ liệu, "strange"/"weird" xuất hiện cả trong câu fear lẫn surprise. Mô hình không chắc chắn (0.57) và chọn sai giữa hai lớp gần nhau. Đây là cụm lỗi fear/surprise (26 câu).
- Error Type: Ambiguous text + Rare class
- Possible Improvement: dùng class weight hoặc oversampling cho surprise (DistilBERT hiện huấn luyện không có class weight), hoặc với các dự đoán confidence < 0.6 thì trả về 2 nhãn hàng đầu thay vì 1.

### F4 - test_idx 1714

- Input: "i also do feel passionate about teaching"
- Prediction: joy (0.59). Baseline: love (0.83)
- Ground Truth: love
- Why wrong: "passionate" trong ngữ cảnh "about teaching" mang nghĩa nhiệt huyết, gần joy. Nhãn love đến từ từ "passionate" thuộc nhóm love. Ranh giới joy/love phụ thuộc vào từ khóa của quy trình gán nhãn hơn là nghĩa. Đây là cụm lỗi lớn nhất (51 câu).
- Error Type: Label ambiguity (joy vs love)
- Possible Improvement: gộp joy và love nếu ứng dụng không cần phân biệt, hoặc viết hướng dẫn gán nhãn rõ ràng và gán nhãn lại các câu biên.

### F5 - test_idx 688

- Input: "i feel hated in cempaka"
- Prediction: anger (0.95). Baseline: anger (0.83)
- Ground Truth: sadness
- Why wrong: "hated" thường xuất hiện trong câu anger ("i hated school"), nhưng ở dạng bị động "feel hated" người viết là nạn nhân và cảm thấy buồn. Cả hai mô hình đều bám vào từ khóa "hated". "cempaka" là tên riêng hiếm, không giúp được gì.
- Error Type: Ambiguous text (vai trò ngữ nghĩa: người thực hiện hay người chịu cảm xúc) + Rare word
- Possible Improvement: thêm ví dụ huấn luyện có dạng bị động ("feel hated/rejected/ignored" -> sadness). Lỗi này giống nhau ở cả hai mô hình nên ensemble không giúp được.

## 4. Kết luận từ error analysis

- Phần lớn lỗi còn lại nằm ở ranh giới giữa các cảm xúc gần nhau (joy/love, fear/surprise, sadness/anger), không phải lỗi ngẫu nhiên.
- Một phần lỗi là do nhãn nhiễu (F1, F4). Vì vậy accuracy test khoảng 0.93 không phản ánh chính xác khả năng hiểu cảm xúc thật.
- DistilBERT tốt hơn rõ ở câu dài và câu có nhiều cảm xúc lẫn lộn (S1-S3). Ở câu ngắn chỉ có một từ cảm xúc hiếm (F2), baseline có thể tốt hơn.
- Mô hình học theo quy luật gán nhãn dựa trên từ cảm xúc, kể cả khi từ đó bị phủ định (S5, demo). Lát cắt "có phủ định" có accuracy cao (0.918) chỉ vì nhãn cũng bỏ qua phủ định, nên không chứng minh mô hình hiểu phủ định.
