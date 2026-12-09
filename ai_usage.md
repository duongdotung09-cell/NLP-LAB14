# AI Usage Log

Công cụ: Claude Code. Chỉ dùng cho các việc mục 32 cho phép: tra documentation, debug, boilerplate, refactor, giải thích lỗi, vẽ hình.

| Task | AI used? | How? | Human verification |
|---|---|---|---|
| Chọn bài toán, dataset, Track B | No | - | - |
| project_proposal.md | No | - | - |
| Thiết kế E1, E2, E3, ablation, seed, siêu tham số | No | - | - |
| src/data.py | Yes | Tra API datasets, boilerplate | Đối chiếu số câu, phân bố nhãn với dataset card |
| src/preprocessing.py | No | - | - |
| src/baseline.py | Yes | Tra tham số TfidfVectorizer, LogisticRegression | Kiểm tra grid search chỉ dùng validation |
| MiniLM embedding + LR | Yes | Tra docs sentence-transformers | Kiểm tra shape embedding, so với TF-IDF |
| Vòng train DistilBERT / BiLSTM | Yes | Boilerplate AdamW, scheduler, AMP, padding | Đọc lại code, chạy --smoke trên CPU |
| Metric và McNemar | No | - | So với sklearn.metrics, tính tay McNemar |
| src/evaluation.py | Yes | Refactor notebook thành script, boilerplate cache run | Chạy lại thấy bỏ qua run cũ, đếm dòng experiments/*.csv |
| Lỗi không lưu model chính do cache | Yes | Giải thích lỗi | Sửa, kiểm tra artifacts/main_model |
| Vẽ hình | Yes | Gợi ý code matplotlib | So hình với CSV |
| src/application.py | Yes | Boilerplate argparse, đọc file | Chạy trên demo/examples.txt |
| Notebook Colab (không nộp) | Yes | Sinh notebook chạy code, tải kết quả | So log chạy với experiments/*.csv |
| presentation.pdf | Yes | Code dựng slide, nội dung không dùng AI | So số liệu trên slide với results/ |
| README | Yes | Bản nháp | Sửa lại, chạy thử theo các bước |
| Chọn 10 case error analysis, phân loại lỗi | No | - | - |
| Diễn giải kết quả, ablation, kết luận, limitations | No | - | - |
