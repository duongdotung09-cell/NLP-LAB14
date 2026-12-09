# LAB 14 - Emotion Classification: TF-IDF baseline vs fine-tuned DistilBERT

Track B. Bài toán: phân loại một câu tiếng Anh ngắn vào 1 trong 6 cảm xúc (sadness, joy, love, anger, fear, surprise) trên dataset dair-ai/emotion.

Chi tiết: project_proposal.md (đề xuất), report.md (báo cáo), error_analysis.md, ablation.md, ai_usage.md, presentation.pdf.

## Cấu trúc

```
src/data.py            tải dataset, cache CSV, lấy mẫu con phân tầng
src/preprocessing.py   chuẩn hóa, tách từ, vocab cho BiLSTM, cờ phủ định / độ dài
src/baseline.py        majority class, TF-IDF + Logistic Regression (grid search trên validation)
src/model.py           MiniLM embedding + LR, BiLSTM, DistilBERT fine-tuning / scratch
src/evaluation.py      metric và script chạy toàn bộ thí nghiệm, sinh bảng + hình
src/application.py     demo: text -> nhãn -> confidence
configs/config.yaml    toàn bộ siêu tham số và seed
experiments/           exp01.csv, exp02.csv, exp03.csv (mọi run đã chạy)
results/               final_results.csv, tables/, figures/
demo/                  examples.txt, demo_output.txt
```

## 1. Install

```
pip install -r requirements.txt
```

Yêu cầu Python 3.10 trở lên. Kết quả trong bài được chạy bằng PyTorch + CUDA trên GPU NVIDIA T4 (Google Colab).

## 2. Download data

Tự động khi chạy bước 4 (src/data.py tải dair-ai/emotion và lưu vào data/raw/). Xem data/README.md.

## 3. Preprocess

Không có bước riêng: chuẩn hóa văn bản (chữ thường, bỏ URL, gộp khoảng trắng) nằm trong src/preprocessing.py và được gọi bên trong vectorizer / tokenizer khi huấn luyện.

## 4. Train / index và 5. Evaluate

```
python src/evaluation.py --config configs/config.yaml
```

Lệnh này chạy lần lượt: E1 (representation), chọn learning rate cho DistilBERT trên validation, E2 (BiLSTM vs DistilBERT, 3 seed), ablation (pretrained vs scratch), E3 (kích thước dữ liệu), rồi ghi experiments/*.csv, results/final_results.csv, results/tables/*, results/figures/*. Mô hình chính được lưu ở artifacts/main_model (không nộp vì nặng).

Mỗi run được cache trong artifacts/runs/, chạy lại sẽ bỏ qua các run đã xong. Kiểm tra nhanh trên CPU: thêm cờ --smoke.

Demo:

```
python src/application.py --text "i feel nervous about the interview tomorrow"
python src/application.py --file demo/examples.txt --out demo/demo_output.txt
```

## 6. Reproduce results

```
bash run.sh
```

Thời gian khoảng 30-45 phút trên T4.

Seed: Logistic Regression = 42 (config: seed), seed huấn luyện neural và lấy mẫu con E3 = 1, 2, 3 (config: seeds), mô hình chính dùng cho error analysis và demo = seed 1 (cố định trước khi chạy). Các mô hình neural báo cáo mean ± std trên 3 seed, các mô hình tuyến tính là run tất định duy nhất. Kết quả GPU có thể lệch nhẹ giữa các lần chạy do phép toán không tất định của cuDNN.

## AI Usage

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
