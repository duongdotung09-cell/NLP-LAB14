"""Demo: Text -> Predicted emotion -> Confidence (kèm top-3 và dự đoán của baseline để đối chiếu).

python src/application.py --text "i feel so alone tonight"
python src/application.py --file demo/examples.txt --out demo/demo_output.txt
"""
import argparse
import sys
from pathlib import Path

import joblib
import numpy as np
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parent))
from preprocessing import normalize  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]


class EmotionClassifier:
    def __init__(self, model_dir, baseline_path=None):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.tok = AutoTokenizer.from_pretrained(model_dir)
        self.model = AutoModelForSequenceClassification.from_pretrained(model_dir).to(self.device).eval()
        self.labels = [self.model.config.id2label[i] for i in range(self.model.config.num_labels)]
        self.baseline = joblib.load(baseline_path) if baseline_path and Path(baseline_path).exists() else None

    @torch.no_grad()
    def predict(self, text, k=3):
        x = self.tok([normalize(text)], truncation=True, max_length=128, return_tensors="pt").to(self.device)
        probs = torch.softmax(self.model(**x).logits.float(), -1)[0].cpu().numpy()
        top = np.argsort(-probs)[:k]
        res = {"text": text, "label": self.labels[top[0]], "confidence": float(probs[top[0]]),
               "top_k": [(self.labels[i], float(probs[i])) for i in top]}
        if self.baseline is not None:
            bp = self.baseline.predict_proba([text])[0]
            res["baseline"] = (self.labels[int(bp.argmax())], float(bp.max()))
        return res


def format_result(r):
    lines = [f"Input      : {r['text']}",
             f"Prediction : {r['label']}  (confidence {r['confidence']:.3f})",
             "Top-3      : " + ", ".join(f"{l} {p:.3f}" for l, p in r["top_k"])]
    if "baseline" in r:
        lines.append(f"Baseline   : {r['baseline'][0]}  (TF-IDF + LR, confidence {r['baseline'][1]:.3f})")
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=str(ROOT / "artifacts" / "main_model"))
    ap.add_argument("--baseline", default=str(ROOT / "artifacts" / "baseline_tfidf_lr.joblib"))
    ap.add_argument("--text")
    ap.add_argument("--file")
    ap.add_argument("--out")
    args = ap.parse_args()
    clf = EmotionClassifier(args.model, args.baseline)
    texts = [args.text] if args.text else [l.strip() for l in open(args.file, encoding="utf-8") if l.strip()]
    blocks = [format_result(clf.predict(t)) for t in texts]
    output = "\n\n".join(blocks)
    print(output)
    if args.out:
        Path(args.out).write_text(output + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
