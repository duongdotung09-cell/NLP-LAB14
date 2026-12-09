"""Tiền xử lý văn bản: chuẩn hóa, tách từ, từ điển cho BiLSTM, các đặc trưng phục vụ phân tích lỗi."""
import re
from collections import Counter

URL_RE = re.compile(r"(https?://\S+|www\.\S+|\bhref\b|\bhttp\b)")
TOKEN_RE = re.compile(r"[a-z0-9']+")
NEGATIONS = {"not", "no", "never", "nothing", "nobody", "none", "nor", "cannot", "without",
             "dont", "didnt", "doesnt", "isnt", "wasnt", "arent", "werent", "cant", "couldnt",
             "wont", "wouldnt", "shouldnt", "havent", "hasnt", "hadnt", "aint"}


def normalize(text):
    text = URL_RE.sub(" ", str(text).lower())
    return re.sub(r"\s+", " ", text).strip()


def tokenize(text):
    return TOKEN_RE.findall(normalize(text))


def has_negation(text):
    return any(t in NEGATIONS or t.endswith("n't") for t in tokenize(text))


def length_bucket(text):
    n = len(tokenize(text))
    return "short (<=10)" if n <= 10 else ("medium (11-25)" if n <= 25 else "long (>25)")


class Vocab:
    PAD, UNK = 0, 1

    def __init__(self, texts, min_freq=2):
        counts = Counter(t for x in texts for t in tokenize(x))
        self.itos = ["<pad>", "<unk>"] + sorted(w for w, c in counts.items() if c >= min_freq)
        self.stoi = {w: i for i, w in enumerate(self.itos)}

    def __len__(self):
        return len(self.itos)

    def encode(self, text, max_length):
        ids = [self.stoi.get(t, self.UNK) for t in tokenize(text)][:max_length]
        return ids or [self.UNK]
