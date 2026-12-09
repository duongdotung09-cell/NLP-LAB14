"""Các mô hình chính: sentence embedding + LR, BiLSTM (từ đầu), DistilBERT fine-tuning (pretrained hoặc scratch)."""
import random
import time

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import f1_score
from transformers import (AutoConfig, AutoModel, AutoModelForSequenceClassification, AutoTokenizer,
                          get_linear_schedule_with_warmup)

from preprocessing import Vocab, normalize

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def _batches(n, batch_size, shuffle, rng=None):
    idx = rng.permutation(n) if shuffle else np.arange(n)
    for i in range(0, n, batch_size):
        yield idx[i:i + batch_size]


def _sync():
    if DEVICE.type == "cuda":
        torch.cuda.synchronize()


# ---------------- Sentence embedding (frozen) ----------------

@torch.no_grad()
def encode_sentences(texts, cfg):
    """Mean pooling trên all-MiniLM-L6-v2, chuẩn hóa L2. Trả về (embeddings, ms/câu)."""
    tok = AutoTokenizer.from_pretrained(cfg["name"])
    enc = AutoModel.from_pretrained(cfg["name"]).to(DEVICE).eval()
    texts = [normalize(t) for t in texts]
    out = []
    _sync()
    t0 = time.perf_counter()
    for b in _batches(len(texts), cfg["batch_size"], False):
        x = tok([texts[i] for i in b], padding=True, truncation=True, max_length=cfg["max_length"],
                return_tensors="pt").to(DEVICE)
        h = enc(**x).last_hidden_state
        m = x["attention_mask"].unsqueeze(-1).float()
        e = (h * m).sum(1) / m.sum(1).clamp(min=1e-9)
        out.append(torch.nn.functional.normalize(e, dim=-1).cpu())
    _sync()
    return torch.cat(out).numpy(), (time.perf_counter() - t0) * 1000 / len(texts)


# ---------------- BiLSTM ----------------

class BiLSTMClassifier(nn.Module):
    def __init__(self, vocab_size, n_labels, emb_dim, hidden_dim, dropout):
        super().__init__()
        self.emb = nn.Embedding(vocab_size, emb_dim, padding_idx=Vocab.PAD)
        self.lstm = nn.LSTM(emb_dim, hidden_dim, batch_first=True, bidirectional=True)
        self.drop = nn.Dropout(dropout)
        self.out = nn.Linear(2 * hidden_dim, n_labels)

    def forward(self, ids):                       # ids: (B, T)
        h, _ = self.lstm(self.emb(ids))           # (B, T, 2H)
        h = h.masked_fill((ids == Vocab.PAD).unsqueeze(-1), -1e4)
        return self.out(self.drop(h.max(dim=1).values))   # max pooling -> (B, n_labels)


def _pad(seqs):
    ids = torch.zeros(len(seqs), max(len(s) for s in seqs), dtype=torch.long)
    for i, s in enumerate(seqs):
        ids[i, :len(s)] = torch.tensor(s)
    return ids


class BiLSTMRunner:
    def __init__(self, cfg, n_labels):
        self.cfg, self.n_labels = cfg, n_labels

    def fit(self, train, val, seed, log):
        cfg = self.cfg
        set_seed(seed)
        self.vocab = Vocab(train["text"], cfg["min_freq"])
        self.model = BiLSTMClassifier(len(self.vocab), self.n_labels, cfg["embedding_dim"],
                                      cfg["hidden_dim"], cfg["dropout"]).to(DEVICE)
        opt = torch.optim.Adam(self.model.parameters(), lr=cfg["learning_rate"])
        X = [self.vocab.encode(t, cfg["max_length"]) for t in train["text"]]
        y = torch.tensor(train["label"].values)
        rng = np.random.RandomState(seed)
        best = (-1, None, 0)
        for epoch in range(1, cfg["epochs"] + 1):
            self.model.train()
            t0, total = time.time(), 0.0
            for b in _batches(len(X), cfg["batch_size"], True, rng):
                loss = nn.functional.cross_entropy(self.model(_pad([X[i] for i in b]).to(DEVICE)), y[b].to(DEVICE))
                opt.zero_grad()
                loss.backward()
                opt.step()
                total += loss.item() * len(b)
            f1 = f1_score(val["label"], self.predict_proba(val["text"])[0].argmax(1), average="macro")
            log(epoch=epoch, train_loss=total / len(X), val_macro_f1=f1, seconds=time.time() - t0)
            if f1 > best[0]:
                best = (f1, {k: v.detach().cpu().clone() for k, v in self.model.state_dict().items()}, epoch)
        self.model.load_state_dict(best[1])
        return {"val_macro_f1": best[0], "best_epoch": best[2]}

    @torch.no_grad()
    def predict_proba(self, texts, batch_size=256):
        self.model.eval()
        X = [self.vocab.encode(t, self.cfg["max_length"]) for t in texts]
        out = []
        _sync()
        t0 = time.perf_counter()
        for b in _batches(len(X), batch_size, False):
            out.append(torch.softmax(self.model(_pad([X[i] for i in b]).to(DEVICE)), -1).cpu())
        _sync()
        return torch.cat(out).numpy(), (time.perf_counter() - t0) * 1000 / len(X)


# ---------------- Transformer fine-tuning ----------------

class TransformerRunner:
    """DistilBERT cho sequence classification. pretrained=False: cùng kiến trúc, khởi tạo ngẫu nhiên (ablation)."""

    def __init__(self, cfg, labels, pretrained=True):
        self.cfg, self.labels, self.pretrained = cfg, labels, pretrained

    def _build(self, seed):
        set_seed(seed)
        kw = dict(num_labels=len(self.labels), id2label=dict(enumerate(self.labels)),
                  label2id={l: i for i, l in enumerate(self.labels)})
        self.tok = AutoTokenizer.from_pretrained(self.cfg["name"])
        if self.pretrained:
            self.model = AutoModelForSequenceClassification.from_pretrained(self.cfg["name"], **kw)
        else:
            self.model = AutoModelForSequenceClassification.from_config(AutoConfig.from_pretrained(self.cfg["name"], **kw))
        self.model.to(DEVICE)

    def _encode(self, texts):
        return self.tok([normalize(t) for t in texts], padding=True, truncation=True,
                        max_length=self.cfg["max_length"], return_tensors="pt").to(DEVICE)

    def fit(self, train, val, lr, seed, log):
        cfg = self.cfg
        self._build(seed)
        texts, y = list(train["text"]), torch.tensor(train["label"].values)
        steps = cfg["epochs"] * int(np.ceil(len(texts) / cfg["batch_size"]))
        no_decay = ["bias", "LayerNorm.weight", "layer_norm.weight"]
        params = [{"params": [p for n, p in self.model.named_parameters() if not any(k in n for k in no_decay)],
                   "weight_decay": cfg["weight_decay"]},
                  {"params": [p for n, p in self.model.named_parameters() if any(k in n for k in no_decay)],
                   "weight_decay": 0.0}]
        opt = torch.optim.AdamW(params, lr=lr)
        sched = get_linear_schedule_with_warmup(opt, int(cfg["warmup_ratio"] * steps), steps)
        use_amp = DEVICE.type == "cuda"
        scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
        rng = np.random.RandomState(seed)
        best = (-1, None, 0)
        for epoch in range(1, cfg["epochs"] + 1):
            self.model.train()
            t0, total = time.time(), 0.0
            for b in _batches(len(texts), cfg["batch_size"], True, rng):
                x = self._encode([texts[i] for i in b])
                with torch.autocast(device_type=DEVICE.type, dtype=torch.float16, enabled=use_amp):
                    logits = self.model(**x).logits
                loss = nn.functional.cross_entropy(logits.float(), y[b].to(DEVICE))
                opt.zero_grad()
                scaler.scale(loss).backward()
                scaler.unscale_(opt)
                nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
                scaler.step(opt)
                scaler.update()
                sched.step()
                total += loss.item() * len(b)
            f1 = f1_score(val["label"], self.predict_proba(val["text"])[0].argmax(1), average="macro")
            log(epoch=epoch, train_loss=total / len(texts), val_macro_f1=f1, seconds=time.time() - t0)
            if f1 > best[0]:
                best = (f1, {k: v.detach().cpu().clone() for k, v in self.model.state_dict().items()}, epoch)
        self.model.load_state_dict(best[1])
        return {"val_macro_f1": best[0], "best_epoch": best[2]}

    @torch.no_grad()
    def predict_proba(self, texts, batch_size=128):
        self.model.eval()
        texts = list(texts)
        out = []
        _sync()
        t0 = time.perf_counter()
        for b in _batches(len(texts), batch_size, False):
            with torch.autocast(device_type=DEVICE.type, dtype=torch.float16, enabled=DEVICE.type == "cuda"):
                logits = self.model(**self._encode([texts[i] for i in b])).logits
            out.append(torch.softmax(logits.float(), -1).cpu())
        _sync()
        return torch.cat(out).numpy(), (time.perf_counter() - t0) * 1000 / len(texts)

    def save(self, path):
        self.model.save_pretrained(path)
        self.tok.save_pretrained(path)
