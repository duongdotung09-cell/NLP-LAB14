"""Baseline: majority class và TF-IDF + Logistic Regression (chọn siêu tham số trên validation)."""
import itertools
import time

import numpy as np
from sklearn.dummy import DummyClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.pipeline import Pipeline

from preprocessing import normalize


def majority_baseline(train, test):
    clf = DummyClassifier(strategy="most_frequent").fit(train["text"], train["label"])
    probs = clf.predict_proba(test["text"])
    return probs


def make_tfidf(rep_cfg):
    return TfidfVectorizer(preprocessor=normalize, analyzer=rep_cfg["analyzer"],
                           ngram_range=tuple(rep_cfg["ngram_range"]), min_df=rep_cfg["min_df"],
                           sublinear_tf=rep_cfg["sublinear_tf"])


def select_logreg(Xtr, ytr, Xva, yva, lr_cfg, seed, make_features=None):
    """Grid search C x class_weight, chọn theo macro-F1 trên validation. Trả về model tốt nhất và toàn bộ grid."""
    grid, best = [], None
    for C, cw in itertools.product(lr_cfg["C_grid"], lr_cfg["class_weight_grid"]):
        clf = LogisticRegression(C=C, class_weight=cw, max_iter=lr_cfg["max_iter"], random_state=seed)
        model = Pipeline([("features", make_features()), ("clf", clf)]) if make_features else clf
        model.fit(Xtr, ytr)
        f1 = f1_score(yva, model.predict(Xva), average="macro")
        grid.append({"C": C, "class_weight": cw or "none", "val_macro_f1": f1})
        if best is None or f1 > best[0]:
            best = (f1, model, C, cw or "none")
    return {"model": best[1], "val_macro_f1": best[0], "C": best[2], "class_weight": best[3], "grid": grid}


def tfidf_logreg(train, val, rep_cfg, lr_cfg, seed):
    return select_logreg(train["text"], train["label"], val["text"], val["label"], lr_cfg, seed,
                         make_features=lambda: make_tfidf(rep_cfg))


def predict_timed(model, X):
    t0 = time.perf_counter()
    probs = model.predict_proba(X)
    return np.asarray(probs), (time.perf_counter() - t0) * 1000 / len(probs)
