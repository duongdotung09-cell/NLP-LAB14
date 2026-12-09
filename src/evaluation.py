"""Metric + chạy toàn bộ thí nghiệm (E1, E2, E3, ablation) và sinh bảng/hình kết quả.

Cách dùng:  python src/evaluation.py --config configs/config.yaml
Mọi lựa chọn (C, class_weight, learning rate, epoch) đều dựa trên validation; test chỉ dùng để báo cáo.
"""
import argparse
import json
import shutil
import sys
import time
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml
from scipy.stats import chi2
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_recall_fscore_support

sys.path.insert(0, str(Path(__file__).resolve().parent))
from baseline import majority_baseline, predict_timed, select_logreg, tfidf_logreg  # noqa: E402
from data import ROOT, describe, load_splits, stratified_fraction  # noqa: E402
from model import DEVICE, BiLSTMRunner, TransformerRunner, encode_sentences  # noqa: E402
from preprocessing import has_negation, length_bucket, tokenize  # noqa: E402


# ---------------- metrics ----------------

def compute_metrics(y_true, y_pred, n_labels):
    p, r, f, _ = precision_recall_fscore_support(y_true, y_pred, average="macro", zero_division=0)
    per_class = f1_score(y_true, y_pred, average=None, labels=list(range(n_labels)), zero_division=0)
    return {"accuracy": accuracy_score(y_true, y_pred), "macro_precision": p, "macro_recall": r,
            "macro_f1": f, "weighted_f1": f1_score(y_true, y_pred, average="weighted"),
            "per_class_f1": [float(x) for x in per_class]}


def mcnemar(y, pred_a, pred_b):
    """McNemar có hiệu chỉnh liên tục giữa 2 hệ thống trên cùng tập test."""
    a_ok, b_ok = pred_a == y, pred_b == y
    b, c = int((a_ok & ~b_ok).sum()), int((~a_ok & b_ok).sum())
    stat = (abs(b - c) - 1) ** 2 / (b + c) if b + c else 0.0
    return {"only_A_correct": b, "only_B_correct": c, "chi2": stat, "p_value": float(chi2.sf(stat, 1))}


def plot_confusion(y, pred, labels, title, path):
    cm = confusion_matrix(y, pred, labels=list(range(len(labels))), normalize="true")
    fig, ax = plt.subplots(figsize=(5.5, 4.8))
    ax.imshow(cm, cmap="Blues", vmin=0, vmax=1)
    for i in range(len(labels)):
        for j in range(len(labels)):
            ax.text(j, i, f"{cm[i, j]:.2f}", ha="center", va="center", fontsize=8,
                    color="white" if cm[i, j] > 0.5 else "black")
    ax.set_xticks(range(len(labels)), labels, rotation=45, ha="right")
    ax.set_yticks(range(len(labels)), labels)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Gold")
    ax.set_title(title)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


# ---------------- run cache ----------------

class Runs:
    """Lưu kết quả từng run (json + xác suất trên test) để chạy lại không phải huấn luyện lại."""

    def __init__(self, out, labels, test_y):
        self.dir = out / "artifacts" / "runs"
        self.dir.mkdir(parents=True, exist_ok=True)
        self.labels, self.test_y = labels, test_y

    def get(self, run_id, fn):
        meta_f, prob_f = self.dir / f"{run_id}.json", self.dir / f"{run_id}.npy"
        if meta_f.exists() and prob_f.exists():
            return json.loads(meta_f.read_text()), np.load(prob_f)
        print(f"[run] {run_id}", flush=True)
        t0 = time.time()
        history = []
        meta, probs, latency = fn(lambda **kw: (history.append(kw), print(f"   {kw}", flush=True)))
        meta.update(compute_metrics(self.test_y, probs.argmax(1), len(self.labels)))
        meta.update({"run_id": run_id, "latency_ms_per_sample": latency, "train_seconds": time.time() - t0,
                     "history": history})
        meta_f.write_text(json.dumps(meta, indent=1, default=str))
        np.save(prob_f, probs)
        print(f"   -> val_macro_f1={meta.get('val_macro_f1', float('nan')):.4f} "
              f"test_macro_f1={meta['macro_f1']:.4f} acc={meta['accuracy']:.4f}", flush=True)
        return meta, probs


def row(meta, **extra):
    keys = ["val_macro_f1", "accuracy", "macro_precision", "macro_recall", "macro_f1", "weighted_f1",
            "latency_ms_per_sample", "train_seconds"]
    return {**extra, **{k: meta.get(k) for k in keys}}


def summarize(df, group):
    agg = df.groupby(group, sort=False).agg(
        n_runs=("macro_f1", "size"), val_macro_f1=("val_macro_f1", "mean"),
        accuracy=("accuracy", "mean"), accuracy_std=("accuracy", "std"),
        macro_f1=("macro_f1", "mean"), macro_f1_std=("macro_f1", "std"),
        macro_precision=("macro_precision", "mean"), macro_recall=("macro_recall", "mean"),
        latency_ms_per_sample=("latency_ms_per_sample", "mean"))
    return agg.reset_index()


# ---------------- main pipeline ----------------

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=str(ROOT / "configs" / "config.yaml"))
    ap.add_argument("--out", default=str(ROOT), help="thư mục gốc để ghi experiments/, results/, artifacts/")
    ap.add_argument("--smoke", action="store_true", help="chạy thử nhanh trên dữ liệu rất nhỏ")
    args = ap.parse_args()
    cfg = yaml.safe_load(open(args.config, encoding="utf-8"))
    out = Path(args.out)
    labels = cfg["data"]["labels"]
    L = len(labels)

    splits = load_splits(cfg)
    if args.smoke:
        splits = {s: stratified_fraction(df, f, 0) for (s, df), f in zip(splits.items(), [0.03, 0.1, 0.1])}
        cfg["seeds"] = [1, 2]
        cfg["logreg"].update(C_grid=[1.0, 10.0], class_weight_grid=[None])
        cfg["bilstm"]["epochs"] = 2
        cfg["transformer"].update(epochs=1, lr_grid=[5e-5, 1e-4])
        cfg["exp03"]["fractions"] = [0.5, 1.0]
    train, val, test = splits["train"], splits["validation"], splits["test"]
    y_test = test["label"].values

    exp_dir, tab_dir, fig_dir = out / "experiments", out / "results" / "tables", out / "results" / "figures"
    for d in (exp_dir, tab_dir, fig_dir, out / "artifacts"):
        d.mkdir(parents=True, exist_ok=True)
    describe(splits, labels).to_csv(tab_dir / "dataset_stats.csv", index=False)
    print(describe(splits, labels).to_string(index=False))
    print("device:", DEVICE)
    runs = Runs(out, labels, y_test)
    seeds, tcfg = cfg["seeds"], cfg["transformer"]

    # ===== E1: representation (classifier cố định = Logistic Regression) =====
    def logreg_run(name, rep_key):
        def fn(log):
            res = tfidf_logreg(train, val, cfg[rep_key], cfg["logreg"], cfg["seed"])
            if rep_key == "tfidf_word":
                joblib.dump(res["model"], out / "artifacts" / "baseline_tfidf_lr.joblib")
            probs, lat = predict_timed(res["model"], test["text"])
            return {k: res[k] for k in ("val_macro_f1", "C", "class_weight")} | {"grid": res["grid"]}, probs, lat
        return runs.get(name, fn)

    def majority_fn(log):
        t0 = time.perf_counter()
        probs = majority_baseline(train, test)
        val_pred = np.full(len(val), train["label"].mode()[0])
        return ({"val_macro_f1": f1_score(val["label"], val_pred, average="macro")}, probs,
                (time.perf_counter() - t0) * 1000 / len(test))

    def minilm_fn(log):
        ecfg = cfg["sentence_embedding"]
        Xtr, _ = encode_sentences(train["text"], ecfg)
        Xva, _ = encode_sentences(val["text"], ecfg)
        Xte, enc_lat = encode_sentences(test["text"], ecfg)
        res = select_logreg(Xtr, train["label"], Xva, val["label"], cfg["logreg"], cfg["seed"])
        probs, lat = predict_timed(res["model"], Xte)
        return {k: res[k] for k in ("val_macro_f1", "C", "class_weight")} | {"grid": res["grid"]}, probs, enc_lat + lat

    e1 = {"majority": runs.get("majority", majority_fn),
          "tfidf_word": logreg_run("tfidf_word_lr", "tfidf_word"),
          "tfidf_char": logreg_run("tfidf_char_lr", "tfidf_char"),
          "minilm": runs.get("minilm_lr", minilm_fn)}
    names = {"majority": "Majority class", "tfidf_word": "TF-IDF word 1-2gram + LR",
             "tfidf_char": "TF-IDF char 2-5gram + LR", "minilm": "MiniLM sentence embedding (frozen) + LR"}
    exp01 = pd.DataFrame([row(m, representation=names[k], C=m.get("C"), class_weight=m.get("class_weight"))
                          for k, (m, _) in e1.items()])
    exp01.to_csv(exp_dir / "exp01.csv", index=False)
    pd.DataFrame([{"representation": names[k.replace("_lr", "")] if k != "minilm_lr" else names["minilm"], **g}
                  for k in ("tfidf_word_lr", "tfidf_char_lr", "minilm_lr")
                  for g in json.loads((runs.dir / f"{k}.json").read_text()).get("grid", [])]
                 ).to_csv(tab_dir / "tuning_logreg.csv", index=False)

    # ===== Chọn learning rate cho Transformer trên validation =====
    def tf_run(lr, seed, frac=1.0, pretrained=True, save_to=None):
        tag = "pre" if pretrained else "scratch"
        rid = f"distilbert_{tag}_lr{lr:g}_s{seed}_f{frac:g}"

        def fn(log):
            tr = stratified_fraction(train, frac, seed)
            r = TransformerRunner(tcfg, labels, pretrained)
            meta = r.fit(tr, val, lr, seed, log)
            meta.update(lr=lr, seed=seed, fraction=frac, n_train=len(tr), pretrained=pretrained)
            probs, lat = r.predict_proba(test["text"])
            if save_to:
                r.save(save_to)
            return meta, probs, lat
        return runs.get(rid, fn)

    # model chính = DistilBERT pretrained, seed main_seed, lr tốt nhất trên validation -> lưu để demo
    assert tcfg["tuning_seed"] == cfg["evaluation"]["main_seed"]
    main_dir = out / "artifacts" / "main_model"
    tuning_tf = []
    best_lr = {}
    for pretrained in (True, False):
        for lr in tcfg["lr_grid"]:
            cand = out / "artifacts" / f"candidate_lr{lr:g}" if pretrained and not main_dir.exists() else None
            m, _ = tf_run(lr, tcfg["tuning_seed"], pretrained=pretrained, save_to=cand)
            tuning_tf.append({"model": "DistilBERT " + ("pretrained" if pretrained else "scratch"), "lr": lr,
                              "seed": tcfg["tuning_seed"], "best_epoch": m["best_epoch"],
                              "val_macro_f1": m["val_macro_f1"]})
        cand = [t for t in tuning_tf if t["model"].endswith("pretrained" if pretrained else "scratch")]
        best_lr[pretrained] = max(cand, key=lambda t: t["val_macro_f1"])["lr"]
    if not main_dir.exists() and (out / "artifacts" / f"candidate_lr{best_lr[True]:g}").exists():
        (out / "artifacts" / f"candidate_lr{best_lr[True]:g}").rename(main_dir)
    for d in (out / "artifacts").glob("candidate_lr*"):
        shutil.rmtree(d)
    pd.DataFrame(tuning_tf).to_csv(tab_dir / "tuning_transformer.csv", index=False)
    print("learning rate chọn trên validation:", best_lr)

    # ===== E2: BiLSTM vs DistilBERT fine-tuning (3 seeds) =====
    e2_rows, e2_probs = [], {}
    for seed in seeds:
        def lstm_fn(log, seed=seed):
            r = BiLSTMRunner(cfg["bilstm"], L)
            meta = r.fit(train, val, seed, log)
            probs, lat = r.predict_proba(test["text"])
            return meta | {"seed": seed}, probs, lat
        m, p = runs.get(f"bilstm_s{seed}", lstm_fn)
        e2_rows.append(row(m, model="BiLSTM (random init)", seed=seed, best_epoch=m["best_epoch"]))
        m, p = tf_run(best_lr[True], seed)
        e2_rows.append(row(m, model="DistilBERT fine-tuned", seed=seed, lr=best_lr[True], best_epoch=m["best_epoch"]))
        e2_probs[seed] = p
    exp02 = pd.DataFrame(e2_rows)
    exp02.to_csv(exp_dir / "exp02.csv", index=False)

    # ===== Ablation: pretrained weights vs cùng kiến trúc khởi tạo ngẫu nhiên =====
    ab_rows = []
    for seed in seeds:
        m, _ = tf_run(best_lr[False], seed, pretrained=False)
        ab_rows.append(row(m, system="DistilBERT scratch (no pretrained weights)", seed=seed, lr=best_lr[False],
                           best_epoch=m["best_epoch"]))
    ablation = pd.DataFrame([r for r in e2_rows if r["model"] == "DistilBERT fine-tuned"]).rename(
        columns={"model": "system"}).assign(system="DistilBERT pretrained (full system)")
    ablation = pd.concat([ablation, pd.DataFrame(ab_rows)], ignore_index=True)
    ablation.to_csv(tab_dir / "ablation.csv", index=False)

    # ===== E3: kích thước dữ liệu huấn luyện =====
    e3_rows = []
    for frac in cfg["exp03"]["fractions"]:
        for seed in seeds:
            def lr_fn(log, frac=frac, seed=seed):
                tr = stratified_fraction(train, frac, seed)
                res = tfidf_logreg(tr, val, cfg["tfidf_word"], cfg["logreg"], cfg["seed"])
                probs, lat = predict_timed(res["model"], test["text"])
                return {"val_macro_f1": res["val_macro_f1"], "C": res["C"], "class_weight": res["class_weight"],
                        "n_train": len(tr)}, probs, lat
            m, _ = runs.get(f"tfidf_word_lr_s{seed}_f{frac:g}", lr_fn)
            e3_rows.append(row(m, fraction=frac, n_train=m["n_train"], system="TF-IDF word + LR", seed=seed))
            m, _ = tf_run(best_lr[True], seed, frac=frac)
            e3_rows.append(row(m, fraction=frac, n_train=m["n_train"], system="DistilBERT fine-tuned", seed=seed))
    exp03 = pd.DataFrame(e3_rows)
    exp03.to_csv(exp_dir / "exp03.csv", index=False)

    # ===== Bảng kết quả chính =====
    main_seed = cfg["evaluation"]["main_seed"]
    single = exp01.rename(columns={"representation": "system"}).assign(n_runs=1)
    multi = summarize(pd.concat([exp02.rename(columns={"model": "system"}),
                                 pd.DataFrame(ab_rows)], ignore_index=True), "system")
    final = pd.concat([single, multi], ignore_index=True)
    final["device_inference"] = ["cpu"] * 3 + [str(DEVICE)] * (len(final) - 3)
    final["note"] = ["single deterministic run"] * len(single) + [f"mean over seeds {seeds}"] * len(multi)
    cols = ["system", "n_runs", "val_macro_f1", "accuracy", "accuracy_std", "macro_precision", "macro_recall",
            "macro_f1", "macro_f1_std", "latency_ms_per_sample", "device_inference", "note"]
    final = final[cols]
    final.to_csv(out / "results" / "final_results.csv", index=False)
    print("\n=== FINAL RESULTS (test) ===")
    print(final.drop(columns=["note"]).round(4).to_string(index=False))

    # ===== Phân tích: baseline (TF-IDF word + LR) vs main (DistilBERT, seed cố định) =====
    base_p, main_p = e1["tfidf_word"][1], e2_probs[main_seed]
    base_pred, main_pred = base_p.argmax(1), main_p.argmax(1)
    pd.DataFrame({"label": labels,
                  "support": np.bincount(y_test, minlength=L),
                  "f1_baseline": compute_metrics(y_test, base_pred, L)["per_class_f1"],
                  "f1_main": compute_metrics(y_test, main_pred, L)["per_class_f1"]}
                 ).to_csv(tab_dir / "per_class_f1.csv", index=False)
    pd.DataFrame([{"A": "TF-IDF word + LR", "B": f"DistilBERT fine-tuned (seed {main_seed})",
                   **mcnemar(y_test, base_pred, main_pred)}]).to_csv(tab_dir / "significance_mcnemar.csv", index=False)

    preds = pd.DataFrame({"text": test["text"], "gold": [labels[i] for i in y_test],
                          "baseline_pred": [labels[i] for i in base_pred], "baseline_conf": base_p.max(1),
                          "main_pred": [labels[i] for i in main_pred], "main_conf": main_p.max(1),
                          "n_words": [len(tokenize(t)) for t in test["text"]],
                          "negation": [has_negation(t) for t in test["text"]],
                          "length_bucket": [length_bucket(t) for t in test["text"]]})
    preds.to_csv(tab_dir / "test_predictions.csv", index_label="test_idx")

    slices = []
    for name, mask in [("all", np.ones(len(test), bool)), ("with negation", preds["negation"].values),
                       ("without negation", ~preds["negation"].values)] + \
            [(f"length {b}", (preds["length_bucket"] == b).values)
             for b in ["short (<=10)", "medium (11-25)", "long (>25)"]]:
        if mask.sum() == 0:
            continue
        slices.append({"slice": name, "n": int(mask.sum()),
                       "acc_baseline": accuracy_score(y_test[mask], base_pred[mask]),
                       "acc_main": accuracy_score(y_test[mask], main_pred[mask]),
                       "macro_f1_baseline": f1_score(y_test[mask], base_pred[mask], average="macro"),
                       "macro_f1_main": f1_score(y_test[mask], main_pred[mask], average="macro")})
    pd.DataFrame(slices).to_csv(tab_dir / "slice_analysis.csv", index=False)

    error_pairs = pd.crosstab(preds["gold"], preds["main_pred"])
    error_pairs.to_csv(tab_dir / "confusion_counts_main.csv")

    # ===== Hình =====
    plot_confusion(y_test, base_pred, labels, "TF-IDF word + LR (baseline)", fig_dir / "confusion_baseline.png")
    plot_confusion(y_test, main_pred, labels, f"DistilBERT fine-tuned (seed {main_seed})", fig_dir / "confusion_main.png")

    fig, ax = plt.subplots(figsize=(7, 3.6))
    pcf = pd.read_csv(tab_dir / "per_class_f1.csv")
    x = np.arange(L)
    ax.bar(x - 0.2, pcf["f1_baseline"], 0.4, label="TF-IDF + LR")
    ax.bar(x + 0.2, pcf["f1_main"], 0.4, label="DistilBERT")
    ax.set_xticks(x, [f"{l}\n(n={s})" for l, s in zip(labels, pcf["support"])])
    ax.set_ylabel("Test F1")
    ax.set_ylim(0, 1)
    ax.legend()
    ax.set_title("Per-class F1")
    fig.tight_layout()
    fig.savefig(fig_dir / "per_class_f1.png", dpi=150)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(7, 3.6))
    ax.barh(final["system"][::-1], final["macro_f1"][::-1], xerr=final["macro_f1_std"].fillna(0)[::-1], color="#4C72B0")
    ax.set_xlabel("Test macro-F1 (error bar = std over seeds)")
    ax.set_xlim(0, 1)
    fig.tight_layout()
    fig.savefig(fig_dir / "main_results.png", dpi=150)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(6, 3.8))
    s3 = exp03.groupby(["system", "n_train"])["macro_f1"].agg(["mean", "std"]).reset_index()
    for sys_name, g in s3.groupby("system"):
        ax.errorbar(g["n_train"], g["mean"], yerr=g["std"].fillna(0), marker="o", capsize=3, label=sys_name)
    ax.set_xscale("log")
    ax.set_xlabel("Training examples (log scale)")
    ax.set_ylabel("Test macro-F1")
    ax.set_title("E3: training data size")
    ax.legend()
    fig.tight_layout()
    fig.savefig(fig_dir / "exp03_data_size.png", dpi=150)
    plt.close(fig)

    # train log tất cả các run neural
    logs = []
    for f in sorted(runs.dir.glob("*.json")):
        meta = json.loads(f.read_text())
        logs += [{"run_id": meta["run_id"], **h} for h in meta.get("history", [])]
    pd.DataFrame(logs).to_csv(tab_dir / "train_log.csv", index=False)
    print("\nDone. Outputs in", out)


if __name__ == "__main__":
    main()
