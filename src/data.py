"""Tải dataset dair-ai/emotion, lưu cache CSV và các hàm chia/lấy mẫu dữ liệu."""
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SPLITS = ["train", "validation", "test"]


def load_splits(cfg):
    """Trả về dict {split: DataFrame(text, label)} theo split chính thức của dataset."""
    cache = ROOT / cfg["data"]["cache_dir"]
    files = {s: cache / f"{s}.csv" for s in SPLITS}
    if not all(f.exists() for f in files.values()):
        from datasets import load_dataset
        ds = load_dataset(cfg["data"]["name"], cfg["data"]["config"])
        cache.mkdir(parents=True, exist_ok=True)
        for s in SPLITS:
            ds[s].to_pandas()[["text", "label"]].to_csv(files[s], index=False)
    return {s: pd.read_csv(files[s], keep_default_na=False) for s in SPLITS}


def stratified_fraction(df, frac, seed):
    """Lấy mẫu con phân tầng theo nhãn, giữ tỉ lệ lớp như tập train gốc."""
    if frac >= 1.0:
        return df.reset_index(drop=True)
    parts = [g.sample(n=max(1, round(len(g) * frac)), random_state=seed)
             for _, g in df.groupby("label")]
    return pd.concat(parts).sample(frac=1.0, random_state=seed).reset_index(drop=True)


def describe(splits, labels):
    """Bảng số lượng mẫu theo nhãn và split."""
    rows = []
    for s, df in splits.items():
        counts = df["label"].value_counts()
        row = {"split": s, "n": len(df)}
        row.update({labels[i]: int(counts.get(i, 0)) for i in range(len(labels))})
        rows.append(row)
    return pd.DataFrame(rows)
