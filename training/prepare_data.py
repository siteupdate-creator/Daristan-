"""Writes the training, validation and test files that the training scripts read.

Usage: python prepare_data.py

Output, under work/:
  split/{train,validation,test}.jsonl              the fixed split (data/fixed_split.json)
  fold{0..4}/{train,validation,test}.jsonl         the cross-validation folds (data/cv_folds.json)
  curve/n{300,600,1200,1800}/...                   nested subsets of the training sentences of the fixed split
                                                   (data/learning_curve_order.json); validation and test unchanged
Each line is {"id": ..., "tree": ...}. Standard library only.
"""
import csv, json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
tree = {int(r["dataset_id"]): r["parse_tree"] for r in csv.DictReader(open(ROOT / "data" / "treebank.csv", encoding="utf-8", newline=""))}
out = Path(__file__).resolve().parent / "work"


def write(ids, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for i in ids:
            f.write(json.dumps({"id": i, "tree": tree[i]}, ensure_ascii=False) + "\n")


split = json.load(open(ROOT / "data" / "fixed_split.json", encoding="utf-8"))
for part in ("train", "validation", "test"):
    write(split[part], out / "split" / f"{part}.jsonl")
for k, fold in enumerate(json.load(open(ROOT / "data" / "cv_folds.json", encoding="utf-8"))["folds"]):
    for part in ("train", "validation", "test"):
        write(fold[part], out / f"fold{k}" / f"{part}.jsonl")
order = json.load(open(ROOT / "data" / "learning_curve_order.json", encoding="utf-8"))["order"]
for n in (300, 600, 1200, 1800):
    write(order[:n], out / "curve" / f"n{n}" / "train.jsonl")
    for part in ("validation", "test"):
        write(split[part], out / "curve" / f"n{n}" / f"{part}.jsonl")
print(f"files written under {out}")
