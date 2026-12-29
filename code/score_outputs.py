"""Scores one system output with the scorer of the paper.

Usage: python score_outputs.py ../outputs/test_split/glot500.jsonl                       fixed split
       python score_outputs.py ../outputs/seeds/glot500_seed1.jsonl                      another seed on the fixed split
       python score_outputs.py ../outputs/cross_validation/glot500_fold0.jsonl --fold 0  one cross-validation fold
       python score_outputs.py ../outputs/learning_curve/glot500_n300.jsonl --train-size 300

--fold K      gold trees and training labels of fold K instead of the fixed split. For a file whose name starts with
              "pcfg", the labels of the validation part count as seen as well, because the PCFG is read off both parts.
--train-size  the output comes from a model trained on the first N sentences of data/learning_curve_order.json.

An output is valid if it is one well-formed tree over exactly the input words, with labels seen in training.
Invalid outputs stay in the denominators. Standard = labels up to the first hyphen, no empty categories; full = complete
labels with empty categories.
"""
import csv, json, sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import score as S

DATA = HERE.parent / "data"
_gold = None


def gold_trees():
    global _gold
    if _gold is None:
        _gold = {int(r["dataset_id"]): r["parse_tree"] for r in csv.DictReader(open(DATA / "treebank.csv", encoding="utf-8", newline=""))}
    return _gold


def parts(fold=None, train_size=None, with_validation=False):
    """Ids whose labels define a valid output, and the ids that are scored."""
    if fold is not None:
        f = json.load(open(DATA / "cv_folds.json", encoding="utf-8"))["folds"][fold]
        return f["train"] + (f["validation"] if with_validation else []), f["test"]
    split = json.load(open(DATA / "fixed_split.json", encoding="utf-8"))
    if train_size:
        return json.load(open(DATA / "learning_curve_order.json", encoding="utf-8"))["order"][:train_size], split["test"]
    return split["train"], split["test"]


def records(path, fold=None, train_size=None):
    gold = gold_trees(); train, test = parts(fold, train_size, with_validation=Path(path).name.startswith("pcfg"))
    inventory = set()
    for i in train:
        inventory |= S.labels(S.read_gold(gold[i]))
    pred = {}
    for line in open(path, encoding="utf-8"):
        r = json.loads(line); pred[int(r["id"])] = r["prediction"]
    return [S.per_sentence(gold[i], pred.get(i), inventory) for i in test]


if __name__ == "__main__":
    args = sys.argv[1:]
    opt = lambda name, cast: cast(args[args.index(name) + 1]) if name in args else None
    if len(args) == 2 and args[1].startswith("fold"):            # earlier form: score_outputs.py file fold0
        args = [args[0], "--fold", args[1][4:]]
    s = S.summarize(records(args[0], opt("--fold", int), opt("--train-size", int)), boot=10000)
    lo, hi = s["coarse"]["F1_ci"]
    print(f"sentences {s['n']}, valid outputs {s['valid']}")
    print(f"standard: F1 {s['coarse']['F1']:.2f} (95% interval {lo:.1f}-{hi:.1f}), exact match {s['coarse']['exact_pct']:.1f}%")
    print(f"full    : F1 {s['full_emp']['F1']:.2f}, exact match {s['full_emp']['exact_pct']:.1f}%")
