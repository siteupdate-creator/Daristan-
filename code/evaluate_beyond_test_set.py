"""Two evaluations that do not rest on the 150 test sentences or on the treebank's own annotation (Appendix G of the paper).

A. Cross-validation scores on the 2,850 sentences outside the test split.
B. Cross-validation outputs on the 400 sentences of the agreement sample, scored against the treebank annotation,
   against the independent second annotation (made without the parser, the grammar, or the existing trees), and against
   the adjudicated trees. Of these sentences, 21 are test sentences of the split or copies of them; the last line of each
   system leaves them out.
Every output comes from the fold in which the sentence was a test sentence. Standard scores: labels up to the first hyphen,
no empty categories; intervals: 95% bootstrap over sentences.
Usage: python evaluate_beyond_test_set.py        (about two minutes)
"""
import csv, json, sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))
import score as S

gold = {int(r["dataset_id"]): r["parse_tree"]
        for r in csv.DictReader(open(ROOT / "data" / "treebank.csv", encoding="utf-8", newline=""))}
folds = json.load(open(ROOT / "data" / "cv_folds.json", encoding="utf-8"))["folds"]
test150 = set(json.load(open(ROOT / "data" / "fixed_split.json", encoding="utf-8"))["test"])
group = {int(r["dataset_id"]): r["duplicate_group"] for r in csv.DictReader(open(ROOT / "data" / "treebank.csv", encoding="utf-8", newline=""))}
test_groups = {group[i] for i in test150 if group[i]}
SYSTEMS = ("charlstm", "glot500", "seqlab", "pcfg")
pred, inventory = {s: {} for s in SYSTEMS}, {s: {} for s in SYSTEMS}
for k, fold in enumerate(folds):          # labels seen in training; the PCFG is read off the training and validation parts of a fold
    labels = set()
    for i in fold["train"]:
        labels |= S.labels(S.read_gold(gold[i]))
    labels_tv = set(labels)
    for i in fold["validation"]:
        labels_tv |= S.labels(S.read_gold(gold[i]))
    for i in fold["test"]:
        for s in SYSTEMS:
            inventory[s][i] = labels_tv if s == "pcfg" else labels
    for s in SYSTEMS:
        for line in open(ROOT / "outputs" / "cross_validation" / f"{s}_fold{k}.jsonl", encoding="utf-8"):
            r = json.loads(line); pred[s][int(r["id"])] = r["prediction"]


def row(name, gold_trees, ids, system):
    s = S.summarize([S.per_sentence(gold_trees[i], pred[system].get(i), inventory[system][i]) for i in ids])
    lo, hi = s["coarse"]["F1_ci"]
    print(f"  {name:34} {system:9} sentences {s['n']:4d}  F1 {s['coarse']['F1']:.2f} ({lo:.1f}-{hi:.1f})  exact match {s['coarse']['exact_pct']:.1f}%")


print("A. Cross-validation, sentences outside the test split")
rest = [i for fold in folds for i in fold["test"] if i not in test150]
for s in SYSTEMS:
    row("other 2,850 sentences", gold, rest, s)
second = {int(r["dataset_id"]): r["parse_tree"] for r in csv.DictReader(open(ROOT / "agreement" / "sample_second_annotator.csv", encoding="utf-8", newline=""))}
adjud = {int(r["dataset_id"]): r["parse_tree"] for r in csv.DictReader(open(ROOT / "agreement" / "sample_adjudicated.csv", encoding="utf-8", newline=""))}
ids = [i for i in sorted(set(second) & set(adjud)) if i in inventory["pcfg"] and S.read_gold(second[i]) is not None and S.read_gold(adjud[i]) is not None
       and S.words(S.read_gold(second[i])) == S.words(S.read_gold(gold[i])) == S.words(S.read_gold(adjud[i]))]
apart = [i for i in ids if i not in test150 and group[i] not in test_groups]          # without test sentences and their copies
print(f"\nB. Agreement sample ({len(ids)} sentences), cross-validation outputs")
for s in SYSTEMS:
    row("treebank annotation", gold, ids, s)
    row("second annotation, independent", second, ids, s)
    row("adjudicated trees", adjud, ids, s)
    row("second annotation, no test sent.", second, apart, s)
h = S.summarize([S.per_sentence(gold[i], S.to_string(S.read_gold(second[i])), None) for i in ids])
print(f"\n  the two annotations against each other: F1 {h['coarse']['F1']:.2f}")
