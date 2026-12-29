"""Later clauses are attached in two ways in the treebank (Appendix D of the paper): inside Sc, or as a daughter of S.
This script counts both forms, converts gold trees and cross-validation outputs to one form, and scores both versions.

Conversion, applied to gold trees and outputs alike: a later clause (SL, SL-CC, STH, STH-CC) that follows Sc under S is moved into Sc;
where S holds SR and a later clause without Sc, the two are placed under a new Sc. Nothing else changes. With the option --under-s, the
opposite form is used: every later clause becomes a daughter of S, beside Sc.
Scores: labels up to the first hyphen, no empty categories (F1 and exact match: mean over the five folds; linked clauses and the label Sc: pooled).
Usage: python clause_attachment.py [--under-s]        (less than two minutes, standard library only)
"""
import csv, json, sys
from pathlib import Path
from statistics import mean

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))
import score as S

LATER = {"SL", "SL-CC", "STH", "STH-CC"}
LINKED = LATER | {"Sc", "SR", "SR-CC"}


def nodes(n):
    yield n
    for k in n[1]:
        yield from nodes(k)


def one_form(n):
    label, kids, word = n
    if word is not None:
        return n
    kids = [one_form(k) for k in kids]
    if label == "S":
        out = []
        for i, k in enumerate(kids):
            later_follows = any(x[0] in LATER for x in kids[i + 1:])
            if out and out[-1][0] == "Sc" and (k[0] in LATER or (k[0] == "COMMA" and later_follows)):
                out[-1] = ["Sc", out[-1][1] + [k], None]
            elif k[0] in ("SR", "SR-CC") and later_follows:
                out.append(["Sc", [k], None])
            else:
                out.append(k)
        kids = out
    return [label, kids, None]


def under_s_form(n):
    label, kids, word = n
    if word is not None:
        return n
    kids = [under_s_form(k) for k in kids]
    if label == "S":
        out = []
        for i, k in enumerate(kids):
            first = next((j for j, x in enumerate(k[1]) if x[0] in LATER), None) if k[0] == "Sc" else None
            if first is not None:
                out += [["Sc", k[1][:first], None]] + k[1][first:]
            elif k[0] in ("SR", "SR-CC") and any(x[0] in LATER for x in kids[i + 1:]):
                out.append(["Sc", [k], None])
            else:
                out.append(k)
        kids = out
    return [label, kids, None]


def f1(rows):
    g, p, m = (sum(r[j] for r in rows) for j in range(3))
    return 200 * m / (g + p) if g + p else 0.0


if __name__ == "__main__":
    convert = under_s_form if "--under-s" in sys.argv else one_form
    gold = {int(r["dataset_id"]): S.read_gold(r["parse_tree"]) for r in csv.DictReader(open(ROOT / "data" / "treebank.csv", encoding="utf-8", newline=""))}
    folds = json.load(open(ROOT / "data" / "cv_folds.json", encoding="utf-8"))["folds"]
    has = lambda t, top, test: any(n[0] == top and test([k[0] for k in n[1]]) for n in nodes(t))
    inside = {i for i, t in gold.items() if has(t, "Sc", lambda c: LATER & set(c))}
    under_s = {i for i, t in gold.items() if has(t, "S", lambda c: LATER & set(c))}
    no_sc = {i for i in under_s if has(gold[i], "S", lambda c: LATER & set(c) and "Sc" not in c)}
    print(f"later clause inside Sc: {len(inside)} sentences; daughter of S: {len(under_s)}, of which {len(no_sc)} without Sc; both: {len(inside & under_s)}")
    conv = {i: convert(t) for i, t in gold.items()}
    left = sum(has(t, "S", lambda c: LATER & set(c)) for t in conv.values())
    print(f"after conversion: {sum(has(t, 'Sc', lambda c: LATER & set(c)) for t in conv.values())} inside Sc, {left} under S")
    for system in ("glot500", "charlstm", "pcfg"):
        res = {}
        for form in ("as annotated", "one form"):
            per_fold, linked, sc = [], [], [0, 0, 0]
            for k, fold in enumerate(folds):
                train = fold["train"] + (fold["validation"] if system == "pcfg" else [])
                inventory = set().union(*(S.labels(gold[i]) for i in train)); rows = []
                for line in open(ROOT / "outputs" / "cross_validation" / f"{system}_fold{k}.jsonl", encoding="utf-8"):
                    r = json.loads(line); i = int(r["id"]); g, p = gold[i], S.parse(r["prediction"])
                    if p is not None and (S.words(p) != S.words(g) or not S.labels(p) <= inventory):
                        p = None
                    if form == "one form":
                        g, p = conv[i], convert(p) if p is not None else None
                    a, b = S.brackets(g, True, False), S.brackets(p, True, False) if p is not None else {}
                    row = (sum(a.values()), sum(b.values()), sum(min(v, b.get(x, 0)) for x, v in a.items()), int(p is not None and dict(a) == dict(b)))
                    rows.append(row)
                    if S.labels(gold[i]) & LINKED:
                        linked.append(row)
                    a, b = S.brackets(g, False, False), S.brackets(p, False, False) if p is not None else {}
                    a, b = {x: v for x, v in a.items() if x[0] == "Sc"}, {x: v for x, v in b.items() if x[0] == "Sc"}
                    sc = [sc[0] + sum(a.values()), sc[1] + sum(b.values()), sc[2] + sum(min(v, b.get(x, 0)) for x, v in a.items())]
                per_fold.append((f1(rows), 100 * sum(r[3] for r in rows) / len(rows)))
            res[form] = (mean(x[0] for x in per_fold), mean(x[1] for x in per_fold), f1(linked), 100 * sum(r[3] for r in linked) / len(linked), 200 * sc[2] / (sc[0] + sc[1]))
        for form, (a, b, c, d, e) in res.items():
            print(f"{system:9} {form:13} F1 {a:.2f}  exact match {b:.1f}%  | {len(linked)} sentences with linked clauses: F1 {c:.2f}  exact match {d:.1f}%  | label Sc: F1 {e:.1f}")
