"""PCFG baseline.

A PCFG is read off the training trees only (maximum-likelihood rule probabilities, no smoothing). It
parses the gold POS sequence of each sentence with Viterbi decoding (NLTK ViterbiParser). Empty subtrees are
removed from the training trees and recorded on the label of their parent, so that the grammar predicts
dropped subjects; they are restored after parsing. Words are put back in order. Sentences without a parse
count as invalid output. The annotation CFG of the paper is not used.

Usage: python pcfg.py data_dir out_dir
"""
import json, re, sys, time
from pathlib import Path

from nltk import Nonterminal, ViterbiParser, induce_pcfg
from nltk.tree import Tree

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "code"))
from score import read_gold, per_sentence, summarize, report, labels

TOP = "TOP"


def sig(n):
    return n[0] + ("<" + ",".join(sig(k) for k in n[1]) + ">" if n[1] else "")


def parse_sig(s):
    pos = 0

    def node():
        nonlocal pos
        label = re.match(r"[^<>,]+", s[pos:]).group(0); pos += len(label); kids = []
        if pos < len(s) and s[pos] == "<":
            pos += 1
            while s[pos] != ">":
                kids.append(node())
                if s[pos] == ",":
                    pos += 1
            pos += 1
        return [label, kids, None]
    return node()


def is_empty(n):
    return n[2] is None and all(is_empty(k) for k in n[1])


def train_tree(n):
    if n[2] is not None:
        return Tree(n[0], [n[0]])
    kids, marks = [], []
    for i, k in enumerate(n[1]):
        if is_empty(k):
            marks.append(f"{i}={sig(k)}")
        else:
            kids.append(train_tree(k))
    return Tree(n[0] + ("@" + ";".join(marks) if marks else ""), kids)


def from_parse(t, words):
    it = iter(words)

    def walk(t):
        if len(t) == 1 and isinstance(t[0], str):
            return [t.label(), [], next(it)]
        kids = [walk(k) for k in t]
        label, _, marks = t.label().partition("@")
        if marks:
            for m in sorted(marks.split(";"), key=lambda x: int(x.split("=")[0])):
                i, s = m.split("=", 1)
                kids.insert(min(int(i), len(kids)), parse_sig(s))
        return [label, kids, None]
    n = walk(t)
    return n[1][0] if n[0] == TOP and len(n[1]) == 1 else n     # drop the synthetic root


def to_string(n):
    if n[2] is not None:
        return f"({n[0]} {n[2]})"
    if not n[1]:
        return f"({n[0]} )"
    return f"({n[0]} " + " ".join(to_string(k) for k in n[1]) + ")"


def load(path):
    return [json.loads(l) for l in open(path, encoding="utf-8") if l.strip()]


if __name__ == "__main__":
    data, out = Path(sys.argv[1]), Path(sys.argv[2])
    out.mkdir(parents=True, exist_ok=True)
    train = load(data / "train.jsonl")
    prods, inventory = [], set()
    for r in train:
        g = read_gold(r["tree"]); inventory |= labels(g)
        prods += Tree(TOP, [train_tree(g)]).productions()
    grammar = induce_pcfg(Nonterminal(TOP), prods)
    print(f"training trees {len(train)}; PCFG productions {len(grammar.productions())}")
    try:
        parser = ViterbiParser(grammar, max_time=None)      # no time limit (newer NLTK versions add one)
    except TypeError:
        parser = ViterbiParser(grammar)
    json.dump(sorted(inventory), open(out / "label_inventory.json", "w", encoding="utf-8"))
    with open(out / "pcfg_grammar.txt", "w", encoding="utf-8") as g:
        for p in sorted(grammar.productions(), key=lambda p: (str(p.lhs()), -p.prob())):
            g.write(f"{p}\n")
    results = {}
    for part in ("validation", "test"):
        rows = load(data / f"{part}.jsonl"); recs = []; t0 = time.time()
        with open(out / f"pcfg_{part}_predictions.jsonl", "w", encoding="utf-8") as f:
            for r in rows:
                g = read_gold(r["tree"])
                tags = [t for t in [n for n in _pt(g)]] if False else None
                seq, wds = [], []

                def collect(n):
                    if n[2] is not None:
                        seq.append(n[0]); wds.append(n[2])
                    for k in n[1]:
                        collect(k)
                collect(g)
                try:
                    tree = next(parser.parse(seq), None)
                except ValueError:
                    tree = None
                pred = to_string(from_parse(tree, wds)) if tree is not None else None
                rec = per_sentence(r["tree"], pred, inventory); recs.append(rec)
                f.write(json.dumps({"id": r["id"], "prediction": pred}, ensure_ascii=False) + "\n")
        s = summarize(recs); results[part] = s
        print(report(f"PCFG {part}", s) + f"\n  ({time.time() - t0:.0f}s)")
        json.dump(recs, open(out / f"pcfg_{part}_per_sentence.json", "w"), indent=0)
    json.dump(results, open(out / "pcfg_results.json", "w"), indent=1)


def _pt(n):
    return []
