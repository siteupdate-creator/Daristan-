"""Corpus statistics of the paper, computed from data/treebank.csv.

Definitions. A token is a tag with its word; a tag over several words (a compound verb) is one token. Punctuation
tokens carry one of the tags SENT, COMMA, PUNC, SYM, OPBR, CLBR; all other tokens are words. An empty category is a
maximal subtree without a word, such as (NP-EMP (EMP )). A tree is licensed if each of its productions, down to the
tags, is a rule of grammar/cfg_rules_442.txt. Two entries are copies if their trees hold the same words, compared on
letters and digits only.

Usage: python corpus_statistics.py            Standard library only.
"""
import csv, re, sys
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import score as S

ROOT = HERE.parent
PUNCT = {"SENT", "COMMA", "PUNC", "SYM", "OPBR", "CLBR"}
LISTED = set("""NN NN-PL NN-PL-TA NN-PX NN-PRPB NN-TA NN-DE NN-DE-PX NN-DE-PL NN-DE-PRPB NN-DE-PLPB NN-DE-TA NN-DE-VBE NN-INDE
NN-INDE-PRPB NN-INDE-VBE NN-VBE NNS NNP NNP-PRPB NNP-TA NNP-VBE PRPS PRPS-PRPB PRPS-VBE PRPR PRPR-PRPB PRPR-PX PRPR-VBE PRPT
PRPT-PRPB PRPB-VBE PRPT-VBE PRPD PRPD-PRPB PRPM PRPM-PRPB PRPM-PX PRPM-VBE PRPP PRPP-PRPB JJ JJ-PRPB JJ-VBE JJD JJR JJR-PRPB JJS
JJS-PRPB VBT VBT-PRPB VBI VBI-PRPB VBE VBE-PRPB VBIM VBIM-PRPB INF INF-PRPB INF-TA AUXV RB RB-PRPB RBR RBR-PRPB RBS RBS-PRPB IN PP
CC UH ADVBL ABR NUM CNUM FW PUNC SENT SYM COMMA""".split())
BASES = {t.split("-")[0] for t in LISTED} | {"PRPB"}
FEATURES = {"TA", "PX", "DE", "INDE", "PL", "VBE", "PRPB", "PLPB"}
assert len(LISTED) == 80


def tag_class(t):
    """Class of a tag string that occurs in the trees."""
    if t in LISTED:
        return "listed"
    parts = t.split("-")
    if parts[0] in BASES and all(p in FEATURES for p in parts[1:]):
        return "combination of a listed base tag with listed features"
    if parts[0] in BASES and all(p in FEATURES | {"PB"} for p in parts[1:]) and "PB" in parts[1:]:
        return "bound pronoun written -PB instead of -PRPB"
    if len(parts) == 1:
        return "tag outside the list"
    return "irregular string"


def tokens(n, out):
    if n[2] is not None:
        out.append((n[2], n[0]))
    for k in n[1]:
        tokens(k, out)
    return out


def empties(n):
    if S.is_empty(n):
        return [n]
    return [e for k in n[1] for e in empties(k)]


def node_labels(n, out):
    if n[2] is None:
        out[n[0]] += 1
    for k in n[1]:
        node_labels(k, out)
    return out


def productions(n, out):
    if n[2] is None and n[1]:
        out.append((n[0], " ".join(k[0] for k in n[1])))
        for k in n[1]:
            productions(k, out)
    return out


def describe(trees, grammar):
    toks = [tokens(t, []) for t in trees]
    flat = [x for s in toks for x in s]
    words = [(w, t) for w, t in flat if t not in PUNCT]
    tags = Counter(t for _, t in flat)
    classes = Counter(tag_class(t) for t in tags)
    class_tokens = Counter()
    for t, c in tags.items():
        class_tokens[tag_class(t)] += c
    emp = [e for t in trees for e in empties(t)]
    lab = Counter()
    for t in trees:
        node_labels(t, lab)
    key = lambda s: re.sub(r"[\W_]+", "", " ".join(w for w, t in s if t not in PUNCT))
    return {"entries": len(trees), "distinct word sequences": len({key(s) for s in toks}),
            "words": len(words), "tokens": len(flat), "punctuation tokens": len(flat) - len(words),
            "words per sentence": round(len(words) / len(trees), 1), "tokens per sentence": round(len(flat) / len(trees), 1),
            "word forms": len({w for w, _ in words}), "word-tag pairs": len(set(words)),
            "tag strings": len(tags), "tag classes (strings)": dict(classes), "tag classes (tokens)": dict(class_tokens),
            "empty categories": len(emp), "NP-EMP nodes": sum(e[0] == "NP-EMP" for e in emp),
            "phrase nodes": {k: lab[k] for k in ("VP", "NP", "NP-SUB", "PP")},
            "trees licensed by the grammar": sum(all(p in grammar for p in productions(t, [])) for t in trees),
            "tags": tags}


if __name__ == "__main__":
    rows = list(csv.DictReader(open(ROOT / "data" / "treebank.csv", encoding="utf-8", newline="")))
    grammar = set()
    for line in open(ROOT / "grammar" / "cfg_rules_442.txt", encoding="utf-8"):
        if "->" in line and not line.startswith("#"):
            a, b = line.split("->", 1); grammar.add((a.strip(), " ".join(b.split())))
    d = describe([S.read_gold(r["parse_tree"]) for r in rows], grammar)
    for k in d:
        if isinstance(d[k], (int, float)):
            print(f"{k:42}{d[k]:>10}")
    for k in ("VP", "NP", "NP-SUB", "PP"):
        print(f"{k + ' nodes':42}{d['phrase nodes'][k]:>10}")
    print("\nTag strings by class (strings / tokens):")
    for c in sorted(d["tag classes (strings)"]):
        print(f"  {c:56}{d['tag classes (strings)'][c]:>5} / {d['tag classes (tokens)'][c]}")
    print("\nTag strings that are not among the 80 listed tags:")
    for t, c in d["tags"].most_common():
        if t not in LISTED:
            print(f"  {t:20}{c:5}  {tag_class(t)}")
    print("\nListed tags that do not occur in the trees:", " ".join(sorted(LISTED - set(d["tags"]))))
