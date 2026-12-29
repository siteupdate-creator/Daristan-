"""Standalone validator for treebank.csv (standard library only).

For every entry:
  - the tree parses as one bracketed tree with root S;
  - every tag has a word, and the empty categories EMP and PRPS-EMP have none;
  - tag labels consist of capital letters and hyphens;
  - no word contains an invisible directional mark, and no Kurdish word contains a Latin letter;
  - the tree ends with a final punctuation mark under SENT;
  - the sentence string equals the words of the tree (spacing aside);
  - every tag string is listed in tag_strings.csv (the file beside the treebank file);
  - the entry ids are positive integers, each used once;
  - the entries of a duplicate group hold the same words (letters and digits only), and entries with the same words
    are in one group.
Prints a summary and exits with status 1 while an entry fails a check.
Usage: python validate.py [treebank.csv]
"""
import csv, re, sys
from pathlib import Path

EMPTY = {"EMP", "PRPS-EMP"}
FINAL = ".؟!"
MARKS = "\u200e\u200f\u202a\u202b\u202c\u202d\u202e\u2066\u2067\u2068\u2069\ufeff"


def parse(s):
    toks = re.findall(r"\(|\)|[^\s()]+", s); pos = 0

    def node():
        nonlocal pos
        if toks[pos] != "(":
            raise ValueError("expected (")
        pos += 1; label = toks[pos]; pos += 1
        kids, word = [], None
        while toks[pos] != ")":
            if toks[pos] == "(":
                kids.append(node())
            else:
                if kids:
                    raise ValueError("word next to a child node under " + label)
                word = toks[pos] if word is None else word + " " + toks[pos]; pos += 1
        pos += 1
        return [label, kids, word]
    t = node()
    if pos != len(toks):
        raise ValueError("text after the root")
    return t


def leaves(n, out):
    if not n[1]:
        out.append(n)
    for k in n[1]:
        leaves(k, out)
    return out


def detok(words):
    s = " ".join(words).replace("-LRB-", "(").replace("-RRB-", ")")
    s = re.sub(r"\s+([،.؟!:؛)»\]])", r"\1", s)
    return re.sub(r"([(«\[])\s+", r"\1", s)


squash = lambda s: re.sub(r"\s+", "", s)
path = Path(sys.argv[1] if len(sys.argv) > 1 else Path(__file__).resolve().parent.parent / "data" / "treebank.csv")
rows = list(csv.DictReader(open(path, encoding="utf-8", newline="")))
bad = {}
tag_file, known_tags = path.with_name("tag_strings.csv"), None
if tag_file.exists():
    known_tags = {r["tag_string"] for r in csv.DictReader(open(tag_file, encoding="utf-8-sig", newline=""))}
keys = {}
for r in rows:
    i, p = r["dataset_id"], []
    try:
        t = parse(r["parse_tree"])
    except (ValueError, IndexError) as e:
        bad[i] = [f"does not parse: {e}"]; continue
    if t[0] != "S":
        p.append(f"root {t[0]}")
    lv = leaves(t, [])
    for label, _, word in lv:
        if label in EMPTY:
            if word is not None:
                p.append(f"empty category {label} with a word")
            continue
        if word is None:
            p.append(f"{label} without a word"); continue
        if not re.fullmatch(r"[A-Z][A-Z\-]*", label):
            p.append(f"malformed label {label}")
        elif known_tags is not None and label not in known_tags:
            p.append(f"tag {label} is not in tag_strings.csv")
        if any(c in word for c in MARKS):
            p.append(f"invisible directional mark in {word!r}")
        if any(re.search(r"[A-Za-z]", w) and re.search(r"[\u0600-\u06FF]", w) for w in word.split(" ")):
            p.append(f"Latin letter inside a Kurdish word: {word}")
    if not (lv[-1][0] == "SENT" and lv[-1][2] is not None and lv[-1][2] in FINAL):
        p.append("the tree does not end with a final punctuation mark under SENT")
    words = [w for label, _, w in lv if label not in EMPTY and w is not None]
    keys[i] = re.sub(r"[\W_]+", "", " ".join(words))
    if squash(r["sentence"]) != squash(detok(words)):
        p.append("the sentence string differs from the words of the tree")
    if p:
        bad[i] = p
ids = [r["dataset_id"] for r in rows]
if len(set(ids)) != len(ids) or not all(re.fullmatch(r"[1-9][0-9]*", i) for i in ids):
    bad["ids"] = ["the entry ids are not positive integers, each used once"]
if "duplicate_group" in rows[0]:
    group = {r["dataset_id"]: r["duplicate_group"] for r in rows if r["dataset_id"] in keys}
    by_key, by_group = {}, {}
    for i, k in keys.items():
        by_key.setdefault(k, set()).add(group[i])
        if group[i]:
            by_group.setdefault(group[i], set()).add(k)
    for k, gs in by_key.items():
        members = [i for i in keys if keys[i] == k]
        if len(members) > 1 and (len(gs) != 1 or "" in gs):
            bad.setdefault(members[0], []).append(f"entries {members} hold the same words but are not in one duplicate group")
    for g, ks in by_group.items():
        if len(ks) != 1:
            bad.setdefault("group " + g, []).append("the entries of the group do not hold the same words")
print(f"{len(rows)} entries checked; entries that fail a check: {len(bad)}")
for i, p in bad.items():
    print(" ", i, "; ".join(p))
sys.exit(1 if bad else 0)
