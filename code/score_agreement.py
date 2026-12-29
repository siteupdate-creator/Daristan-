"""Agreement on the 400-sentence double-annotated sample: every figure of the agreement table of the paper, with
95% bootstrap intervals over sentences (10,000 resamples, seed 42).

Inputs, in agreement/: sample_treebank_annotation.csv (TB), sample_second_annotator.csv (B, independent),
sample_adjudicated.csv (the adjudicated reference).

Conventions
* A token is a tag with its word. Empty categories are excluded from the token count and from POS agreement.
* A constituent is a node above the tags that spans at least one token; spans are measured over token positions,
  with complete labels. Labelled matching compares (label, start, end) as a multiset, unlabelled matching (start, end).
* Exact-tree agreement compares the complete trees, including tags and empty categories.
* Cohen's kappa is computed over aligned tokens with the observed marginals of the two annotations.
* A sentence whose two analyses do not have the same token sequence is left out of POS agreement only.
This measure differs from the parsing scores of code/score.py, which ignore punctuation.

Usage: python score_agreement.py            Standard library only.
"""
import csv, random, re
from collections import Counter
from pathlib import Path

AG = Path(__file__).resolve().parent.parent / "agreement"


# ----------------------------------------------------------------- tree utils
def _tokenize(s):
    return re.findall(r"\(|\)|[^\s()]+", s)


class Node(object):
    __slots__ = ("label", "children", "token")

    def __init__(self, label):
        self.label = label
        self.children = []
        self.token = None


def parse_tree(s):
    """Bracket parser tolerant of an unbalanced final bracket."""
    toks = _tokenize(s)
    stack, roots, i = [], [], 0
    while i < len(toks):
        t = toks[i]
        if t == "(":
            i += 1
            label = toks[i] if i < len(toks) and toks[i] not in "()" else ""
            if label:
                i += 1
            n = Node(label)
            if stack:
                stack[-1].children.append(n)
            else:
                roots.append(n)
            stack.append(n)
        elif t == ")":
            if stack:
                stack.pop()
            i += 1
        else:
            if stack:
                p = stack[-1]
                p.token = (p.token + " " + t) if p.token else t
            i += 1
    if len(roots) == 1:
        return roots[0]
    r = Node("TOP")
    r.children = roots
    return r


def preterminals(n, out=None):
    if out is None:
        out = []
    if not n.children:
        out.append(n)
    else:
        for c in n.children:
            preterminals(c, out)
    return out


def tokens_of(root):
    return [n for n in preterminals(root) if n.token]


def spans(root):
    """Labelled spans over token positions; empty categories are zero-width."""
    res, counter = [], [0]

    def rec(n):
        if not n.children:
            if n.token:
                s = counter[0]
                counter[0] += 1
                return (s, counter[0])
            return (counter[0], counter[0])
        start = end = None
        for c in n.children:
            a, b = rec(c)
            if start is None:
                start = a
            end = b
        if start is None:
            start = end = counter[0]
        if end > start:
            res.append((n.label, start, end))
        return (start, end)

    rec(root)
    return res


def signature(n):
    if not n.children:
        return (n.label, n.token or "")
    return (n.label, tuple(signature(c) for c in n.children))



# ------------------------------------------------------------------ scoring
def score(hyp, ref, ids):
    """Score `hyp` against `ref` over `ids`. Symmetric metrics are unaffected by
    the order; precision is measured on `hyp`, recall on `ref`."""
    n_tok = n_agree = 0
    lab_match = n_hyp = n_ref = unlab_match = 0
    exact = 0
    pairs = []
    skipped = []

    for i in ids:
        th, tr = parse_tree(hyp[i]), parse_tree(ref[i])
        ph, pr = tokens_of(th), tokens_of(tr)
        if [n.token for n in ph] == [n.token for n in pr]:
            for a, b in zip(ph, pr):
                n_tok += 1
                n_agree += (a.label == b.label)
                pairs.append((b.label, a.label))
        else:
            skipped.append(i)

        ch, cr = Counter(spans(th)), Counter(spans(tr))
        lab_match += sum((ch & cr).values())
        n_hyp += sum(ch.values())
        n_ref += sum(cr.values())
        uh = Counter((s, e) for _, s, e in ch.elements())
        ur = Counter((s, e) for _, s, e in cr.elements())
        unlab_match += sum((uh & ur).values())
        exact += (signature(th) == signature(tr))

    po = n_agree / n_tok
    m_ref = Counter(a for a, _ in pairs)
    m_hyp = Counter(b for _, b in pairs)
    pe = sum(m_ref[k] * m_hyp.get(k, 0) for k in m_ref) / (n_tok * n_tok)
    kappa = (po - pe) / (1 - pe)

    lp, lr = lab_match / n_hyp, lab_match / n_ref
    up, ur2 = unlab_match / n_hyp, unlab_match / n_ref
    return {
        "sentences": len(ids),
        "tokens": n_tok,
        "pos_agreement": po * 100,
        "pos_kappa": kappa,
        "pos_disagreements": n_tok - n_agree,
        "labelled_precision": lp * 100,
        "labelled_recall": lr * 100,
        "labelled_f1": 2 * lp * lr / (lp + lr) * 100,
        "unlabelled_f1": 2 * up * ur2 / (up + ur2) * 100,
        "exact_trees": exact,
        "exact_agreement": exact / len(ids) * 100,
        "skipped_for_pos": skipped,
    }


def load(name):
    return {r["dataset_id"].strip(): r["parse_tree"].strip() for r in csv.DictReader(open(AG / name, encoding="utf-8", newline=""))}


def interval(hyp, ref, ids, keys, n=10000, seed=42):
    rng, acc = random.Random(seed), {k: [] for k in keys}
    for _ in range(n):
        r = score(hyp, ref, [ids[rng.randrange(len(ids))] for _ in ids])
        for k in keys:
            acc[k].append(r[k])
    return {k: (sorted(v)[int(0.025 * n)], sorted(v)[int(0.975 * n) - 1]) for k, v in acc.items()}


if __name__ == "__main__":
    tb, b, ref = load("sample_treebank_annotation.csv"), load("sample_second_annotator.csv"), load("sample_adjudicated.csv")
    ids = [i for i in tb if i in b]
    cols = [("TB vs. B (before)", score(b, tb, ids)), ("TB vs. reference", score(tb, ref, ids)), ("B vs. reference", score(b, ref, ids))]
    rows = [("Aligned tokens", "tokens", "{:,.0f}"), ("POS agreement (%)", "pos_agreement", "{:.2f}"), ("POS Cohen's kappa", "pos_kappa", "{:.3f}"),
            ("POS disagreements", "pos_disagreements", "{:.0f}"), ("Labelled precision", "labelled_precision", "{:.2f}"),
            ("Labelled recall", "labelled_recall", "{:.2f}"), ("Labelled F1", "labelled_f1", "{:.2f}"), ("Unlabelled F1", "unlabelled_f1", "{:.2f}"),
            ("Exact-tree agreement (%)", "exact_agreement", "{:.2f}"), ("  identical trees", "exact_trees", "{:.0f}")]
    print(f"{'':28}" + "".join(f"{n:>20}" for n, _ in cols))
    for label, key, fmt in rows:
        print(f"{label:28}" + "".join(f"{fmt.format(r[key]):>20}" for _, r in cols))
    print("\n95% intervals before adjudication (bootstrap over the 400 sentences):")
    keys = ("pos_agreement", "pos_kappa", "labelled_f1", "unlabelled_f1", "exact_agreement")
    for k, (lo, hi) in interval(b, tb, ids, keys).items():
        f = "{:.3f}" if k == "pos_kappa" else "{:.2f}"
        print(f"  {k:20} {f.format(cols[0][1][k])}  ({f.format(lo)} to {f.format(hi)})")
    # empty categories, which the constituent scores above leave out, with the scorer of the paper (score.py)
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import score as S
    first = second = same = n = 0
    for i in ids:
        g, p = S.read_gold(tb[i]), S.read_gold(b[i])
        if g is None or p is None or S.words(g) != S.words(p):
            continue                                              # one sentence is tokenized differently in the two annotations
        r = S.per_sentence(tb[i], S.to_string(p), None); n += 1
        first += r["EMPTY"][0]; second += r["EMPTY"][1]; same += r["EMPTY"][2]
    print(f"\nEmpty categories, treebank annotation vs. second annotation ({n} sentences with the same tokens): "
          f"{first} and {second}, of which {same} coincide; F1 {200 * same / (first + second):.2f}")
