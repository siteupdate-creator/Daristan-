"""Shared tree reading and PARSEVAL-style scoring for all systems of the rebuttal experiments.

Scoring follows the paper (EVALB conventions): punctuation tags are deleted, preterminals (POS tags) are not
scored as constituents, and every other node spanning at least one overt token is a labelled bracket.
Four settings: labels compared up to the first hyphen or in full, crossed with empty categories removed or
retained. With empty categories retained, each maximal empty subtree (e.g. (NP-EMP (EMP ))) counts as a
zero-width constituent with its full label at its position in the sentence.

Strict scores use all test sentences: an invalid output contributes its gold brackets and no predicted
brackets. An output is valid if it is a single well-formed bracketing whose overt words are the input words
in order and whose labels all occur in the training trees. Exact match: valid, and the bracket multiset
equals the gold multiset in the given setting.
"""
import math, random, re
from collections import Counter

PUNCT = {"SENT", "COMMA", "COMA", "PUNC", "SYM", "CLBR", "OPBR", "TOP", "ROOT"}
SETTINGS = (("coarse", True, False), ("full", False, False), ("coarse_emp", True, True), ("full_emp", False, True))


def repair(s):
    toks = re.findall(r"\(|\)|[^\s()]+", s)
    out, depth = [], 0
    for i, t in enumerate(toks):
        if t == "(":
            depth += 1
        elif t == ")":
            if depth == 1 and i < len(toks) - 1:
                continue
            if depth == 0:
                continue
            depth -= 1
        out.append(t)
    out += [")"] * depth
    return " ".join(out)


def parse(s):
    """Node = [label, children, word]; word is a string for a preterminal, None otherwise. None if invalid."""
    if s is None:
        return None
    toks = re.findall(r"\(|\)|[^\s()]+", str(s))
    if not toks or toks[0] != "(":
        return None
    pos = 0

    def node():
        nonlocal pos
        if pos >= len(toks) or toks[pos] != "(":
            return None
        pos += 1
        if pos >= len(toks) or toks[pos] in "()":
            return None
        label = toks[pos]; pos += 1
        kids, words = [], []
        while pos < len(toks) and toks[pos] != ")":
            if toks[pos] == "(":
                k = node()
                if k is None:
                    return None
                kids.append(k)
            else:
                words.append(toks[pos]); pos += 1
        if pos >= len(toks):
            return None
        pos += 1
        if words and kids:
            return None
        return [label, kids, " ".join(words) if words else None]

    t = node()
    return t if t is not None and pos == len(toks) else None


def read_gold(s):
    t = parse(s)
    return t if t is not None else parse(repair(s))


def is_empty(n):
    return n[2] is None and all(is_empty(k) for k in n[1])


def words(n, out=None):
    out = [] if out is None else out
    if n[2] is not None:
        out.append(n[2])
    for k in n[1]:
        words(k, out)
    return out


def preterminals(n, out=None):
    out = [] if out is None else out
    if n[2] is not None:
        out.append(n[0])
    for k in n[1]:
        preterminals(k, out)
    return out


def labels(n, out=None):
    out = set() if out is None else out
    out.add(n[0])
    for k in n[1]:
        labels(k, out)
    return out


def brackets(n, coarse, keep_emp):
    out, pos = Counter(), [0]

    def walk(n):
        label, kids, word = n
        if word is not None:
            if label not in PUNCT:
                pos[0] += 1
            return
        if is_empty(n):
            if keep_emp:
                out[(label, pos[0], pos[0])] += 1
            return
        start = pos[0]
        for k in kids:
            walk(k)
        if label not in PUNCT and pos[0] > start:
            out[(label.split("-")[0] if coarse else label, start, pos[0])] += 1

    walk(n)
    return out


def to_string(n):
    if n[2] is not None:
        return f"({n[0]} {n[2]})"
    if not n[1]:
        return f"({n[0]} )"
    return f"({n[0]} " + " ".join(to_string(k) for k in n[1]) + ")"


def wilson(k, n, z=1.96):
    if n == 0:
        return (0.0, 0.0)
    p = k / n; d = 1 + z * z / n; c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (100 * (c - h), 100 * (c + h))


def per_sentence(gold_str, pred_str, label_inventory=None):
    g = read_gold(gold_str)
    p = parse(pred_str)
    valid = p is not None and words(p) == words(g) and (label_inventory is None or labels(p) <= label_inventory)
    rec = {"valid": int(valid)}
    for name, coarse, keep in SETTINGS:
        gb = brackets(g, coarse, keep)
        pb = brackets(p, coarse, keep) if valid else Counter()
        rec[name] = (sum(gb.values()), sum(pb.values()), sum((gb & pb).values()), int(valid and gb == pb))
        if name == "full_emp":
            for tag, test in (("EMPTY", lambda k: k[1] == k[2]), ("NPSUB", lambda k: k[0] == "NP-SUB")):
                gg = Counter({k: v for k, v in gb.items() if test(k)}); pp = Counter({k: v for k, v in pb.items() if test(k)})
                rec[tag] = (sum(gg.values()), sum(pp.values()), sum((gg & pp).values()))
    gt = preterminals(g)
    rec["tags"] = (sum(a == b for a, b in zip(gt, preterminals(p))), len(gt)) if valid else (0, 0)
    return rec


def prf(rows, key):
    G = sum(r[key][0] for r in rows); Pn = sum(r[key][1] for r in rows); M = sum(r[key][2] for r in rows)
    P = M / Pn if Pn else 0.0; R = M / G if G else 0.0
    return 100 * P, 100 * R, (100 * 2 * P * R / (P + R) if P + R else 0.0)


def summarize(recs, boot=10000, seed=42):
    n = len(recs); valid = [r for r in recs if r["valid"]]
    out = {"n": n, "valid": len(valid), "valid_pct": 100 * len(valid) / n, "valid_ci": wilson(len(valid), n)}
    for name, _, _ in SETTINGS:
        P, R, F = prf(recs, name)
        vP, vR, vF = prf(valid, name) if valid else (0, 0, 0)
        ex = sum(r[name][3] for r in recs)
        out[name] = {"P": P, "R": R, "F1": F, "exact_n": ex, "exact_pct": 100 * ex / n, "exact_ci": wilson(ex, n),
                     "valid_P": vP, "valid_R": vR, "valid_F1": vF,
                     "valid_exact_pct": 100 * ex / len(valid) if valid else 0.0}
    for tag in ("EMPTY", "NPSUB"):
        G = sum(r[tag][0] for r in recs); Pn = sum(r[tag][1] for r in recs); M = sum(r[tag][2] for r in recs)
        out[tag] = {"gold": G, "pred": Pn, "match": M, "P": 100 * M / Pn if Pn else 0.0, "R": 100 * M / G if G else 0.0}
    tc = sum(r["tags"][0] for r in valid); tn = sum(r["tags"][1] for r in valid)
    out["tag_acc_valid"] = 100 * tc / tn if tn else 0.0
    rng = random.Random(seed); fs = []
    for _ in range(boot):
        s = [recs[rng.randrange(n)] for _ in range(n)]
        fs.append(prf(s, "coarse")[2])
    fs.sort()
    out["coarse"]["F1_ci"] = (fs[int(0.025 * boot)], fs[int(0.975 * boot) - 1])
    return out


def paired_bootstrap(recs_a, recs_b, key="coarse", boot=10000, seed=42):
    """95% interval for F1(a) - F1(b) over the same sentences."""
    n = len(recs_a); rng = random.Random(seed); d = []
    for _ in range(boot):
        idx = [rng.randrange(n) for _ in range(n)]
        d.append(prf([recs_a[i] for i in idx], key)[2] - prf([recs_b[i] for i in idx], key)[2])
    d.sort()
    return d[int(0.025 * boot)], d[int(0.975 * boot) - 1]


def report(name, s):
    lines = [f"{name}: n {s['n']}; valid {s['valid']} ({s['valid_pct']:.2f}%, 95% CI {s['valid_ci'][0]:.1f}-{s['valid_ci'][1]:.1f})"]
    for k, _, _ in SETTINGS:
        r = s[k]
        extra = f"; F1 95% CI {r['F1_ci'][0]:.1f}-{r['F1_ci'][1]:.1f}" if "F1_ci" in r else ""
        lines.append(f"  {k:11} strict P {r['P']:.2f} R {r['R']:.2f} F1 {r['F1']:.2f}{extra} | exact {r['exact_n']} ({r['exact_pct']:.2f}%, CI {r['exact_ci'][0]:.1f}-{r['exact_ci'][1]:.1f}) | valid-only F1 {r['valid_F1']:.2f}, exact {r['valid_exact_pct']:.2f}%")
    for tag in ("EMPTY", "NPSUB"):
        r = s[tag]
        lines.append(f"  {tag:6} gold {r['gold']} predicted {r['pred']} correct {r['match']} | P {r['P']:.2f} R {r['R']:.2f}")
    lines.append(f"  POS tag accuracy on valid outputs: {s['tag_acc_valid']:.2f}%")
    return "\n".join(lines)
