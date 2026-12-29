"""Compares the scorer of this repository (score.py) with the EVALB program (Sekine and Collins).

For every system output of the paper, the valid outputs and their gold trees are written in the format that EVALB
reads, EVALB is run with the parameter file evalb_kurdish.prm, and its summary is compared with the scores of score.py
over the same sentences. EVALB cannot read an invalid output (no tree, or other words than the input), so the
comparison covers valid outputs only; in the paper an invalid output stays in the denominators (see score.py).
EVALB also rejects a sentence ("length unmatch") when the output gives a punctuation tag to a word that has another tag
in the gold tree, or the reverse, because the two trees then have different lengths once punctuation is deleted. This
happens only where a system predicts or changes tags. score.py keeps these sentences; they are counted here and left
out of the comparison.

EVALB ignores what follows the first hyphen of a label and does not count empty elements, so it corresponds to the
"standard" setting. Before writing the files, empty subtrees are removed and a preterminal that holds several tokens
gets them joined with "_", because EVALB expects one token per preterminal.

Usage: python compare_with_evalb.py path/to/evalb[.exe] [summary.json]
EVALB itself is not part of this repository: https://nlp.cs.nyu.edu/evalb/ (compile evalb.c with any C compiler).
"""
import csv, json, re, subprocess, sys, tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import score as S

ROOT = HERE.parent
DATA, OUT = ROOT / "data", ROOT / "outputs"


def strip(n):
    """Node without empty subtrees, in EVALB's format."""
    if n[2] is not None:
        return f"({n[0]} {n[2].replace(' ', '_')})"
    kids = [strip(k) for k in n[1] if not S.is_empty(k)]
    return f"({n[0]} " + " ".join(kids) + ")"


def evalb(exe, gold, pred):
    with tempfile.TemporaryDirectory() as d:
        g, p = Path(d) / "gold.txt", Path(d) / "pred.txt"
        g.write_text("\n".join(gold) + "\n", encoding="utf-8"); p.write_text("\n".join(pred) + "\n", encoding="utf-8")
        out = subprocess.run([exe, "-p", str(HERE / "evalb_kurdish.prm"), str(g), str(p)], capture_output=True).stdout.decode("utf-8", "replace")
    part = out.split("-- All --")[1].split("-- len<=")[0]
    num = lambda k: float(re.search(k + r"\s*=\s*([\d.]+)", part).group(1))
    return {"n": int(num("Number of sentence")), "skipped": int(num("Number of Skip  sentence")), "errors": int(num("Number of Error sentence")),
            "R": num("Bracketing Recall"), "P": num("Bracketing Precision"), "F1": num("Bracketing FMeasure"), "EM": num("Complete match")}


def run(exe, name, files):
    gold_all = {int(r["dataset_id"]): r["parse_tree"] for r in csv.DictReader(open(DATA / "treebank.csv", encoding="utf-8", newline=""))}
    G, Pd, recs, kept, rejected = [], [], [], [], 0
    length = lambda n: sum(t not in S.PUNCT for t in S.preterminals(n))
    for path, train in files:
        inventory = set()
        for i in train:
            inventory |= S.labels(S.read_gold(gold_all[i]))
        for line in open(path, encoding="utf-8"):
            r = json.loads(line)
            rec = S.per_sentence(gold_all[int(r["id"])], r["prediction"], inventory)
            if rec["valid"]:
                g, p = S.read_gold(gold_all[int(r["id"])]), S.parse(r["prediction"])
                if length(g) != length(p):
                    rejected += 1; kept.append(rec); continue
                recs.append(rec); G.append(strip(g)); Pd.append(strip(p))
    e = evalb(exe, G, Pd)
    P, R, F = S.prf(recs, "coarse"); em = 100 * sum(r["coarse"][3] for r in recs) / len(recs)
    ok = e["n"] == len(recs) and e["skipped"] == e["errors"] == 0 and all(abs(a - b) < 0.006 for a, b in ((P, e["P"]), (R, e["R"]), (F, e["F1"]), (em, e["EM"])))
    print(f"{name:38} sentences {len(recs):5} (rejected by EVALB: {rejected:2})  score.py P {P:6.2f} R {R:6.2f} F1 {F:6.2f} EM {em:6.2f} | EVALB P {e['P']:6.2f} R {e['R']:6.2f} F1 {e['F1']:6.2f} EM {e['EM']:6.2f} | {'same' if ok else 'DIFFERENT'}")
    # effect of the valid outputs that EVALB rejects: F1 over all valid outputs (score.py) minus F1 over those that EVALB accepts
    delta = S.prf(recs + kept, "coarse")[2] - F if rejected else 0.0
    return ok, len(recs), rejected, delta


if __name__ == "__main__":
    exe = sys.argv[1]
    split = json.load(open(DATA / "fixed_split.json", encoding="utf-8"))
    folds = json.load(open(DATA / "cv_folds.json", encoding="utf-8"))["folds"]
    res = [run(exe, "test split: " + f.stem, [(f, split["train"])]) for f in sorted((OUT / "test_split").glob("*.jsonl"))]
    for s in ("pcfg", "charlstm", "glot500", "seqlab"):
        res.append(run(exe, "cross-validation: " + s, [(OUT / "cross_validation" / f"{s}_fold{k}.jsonl",
                                                         folds[k]["train"] + (folds[k]["validation"] if s == "pcfg" else [])) for k in range(5)]))
    if len(sys.argv) > 2:
        d = [r[3] for r in res if r[2]]
        json.dump({"outputs": len(res), "split_outputs": len(res) - 4, "same": sum(r[0] for r in res), "scored_trees": sum(r[1] for r in res),
                   "rejected_by_evalb": sum(r[2] for r in res), "outputs_with_rejected": len(d), "deltas": d},
                  open(sys.argv[2], "w", encoding="utf-8"))
    print(f"\n{sum(r[0] for r in res)} of {len(res)} outputs give the same precision, recall, F1 and exact match with both programs "
          f"({sum(r[1] for r in res)} scored trees; {sum(r[2] for r in res)} further valid outputs are rejected by EVALB).")
