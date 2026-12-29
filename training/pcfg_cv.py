"""PCFG baseline in cross-validation. Same grammar induction, decoding and scoring as pcfg.py; the PCFG needs no checkpoint selection, so it is read off the training and validation parts of a fold
(about 2,400 trees). Predictions are saved, so the folds can be rescored.

Usage: python pcfg_cv.py work         Output: work/fold{k}/pcfg/
"""
import json, sys, time
from multiprocessing import Pool
from pathlib import Path

from nltk import Nonterminal, ViterbiParser, induce_pcfg
from nltk.tree import Tree

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "code"))
from score import labels, per_sentence, read_gold, report, summarize
from pcfg import TOP, from_parse, load, to_string, train_tree


def fold(args):
    cv, k = Path(args[0]), args[1]
    d, out = cv / f"fold{k}", cv / f"fold{k}" / "pcfg"
    out.mkdir(parents=True, exist_ok=True)
    t0, prods, inventory = time.time(), [], set()
    for part in ("train", "validation"):
        for r in load(d / f"{part}.jsonl"):
            g = read_gold(r["tree"]); inventory |= labels(g)
            prods += Tree(TOP, [train_tree(g)]).productions()
    grammar = induce_pcfg(Nonterminal(TOP), prods)
    try:
        parser = ViterbiParser(grammar, max_time=None)
    except TypeError:
        parser = ViterbiParser(grammar)
    recs = []
    with open(out / "pcfg_test_predictions.jsonl", "w", encoding="utf-8") as f:
        for r in load(d / "test.jsonl"):
            seq, wds = [], []

            def collect(n):
                if n[2] is not None:
                    seq.append(n[0]); wds.append(n[2])
                for c in n[1]:
                    collect(c)
            collect(read_gold(r["tree"]))
            try:
                tree = next(parser.parse(seq), None)
            except ValueError:
                tree = None
            pred = to_string(from_parse(tree, wds)) if tree is not None else None
            recs.append(per_sentence(r["tree"], pred, inventory))
            f.write(json.dumps({"id": r["id"], "prediction": pred}, ensure_ascii=False) + "\n")
    s = summarize(recs, boot=1000)
    json.dump({"config": "pcfg", "productions": len(grammar.productions()), "seconds": round(time.time() - t0), "test": s},
              open(out / "benepar_pcfg_results.json", "w"), indent=1)
    return k, report(f"PCFG fold {k} ({len(grammar.productions())} productions, {time.time() - t0:.0f}s)", s)


if __name__ == "__main__":
    with Pool(5) as pool:
        for k, txt in pool.imap_unordered(fold, [(sys.argv[1], k) for k in range(5)]):
            print(txt, flush=True)
