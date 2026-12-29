"""Berkeley Neural Parser baseline (Kitaev & Klein 2018; Kitaev et al. 2019).

The official training code (third_party/self-attentive-parser-master, v0.2) is used unchanged. Only its
call to the compiled EVALB program (not available on Windows) is replaced by the shared scorer of code/score.py
(standard PARSEVAL labels, empty categories removed); this score is used only to pick the checkpoint on the
validation set. The parser reads words only (gold tokenization, no gold POS) and predicts POS tags.

Data conversion, as for the PCFG: every maximal empty subtree (e.g. (NP-EMP (EMP ))) is removed and recorded
on the label of its parent (S@0=NP-EMP<EMP>), so the parser can predict dropped subjects; after parsing the
empty subtrees are restored. Preterminals holding several tokens keep them joined with "_".

Usage: python neural_parser.py data_dir out_dir config[+pos] [seed]
  data_dir: train.jsonl, validation.jsonl, test.jsonl ({"id", "tree"} per line)
  config:   charlstm                (CharLSTM + 8-layer transformer, recipe of EXPERIMENTS.md)
            pretrained:<hf model>   (pre-trained encoder + 2-layer transformer, SPMRL recipe; word
                                     embedding matrix frozen to fit a 4 GB GPU)
"""
import glob, json, os, re, sys, time, types
from pathlib import Path

HERE = Path(__file__).resolve().parent
SRC = HERE / "third_party" / "self-attentive-parser-master" / "src"
sys.path.insert(0, str(SRC))                                    # benepar's evaluate.py before ours
pkg = types.ModuleType("benepar"); pkg.__path__ = [str(SRC / "benepar")]; sys.modules["benepar"] = pkg
sys.modules["tokenizations"] = types.ModuleType("tokenizations")  # only needed for CoNLL-U text files

import numpy as np
import torch
import nltk
import evaluate as bp_evaluate                                  # benepar's evaluate.py
import main as bp_main
import treebanks
from benepar import parse_chart


class OneTreePerLineReader:
    """Stand-in for NLTK's BracketParseCorpusReader, whose path checks refuse folders outside NLTK's data
    directories. Our files hold one clean tree per line, so reading them directly gives the same trees."""

    def __init__(self, root, files):
        self.path = files[0]

    def parsed_sents(self):
        return [nltk.Tree.fromstring(l) for l in open(self.path, encoding="utf-8") if l.strip()]


treebanks.BracketParseCorpusReader = OneTreePerLineReader

sys.path.append(str(HERE.parent / "code"))
from score import read_gold, per_sentence, summarize, report, labels, is_empty, to_string

JOIN = "_"


# ---------------------------------------------------------------- conversion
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


def encode_tree(n, pos=False):
    """Gold node -> bracketed string for benepar (empties on the parent label, multi-token words joined).
    pos=True appends the gold POS tag to each word ("word|TAG"), so the parser receives the gold POS sequence."""
    if n[2] is not None:
        return f"({n[0]} {n[2].replace(' ', JOIN)}{'|' + n[0] if pos else ''})"
    kids, marks = [], []
    for i, k in enumerate(n[1]):
        if is_empty(k):
            marks.append(f"{i}={sig(k)}")
        else:
            kids.append(encode_tree(k, pos))
    return f"({n[0]}{'@' + ';'.join(marks) if marks else ''} " + " ".join(kids) + ")"


def decode_tree(t):
    """nltk tree from benepar (TOP-rooted or not) -> node with empties restored and words un-joined."""
    while t.label() == "TOP" and len(t) == 1 and not isinstance(t[0], str):
        t = t[0]

    def walk(t):
        if len(t) == 1 and isinstance(t[0], str):
            return [t.label(), [], t[0].split("|")[0].replace(JOIN, " ")]   # drop an appended gold tag
        kids = [walk(k) for k in t]
        label, _, marks = t.label().partition("@")
        if marks:
            for m in sorted(marks.split(";"), key=lambda x: int(x.split("=")[0])):
                i, s = m.split("=", 1)
                kids.insert(min(int(i), len(kids)), parse_sig(s))
        return [label, kids, None]
    return walk(t)


def load(path):
    return [json.loads(l) for l in open(path, encoding="utf-8") if l.strip()]


# ---------------------------------------------------------------- checkpoint selection score (replaces EVALB)
def py_evalb(evalb_dir, gold_trees, predicted_trees, ref_gold_path=None):
    from score import brackets
    G = P = M = exact = 0
    for g, p in zip(gold_trees, predicted_trees):
        gb = brackets(decode_tree(g), True, False); pb = brackets(decode_tree(p), True, False)
        G += sum(gb.values()); P += sum(pb.values()); M += sum((gb & pb).values()); exact += gb == pb
    prec = 100 * M / P if P else 0.0; rec = 100 * M / G if G else 0.0
    f = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
    return bp_evaluate.FScore(rec, prec, f, 100 * exact / len(gold_trees))


bp_evaluate.evalb = py_evalb


def freeze_word_embeddings():
    orig = parse_chart.ChartParser.__init__

    def init(self, *a, **k):
        orig(self, *a, **k)
        if self.pretrained_model is not None:
            emb = self.pretrained_model.get_input_embeddings()
            emb.weight.requires_grad = False
            print(f"frozen word embeddings: {tuple(emb.weight.shape)}")
    parse_chart.ChartParser.__init__ = init


# ---------------------------------------------------------------- main
if __name__ == "__main__":
    data, out, config = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3]
    pos = config.endswith("+pos")                               # gold POS appended to the words
    config = config[: -len("+pos")] if pos else config
    seed = int(sys.argv[4]) if len(sys.argv) > 4 else 42
    out.mkdir(parents=True, exist_ok=True)
    name = "benepar_" + ("charlstm" if config == "charlstm" else config.split(":", 1)[1].split("/")[-1]) + ("_pos" if pos else "")
    parts = {p: load(data / f"{p}.jsonl") for p in ("train", "validation", "test")}
    inventory = set()
    for r in parts["train"]:
        inventory |= labels(read_gold(r["tree"]))
    for p, rows in parts.items():
        with open(out / f"{p}.trees", "w", encoding="utf-8") as f:
            for r in rows:
                f.write(f"(TOP {encode_tree(read_gold(r['tree']), pos)})\n")      # TOP root as in the PTB files

    common_args = ["--train-path", str(out / "train.trees"), "--dev-path", str(out / "validation.trees"),
                   "--text-processing", "arabic", "--numpy-seed", str(seed)] + ([] if pos else ["--predict-tags"]) + [
                   "--subbatch-max-tokens", "1000", "--evalb-dir", str(out)]
    if config == "charlstm":
        hp = ["--use-chars-lstm", "--use-encoder", "--num-layers", "8", "--batch-size", "250", "--learning-rate", "0.0008"]
    else:
        freeze_word_embeddings()
        hp = ["--use-pretrained", "--pretrained-model", config.split(":", 1)[1], "--use-encoder", "--num-layers", "2"]
    model_base = str(out / name)
    for old in glob.glob(model_base + "_dev=*.pt"):
        os.remove(old)
    sys.argv = ["main.py", "train", "--model-path-base", model_base] + common_args + hp
    t0 = time.time()
    bp_main.main()
    train_secs = time.time() - t0

    best = sorted(glob.glob(model_base + "_dev=*.pt"))[-1]
    print(f"best checkpoint: {best}")
    parser = parse_chart.ChartParser.from_trained(best)
    parser.cuda() if torch.cuda.is_available() else None
    results = {"config": config, "seed": seed, "checkpoint": os.path.basename(best), "train_seconds": round(train_secs)}
    for p in ("validation", "test"):
        tb = treebanks.load_trees(str(out / f"{p}.trees"), None, "arabic")
        t1 = time.time()
        pred = list(parser.parse(tb.without_gold_annotations(), subbatch_max_tokens=1000))
        secs = time.time() - t1
        recs = []
        with open(out / f"{name}_{p}_predictions.jsonl", "w", encoding="utf-8") as f:
            for r, t in zip(parts[p], pred):
                s = to_string(decode_tree(t))
                recs.append(per_sentence(r["tree"], s, inventory))
                f.write(json.dumps({"id": r["id"], "prediction": s}, ensure_ascii=False) + "\n")
        summ = summarize(recs); summ["parse_seconds"] = round(secs, 1); results[p] = summ
        print(report(f"{name} {p}", summ) + f"\n  (parsing {secs:.1f}s)")
        json.dump({"summary": summ, "per_sentence": recs}, open(out / f"{name}_{p}_scores.json", "w"), indent=0)
    json.dump(results, open(out / f"{name}_results.json", "w"), indent=1)
