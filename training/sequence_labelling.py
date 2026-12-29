"""Constituency parsing as sequence labelling (Gomez-Rodriguez and Vilares, 2018) with a fine-tuned multilingual encoder.

Every word receives four labels, predicted independently by linear layers over its first subword:
  level   number of ancestors shared with the next word, relative to the previous word
  node    label of the lowest ancestor shared with the next word
  unary   chain of single-daughter nodes above the word
  tag     POS tag
As for the other parsers, empty categories are recorded on the label of the parent node and restored after parsing.
The encoding restores every tree of the treebank exactly, and any sequence of labels is decoded into one tree over the
input words. The parser reads words only.

Settings, fixed before the test sentences were parsed (no search): Glot500-base, word-embedding matrix frozen, 30 epochs,
batches of 16 sentences, AdamW (weight decay 0.01), learning rate 3e-5 for the encoder and 1e-3 for the output layers,
linear schedule with 10% warm-up, dropout 0.1, gradient norm at most 1; the epoch with the best validation F1 is used.

Usage: python sequence_labelling.py data_dir out_dir [seed]        data_dir: train.jsonl, validation.jsonl, test.jsonl
"""
import copy, json, random, re, sys, time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / "code")]
try:
    from score import is_empty, labels, per_sentence, read_gold, summarize, to_string
except ImportError:
    from common import is_empty, labels, per_sentence, read_gold, summarize, to_string

ENCODER, EPOCHS, BATCH, LR, LR_OUT, WARMUP, DROPOUT = "cis-lmu/glot500-base", 30, 16, 3e-5, 1e-3, 0.1, 0.1


# ---------------------------------------------------------------- trees to labels and back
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


def compact(n):
    """Empty categories move to the label of the parent; a chain of single-daughter nodes becomes one label A+B."""
    if n[2] is not None:
        return ["", [], (n[0], n[2])]
    kids, marks = [], []
    for i, k in enumerate(n[1]):
        if is_empty(k):
            marks.append(f"{i}={sig(k)}")
        else:
            kids.append(compact(k))
    label = n[0] + ("@" + ";".join(marks) if marks else "")
    if len(kids) == 1:
        k = kids[0]
        return [label + ("+" + k[0] if k[0] else ""), k[1], k[2]]
    return [label, kids, None]


def encode(tree):
    """[(word, tag, level, node, unary)] for the words of a tree."""
    leaves = []

    def walk(n, path):
        if n[2] is not None:
            leaves.append((path, n[0], n[2])); return
        for k in n[1]:
            walk(k, path + [n])
    walk(compact(tree), [])
    out, previous = [], 0
    for i, (path, unary, (tag, word)) in enumerate(leaves):
        if i + 1 == len(leaves):
            out.append((word, tag, "END", "NONE", unary)); break
        nxt, common = leaves[i + 1][0], 0
        while common < min(len(path), len(nxt)) and path[common] is nxt[common]:
            common += 1
        out.append((word, tag, str(common - previous), path[common - 1][0], unary)); previous = common
    return out


def decode(seq):
    """Tree for any label sequence: levels are at least 1, a node without a label takes NP, one daughter alone is lifted."""
    n, level, levels = len(seq), 0, []
    for x in seq[:-1]:
        level = max(1, level + (int(x[2]) if x[2] != "END" else 0)); levels.append(level)
    root = [None, [], None]; stack = [root]
    for i, (word, tag, _, node, unary) in enumerate(seq):
        level = levels[i] if i < n - 1 else (levels[-1] if levels else 1)
        while len(stack) < level:
            m = [None, [], None]; stack[-1][1].append(m); stack.append(m)
        stack[-1][1].append([unary, [], (tag, word)])
        if i < n - 1:
            del stack[level:]
            if stack[-1][0] is None and node != "NONE":
                stack[-1][0] = node

    def build(m):
        if m[2] is not None:
            node, chain = [m[2][0], [], m[2][1]], m[0]
        else:
            kids = [build(k) for k in m[1]]
            if m[0] is None and len(kids) == 1:
                return kids[0]
            node, chain = None, m[0] or "NP"
        for label in reversed(chain.split("+") if chain else []):
            label, _, marks = label.partition("@")
            daughters = kids if node is None else [node]
            for mark in sorted(marks.split(";"), key=lambda z: int(z.split("=")[0])) if marks else []:
                i, s = mark.split("=", 1); daughters.insert(min(int(i), len(daughters)), parse_sig(s))
            node = [label, daughters, None]
        return node
    return build(root)


# ---------------------------------------------------------------- training
def main(data, out, seed):
    import torch
    from transformers import AutoModel, AutoTokenizer, get_linear_schedule_with_warmup
    out.mkdir(parents=True, exist_ok=True)
    parts = {p: [json.loads(l) for l in open(data / f"{p}.jsonl", encoding="utf-8") if l.strip()] for p in ("train", "validation", "test")}
    gold = {r["id"]: encode(read_gold(r["tree"])) for rows in parts.values() for r in rows}
    for p in ("train", "validation"):
        for r in parts[p]:
            assert to_string(decode(gold[r["id"]])) == to_string(read_gold(r["tree"])), r["id"]
    inventory = set()
    for r in parts["train"]:
        inventory |= labels(read_gold(r["tree"]))
    values = [sorted({x[k] for r in parts["train"] for x in gold[r["id"]]}) for k in (1, 2, 3, 4)]      # from the training part only
    index = [{v: i for i, v in enumerate(vs)} for vs in values]

    random.seed(seed); torch.manual_seed(seed); shuffle = random.Random(seed)
    tokenizer = AutoTokenizer.from_pretrained(ENCODER); encoder = AutoModel.from_pretrained(ENCODER, add_pooling_layer=False).cuda()
    encoder.get_input_embeddings().weight.requires_grad = False                                         # fits a 4 GB GPU
    heads = torch.nn.ModuleList(torch.nn.Linear(encoder.config.hidden_size, len(v)) for v in values).cuda()
    dropout = torch.nn.Dropout(DROPOUT)
    trained = [p for p in encoder.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW([{"params": trained, "lr": LR}, {"params": heads.parameters(), "lr": LR_OUT}], weight_decay=0.01)
    steps = EPOCHS * -(-len(parts["train"]) // BATCH)
    schedule = get_linear_schedule_with_warmup(optimizer, int(WARMUP * steps), steps); scaler = torch.amp.GradScaler("cuda")

    def states(rows):
        sentences = [[w if tokenizer.tokenize(w) else tokenizer.unk_token for w, *_ in gold[r["id"]]] for r in rows]
        b = tokenizer(sentences, is_split_into_words=True, return_tensors="pt", padding=True).to("cuda")
        h = encoder(**b).last_hidden_state
        return torch.cat([h[i, [b.word_ids(i).index(j) for j in range(len(s))]] for i, s in enumerate(sentences)])

    def predict(rows):
        encoder.eval(); trees = []
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
            for i in range(0, len(rows), 32):
                h = states(rows[i:i + 32]); best = [head(h).argmax(-1).tolist() for head in heads]; j = 0
                for r in rows[i:i + 32]:
                    ws = [x[0] for x in gold[r["id"]]]                                                  # only the words are read
                    trees.append(to_string(decode([(w, *(values[k][best[k][j + m]] for k in range(4))) for m, w in enumerate(ws)]))); j += len(ws)
        return trees

    best, start = (-1.0, None, None), time.time()
    for epoch in range(1, EPOCHS + 1):
        encoder.train(); rows = parts["train"][:]; shuffle.shuffle(rows)
        for i in range(0, len(rows), BATCH):
            batch = rows[i:i + BATCH]
            with torch.autocast("cuda", dtype=torch.float16):
                h = dropout(states(batch)); loss = 0
                for k in range(4):
                    y = torch.tensor([index[k][x[k + 1]] for r in batch for x in gold[r["id"]]]).cuda()
                    loss = loss + torch.nn.functional.cross_entropy(heads[k](h).float(), y)
            optimizer.zero_grad(); scaler.scale(loss).backward(); scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(trained + list(heads.parameters()), 1.0)
            scaler.step(optimizer); scaler.update(); schedule.step()
        s = summarize([per_sentence(r["tree"], t, inventory) for r, t in zip(parts["validation"], predict(parts["validation"]))])["coarse"]
        print(f"epoch {epoch}: validation F1 {s['F1']:.2f}, exact match {s['exact_pct']:.1f}%, {time.time() - start:.0f}s", flush=True)
        if s["F1"] > best[0]:
            state = {n: p.detach().cpu().clone() for n, p in encoder.named_parameters() if p.requires_grad}
            best = (s["F1"], epoch, (state, copy.deepcopy({n: p.detach().cpu() for n, p in heads.state_dict().items()})))
    encoder.load_state_dict(best[2][0], strict=False); heads.load_state_dict(best[2][1])
    results = {"system": "sequence labelling, Glot500", "seed": seed, "best_epoch": best[1], "train_seconds": round(time.time() - start)}
    for p in ("validation", "test"):
        trees = predict(parts[p])
        with open(out / f"seqlab_{p}_predictions.jsonl", "w", encoding="utf-8") as f:
            for r, t in zip(parts[p], trees):
                f.write(json.dumps({"id": r["id"], "prediction": t}, ensure_ascii=False) + "\n")
        results[p] = summarize([per_sentence(r["tree"], t, inventory) for r, t in zip(parts[p], trees)])
    json.dump(results, open(out / "seqlab_results.json", "w"), indent=1)
    print(f"best epoch {best[1]}: validation F1 {results['validation']['coarse']['F1']:.2f}; test parsed and scored", flush=True)


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]), int(sys.argv[3]) if len(sys.argv) > 3 else 42)
