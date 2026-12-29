"""GPT-4.1 with in-context examples (no fine-tuning), the configuration reported in the paper.

For each sentence, the prompt holds a system message with the main bracketing conventions and k training sentences with
their trees, chosen by the similarity of their tag sequence to the input (ratio of matching tags, Python difflib; then
by shared words), the most similar one last. The model receives the sentence with its gold tags and returns a
linearized tree. Each output is checked against the INPUT only: one well-formed tree; the words and tags of the input,
in order; phrase labels that occur in the training trees. If the check fails, the model is asked to correct the output,
at most twice. The gold tree is never used.

k (10 or 40) is chosen by labelled F1 on 60 validation sentences (seed 42); the test set is then decoded once with it.
This configuration was developed on validation data, but after an earlier one (10 examples, no conventions in the system
message, no check of the output) had been run on the test set.
Full stops and commas are replaced by the placeholders <END> and <COMMA>. Words are shown to the model in a normalised
spelling (invisible direction marks removed, Arabic variants of three letters and a Latin letter typed for a Kurdish
one replaced); the original spelling is restored before scoring, so the gold trees and the scorer are those of every
other system.

The API key is read from the environment variable OPENAI_API_KEY and is never printed or stored.
Usage: python gpt41_in_context.py data_dir out_dir [budget_usd]
"""
import difflib, json, os, random, re, sys, time, urllib.error, urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "code"))
import score as S

MODEL = "gpt-4.1-2025-04-14"
DATA, OUT = Path(sys.argv[1]), Path(sys.argv[2]); OUT.mkdir(parents=True, exist_ok=True)
KS, N_PILOT = (10, 40), 60
BUDGET = float(sys.argv[3]) if len(sys.argv) > 3 else 3.2          # dollars, estimated at $2 / $8 per 1M tokens
API = "https://api.openai.com/v1"
TASK = "Task: Generate one constituency parse tree in bracketed format."
PLACE = {".": "<END>", ",": "<COMMA>", "،": "<COMMA>"}
ph = lambda w: PLACE.get(w, w)


def load(part):
    return [json.loads(l) for l in open(DATA / f"{part}.jsonl", encoding="utf-8") if l.strip()]


def leaves(n, out=None):
    out = [] if out is None else out
    if n[2] is not None:
        out.append((n[0], n[2]))
    for k in n[1]:
        leaves(k, out)
    return out


def tree_text(n):
    if n[2] is not None:
        return f"({n[0]} {ph(n[2])})"
    if not n[1]:
        return f"({n[0]} )"
    return f"({n[0]} " + " ".join(tree_text(k) for k in n[1]) + ")"


TYPO = {"d": "د", "f": "ف", "z": "ز", "w": "و", "n": "ن"}     # Latin key typed for the Kurdish letter (33 training words)


def norm_word(w):
    """Orthographic normalisation of what the model reads and writes (all splits); gold words are restored before
    scoring, so the gold trees and the scorer are the same as for every other system."""
    w = w.replace("‎", "").replace("‏", "")                # invisible direction marks
    w = w.replace("ه‌", "ە")                                    # heh + zero-width non-joiner = the vowel e
    w = w.replace("ك", "ک").replace("ي", "ی").replace("ى", "ی")      # Arabic letter variants
    if re.match("[dfzwn][؀-ۿ]", w):
        w = TYPO[w[0]] + w[1:]
    return w


def clean(n, training):
    """Copy of the tree with normalised words. Training side only: a tag suffix that slipped into the word
    ((JJ word -VBE), ids 39 and 269) is moved back to the tag. Structure and labels are never changed."""
    label, kids, word = n
    if word is None:
        return [label, [clean(k, training) for k in kids], None]
    m = re.fullmatch("([^ ]+) (-[A-Z]+)", word)
    if m:
        assert training, "tag fragment in a test leaf"
        label, word = label + m.group(2), m.group(1)
    return [label, [], norm_word(word)]


def example(r, training=True):
    gold = S.read_gold(r["tree"])
    g = clean(gold, training); lv = leaves(g)
    words = [w for _, w in lv]
    user = ("Sentence: " + " ".join(ph(w) for w in words) + "\nAnnotated sequence: " + " ".join(t for t, _ in lv)
            + "\n" + TASK)
    return {"id": r["id"], "user": user, "target": tree_text(g), "words": words,
            "gold_words": [w for _, w in leaves(gold)]}


def restore(pred, gold_words):
    """Put the original spelling of the input words back into a predicted tree when its words are the input words
    up to norm_word(); anything else is returned unchanged (and is then judged by the scorer as it stands)."""
    t = S.parse(pred)
    if t is None:
        return pred
    lv = []

    def walk(n):
        if n[2] is not None:
            lv.append(n)
        for k in n[1]:
            walk(k)
    walk(t)
    if len(lv) != len(gold_words) or any(norm_word(n[2]) != norm_word(g) for n, g in zip(lv, gold_words)):
        return pred
    for n, g in zip(lv, gold_words):
        n[2] = g
    return S.to_string(t)


def unplace(text, words):
    """Map placeholders back to the punctuation characters of the input sentence, in order."""
    it = iter([w for w in words if w in PLACE])

    def sub(m):
        nxt = next(it, None)
        return nxt if nxt is not None and PLACE[nxt] == m.group(0) else {"<END>": ".", "<COMMA>": "،"}[m.group(0)]
    return re.sub(r"<END>|<COMMA>", sub, text)


def call(method, path, body=None, headers=None, raw=None):
    key = os.environ.get("OPENAI_API_KEY")
    if not key:
        sys.exit("Set the environment variable OPENAI_API_KEY first (it is not stored or printed).")
    h = {"Authorization": "Bearer " + key}
    data = raw
    if body is not None:
        data = json.dumps(body).encode("utf-8"); h["Content-Type"] = "application/json"
    h.update(headers or {})
    req = urllib.request.Request(API + path, data=data, headers=h, method=method)
    try:
        with urllib.request.urlopen(req, timeout=300) as r:
            return json.loads(r.read().decode("utf-8"))
    except urllib.error.HTTPError as e:
        raise RuntimeError(f"HTTP {e.code}: {e.read().decode('utf-8', 'replace')[:800]}") from None


SYSTEM = (
    "You are a constituency parser for Central Kurdish. Given a sentence and the part-of-speech tag of each word, "
    "output its parse tree in the bracketed format of the examples. Use exactly the given words and tags, in order. "
    "Output the tree only.\n"
    "Bracketing conventions:\n"
    "1. The root is S; the final punctuation mark is the last daughter of S.\n"
    "2. An overt subject is NP-SUB. A dropped subject is written (NP-EMP (EMP )).\n"
    "3. Verb phrases are layered: each argument or adjunct of the verb adds one VP layer (VP -> X VP), so a VP has "
    "at most two daughters.\n"
    "4. Noun phrases are head-initial: a head with the ezafe (-TA) is followed by its modifier (AVP) or possessor "
    "(NP), nested to the right.\n"
    "5. A prepositional phrase is PP -> IN + its noun phrase.\n"
    "6. Coordinated phrases take the suffix -C (e.g. NP-C). A compound sentence is Sc, with clauses SR and SL or "
    "SL-CC (conjunction + clause).\n"
    "7. Enclitics stay on their host word; never split, change or reorder words or tags.\n"
    "Where the examples show a construction, follow the examples.")

train = [example(r) for r in load("train")]
tags_of = lambda e: e["user"].split("\n")[1].replace("Annotated sequence: ", "").split()
for e in train:
    e["tags"] = tags_of(e); e["wset"] = set(e["words"])
inventory = set()
for r in load("train"):
    inventory |= S.labels(S.read_gold(r["tree"]))
spent = {"in": 0, "out": 0}
cost = lambda: spent["in"] * 2e-6 + spent["out"] * 8e-6


def demos(e, k):
    tags, ws = tags_of(e), set(e["words"])
    return sorted(train, key=lambda t: (-difflib.SequenceMatcher(None, tags, t["tags"], autojunk=False).ratio(),
                                        -len(ws & t["wset"]), t["id"]))[:k][::-1]


def problem(txt, e):
    """None if the output is acceptable given the input alone, else a sentence describing what is wrong."""
    t = S.parse(txt)
    if t is None:
        return "The output is not one well-formed bracketed tree: check that every bracket is closed."
    lv = leaves(t)
    if [w for _, w in lv] != [ph(w) for w in e["words"]]:
        return "The words of the tree must be exactly the words of the sentence, in the same order, none missing."
    if [a for a, _ in lv] != tags_of(e):
        return "The part-of-speech tags must be exactly those of the annotated sequence, in the same order."
    pre = set(a for a, _ in lv)
    unknown = sorted(l for l in S.labels(t) if l not in inventory and l not in pre)
    if unknown:
        return f"The label {unknown[0]} is not used in this treebank."
    return None


def chat(msgs):
    body = {"model": MODEL, "temperature": 0, "seed": 42, "max_tokens": 1500, "messages": msgs}
    for attempt in range(8):
        try:
            out = call("POST", "/chat/completions", body)
            break
        except RuntimeError as err:
            if "credit" in str(err) or "insufficient_quota" in str(err):
                raise
            time.sleep(5 * (attempt + 1))
        except Exception:
            time.sleep(5 * (attempt + 1))
    else:
        raise RuntimeError("no answer after 8 attempts")
    spent["in"] += out["usage"]["prompt_tokens"]; spent["out"] += out["usage"]["completion_tokens"]
    raw = (out["choices"][0]["message"]["content"] or "").strip()
    return raw, re.sub(r"^```[a-z]*\s*|\s*```$", "", raw).strip()


def ask(e, k):
    msgs = [{"role": "system", "content": SYSTEM}]
    for d in demos(e, k):
        msgs += [{"role": "user", "content": d["user"]}, {"role": "assistant", "content": d["target"]}]
    msgs.append({"role": "user", "content": e["user"]})
    outs = []
    for attempt in range(3):
        raw, txt = chat(msgs)
        outs.append(txt)
        why = problem(txt, e)
        if why is None:
            break
        msgs += [{"role": "assistant", "content": raw}, {"role": "user", "content": why + " Output the corrected tree only."}]
    final = txt if why is None else outs[0]                 # nothing acceptable: keep the first answer
    fix = lambda x: restore(unplace(x, e["words"]), e["gold_words"])
    return {"id": e["id"], "k": k, "attempts": len(outs), "accepted": why is None,
            "first": fix(outs[0]), "prediction": fix(final)}


def run(rows, k, name):
    f = OUT / f"{name}_k{k}_predictions.jsonl"
    done = {json.loads(l)["id"]: json.loads(l) for l in open(f, encoding="utf-8")} if f.exists() else {}
    todo = [r for r in rows if r["id"] not in done]
    with open(f, "a", encoding="utf-8") as fh, ThreadPoolExecutor(4) as ex:
        for d in ex.map(lambda r: ask(example(r, training=False), k), todo):
            fh.write(json.dumps(d, ensure_ascii=False) + "\n"); fh.flush(); done[d["id"]] = d
            if cost() > BUDGET:
                sys.exit(f"stopped: estimated cost ${cost():.2f} exceeds the budget ${BUDGET}")
    res = {}
    for key in ("first", "prediction"):
        recs = [S.per_sentence(r["tree"], done[r["id"]][key], inventory) for r in rows]
        res[key] = (recs, S.summarize(recs, boot=10000 if key == "prediction" else 10))
    s1, s = res["first"][1], res["prediction"][1]
    print(S.report(f"GPT-4.1 in-context, k={k}, {name} ({len(rows)} sentences)", s), flush=True)
    print(f"  first answers only: valid {s1['valid']}/{s1['n']}, F1 {s1['coarse']['F1']:.2f}, exact {s1['coarse']['exact_pct']:.1f}%"
          f" | corrected after the check: {sum(d['attempts'] > 1 and d['accepted'] for d in done.values() if d['id'] in {r['id'] for r in rows})}"
          f" | tokens {spent['in']:,} in / {spent['out']:,} out, about ${cost():.2f}", flush=True)
    return res["prediction"][0], s, s1


pilot = random.Random(42).sample(load("validation"), N_PILOT)
dev = {}
for k in KS:
    _, s, s1 = run(pilot, k, "validation_pilot")
    dev[k] = {"F1": s["coarse"]["F1"], "exact_pct": s["coarse"]["exact_pct"], "valid": s["valid"]}
best = max(dev, key=lambda k: dev[k]["F1"])
print(f"selected k = {best} (validation pilot: {dev})", flush=True)
need = 150 * (best * 150 + 700) * 2e-6 * 1.15
if cost() + need > BUDGET:
    sys.exit(f"not enough budget left for the test run (about ${need:.2f} needed, ${BUDGET - cost():.2f} left)")
recs, s, s1 = run(load("test"), best, "test")
json.dump({"model": MODEL, "validation_pilot": dev, "selected_k": best, "test": s, "tokens": spent,
           "estimated_cost_usd": round(cost(), 2), "system_message": SYSTEM},
          open(OUT / "gpt41_results.json", "w", encoding="utf-8"), indent=1, ensure_ascii=False)
