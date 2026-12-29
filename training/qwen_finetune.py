"""Fine-tuned open-weights LLM parser (Qwen3-1.7B).

Input and target follow the LLM setting described in the paper (Appendix G): the user message gives the
sentence and its gold POS sequence and asks for one bracketed tree; the assistant message is the gold tree.
Punctuation placeholders as in the paper: "." -> <END>, "," and "،" -> <COMMA>, mapped back after decoding.
QLoRA (4-bit base model, LoRA adapters), loss on the tree tokens only, greedy decoding in non-thinking mode.
Training uses the 2,400 training sentences; the epoch is selected by strict labelled F1 on validation; the
test set is decoded once with the selected adapter. No structural repair is applied to the outputs.

Usage:
  qwen_finetune.py train  --data data --out results_qwen
  qwen_finetune.py decode --data data --out results_qwen --adapter results_qwen/epoch2 --part test
"""
import argparse, ctypes, json, math, os, random, re, sys, time
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig, get_linear_schedule_with_warmup
from peft import LoraConfig, PeftModel, get_peft_model

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "code"))
from score import read_gold, per_sentence, summarize, report, labels  # noqa: E402

TASK = "Task: Generate one constituency parse tree in bracketed format."
PLACE = {".": "<END>", ",": "<COMMA>", "،": "<COMMA>"}


def leaves(n, out=None):
    out = [] if out is None else out
    if n[2] is not None:
        out.append((n[0], n[2]))
    for k in n[1]:
        leaves(k, out)
    return out


def ph(w):
    return PLACE.get(w, w)


def tree_text(n):
    if n[2] is not None:
        return f"({n[0]} {ph(n[2])})"
    if not n[1]:
        return f"({n[0]} )"
    return f"({n[0]} " + " ".join(tree_text(k) for k in n[1]) + ")"


def example(r):
    g = read_gold(r["tree"]); lv = leaves(g)
    words = [w for _, w in lv]
    user = "Sentence: " + " ".join(ph(w) for w in words) + "\nAnnotated sequence: " + " ".join(t for t, _ in lv) + "\n" + TASK
    return {"id": r["id"], "user": user, "target": tree_text(g), "words": words}


def unplace(text, words):
    """Map placeholders back to the punctuation characters of the input sentence, in order."""
    punct = [w for w in words if w in PLACE]
    it = iter(punct)

    def sub(m):
        nxt = next(it, None)
        return nxt if nxt is not None and PLACE[nxt] == m.group(0) else {"<END>": ".", "<COMMA>": "،"}[m.group(0)]
    return re.sub(r"<END>|<COMMA>", sub, text)


def load(path):
    return [json.loads(l) for l in open(path, encoding="utf-8") if l.strip()]


def prompt_ids(tok, user):
    text = tok.apply_chat_template([{"role": "user", "content": user}], tokenize=False, add_generation_prompt=True, enable_thinking=False)
    return tok(text, add_special_tokens=False)["input_ids"]


def load_base(model_id):
    bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=torch.bfloat16)
    model = AutoModelForCausalLM.from_pretrained(model_id, quantization_config=bnb, torch_dtype=torch.bfloat16, device_map={"": 0})
    tok = AutoTokenizer.from_pretrained(model_id)
    tok.padding_side = "left"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    return model, tok


@torch.no_grad()
def decode(model, tok, exs, max_new, batch=16, log=None):
    model.eval(); out = {}
    end_id = tok.convert_tokens_to_ids("<|im_end|>")
    order = sorted(range(len(exs)), key=lambda i: len(exs[i]["user"]))
    for b in range(0, len(order), batch):
        idx = order[b:b + batch]
        ids = [prompt_ids(tok, exs[i]["user"]) for i in idx]
        L = max(map(len, ids))
        input_ids = torch.tensor([[tok.pad_token_id] * (L - len(x)) + x for x in ids], device=model.device)
        attn = torch.tensor([[0] * (L - len(x)) + [1] * len(x) for x in ids], device=model.device)
        gen = model.generate(input_ids=input_ids, attention_mask=attn, max_new_tokens=max_new, do_sample=False,
                             eos_token_id=end_id, pad_token_id=tok.pad_token_id, use_cache=True)
        for j, i in enumerate(idx):
            raw = tok.decode(gen[j, L:], skip_special_tokens=False).split("<|im_end|>")[0]
            raw = raw.replace("<|endoftext|>", "").strip()
            text = re.sub(r"<think>.*?</think>", "", raw, flags=re.S).strip()
            text = re.sub(r"\s+", " ", unplace(text, exs[i]["words"]))
            out[exs[i]["id"]] = {"prediction": text or None, "raw": raw}
        if log:
            log(f"  decoded {min(b + batch, len(order))}/{len(order)}")
    return out


def score(data_rows, preds, inventory):
    recs = [per_sentence(r["tree"], preds.get(r["id"], {}).get("prediction"), inventory) for r in data_rows]
    return recs, summarize(recs, boot=2000)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["train", "decode"])
    ap.add_argument("--model", default="Qwen/Qwen3-1.7B")
    ap.add_argument("--data", default="data"); ap.add_argument("--out", default="results_qwen")
    ap.add_argument("--epochs", type=int, default=3); ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--rank", type=int, default=16); ap.add_argument("--alpha", type=int, default=32)
    ap.add_argument("--dropout", type=float, default=0.05)
    ap.add_argument("--micro", type=int, default=4); ap.add_argument("--accum", type=int, default=4)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--budget", type=int, default=480, help="tree tokens per micro-batch")
    ap.add_argument("--adapter"); ap.add_argument("--part", default="test")
    ap.add_argument("--limit", type=int, default=0, help="debug: use only N training sentences")
    a = ap.parse_args()
    if os.name == "nt":                               # keep Windows awake while the job runs
        ctypes.windll.kernel32.SetThreadExecutionState(0x80000000 | 0x00000001)
    torch.cuda.set_per_process_memory_fraction(0.85, 0)
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    logf = open(out / f"log_{a.mode}.txt", "a", encoding="utf-8")

    def log(msg):
        line = f"[{time.strftime('%H:%M:%S')}] {msg}"
        print(line, flush=True); logf.write(line + "\n"); logf.flush()

    random.seed(a.seed); torch.manual_seed(a.seed)
    data = Path(a.data)
    train_rows, val_rows = load(data / "train.jsonl"), load(data / "validation.jsonl")
    inventory = set()
    for r in train_rows:
        inventory |= labels(read_gold(r["tree"]))
    model, tok = load_base(a.model)
    train_ex = [example(r) for r in train_rows]
    tgt_lens = [len(tok(e["target"] + "<|im_end|>", add_special_tokens=False)["input_ids"]) for e in train_ex]
    max_new = max(tgt_lens) + 64
    man = Path(a.model) / "download_manifest.json"
    if man.exists():
        m = json.load(open(man)); log(f"base model {m['repo']} revision {m['revision']}")
    log(f"model {a.model}; target tokens per tree: mean {sum(tgt_lens) / len(tgt_lens):.0f}, max {max(tgt_lens)}; max_new_tokens {max_new}")

    if a.mode == "decode":
        model = PeftModel.from_pretrained(model, a.adapter)
        rows = load(data / f"{a.part}.jsonl")
        t0 = time.time(); preds = decode(model, tok, [example(r) for r in rows], max_new, log=log)
        with open(out / f"qwen_{a.part}_predictions.jsonl", "w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps({"id": r["id"], **preds[r["id"]]}, ensure_ascii=False) + "\n")
        recs, s = score(rows, preds, inventory)
        log(report(f"Qwen {a.part} ({a.adapter})", s) + f"\n  decoding {time.time() - t0:.0f}s")
        return

    if a.limit:
        train_ex = train_ex[: a.limit]
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.enable_input_require_grads()
    cfg = LoraConfig(r=a.rank, lora_alpha=a.alpha, lora_dropout=a.dropout, bias="none", task_type="CAUSAL_LM",
                     target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"])
    model = get_peft_model(model, cfg)
    n_train = sum(p.numel() for p in model.parameters() if p.requires_grad)
    log(f"LoRA r={a.rank} alpha={a.alpha} dropout={a.dropout}; trainable parameters {n_train:,}")
    feats = []
    for e in train_ex:
        p = prompt_ids(tok, e["user"]); t = tok(e["target"] + "<|im_end|>", add_special_tokens=False)["input_ids"]
        feats.append((p + t, [-100] * len(p) + t))
    log(f"training sequences {len(feats)}; tokens per sequence: mean {sum(len(f[0]) for f in feats) / len(feats):.0f}, max {max(len(f[0]) for f in feats)}")
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=a.lr, weight_decay=0.0)
    steps_per_epoch = math.ceil(len(feats) / (a.micro * a.accum)) + 5
    sched = get_linear_schedule_with_warmup(opt, int(0.03 * steps_per_epoch * a.epochs), steps_per_epoch * a.epochs)
    history = []
    for ep in range(1, a.epochs + 1):
        model.train(); rng = random.Random(a.seed + ep)
        order = list(range(len(feats))); rng.shuffle(order)
        # group neighbours of similar length into micro-batches to limit padding
        chunks = [sorted(order[i:i + a.micro * 32], key=lambda k: len(feats[k][0])) for i in range(0, len(order), a.micro * 32)]
        micro = []
        for c in chunks:
            cur = []
            for k in c:
                tl = sum(1 for x in feats[k][1] if x != -100)
                if cur and (len(cur) == a.micro or (len(cur) + 1) * max(tl, cur_max) > a.budget):
                    micro.append(cur); cur = []
                cur_max = tl if not cur else max(cur_max, tl); cur.append(k)
            if cur:
                micro.append(cur)
        rng.shuffle(micro)
        seen = 0
        t0 = time.time(); run, n_run = 0.0, 0
        for m, mb in enumerate(micro, 1):
            # left padding, so that every tree ends at the last position; logits only for the tree tokens
            seqs = [feats[k][0] for k in mb]; tgts = [[x for x in feats[k][1] if x != -100] for k in mb]
            L = max(map(len, seqs)); K = max(map(len, tgts))
            ids = torch.tensor([[tok.pad_token_id] * (L - len(q)) + q for q in seqs], device=model.device)
            att = torch.tensor([[0] * (L - len(q)) + [1] * len(q) for q in seqs], device=model.device)
            pos = (att.cumsum(-1) - 1).clamp(min=0)
            lab = torch.tensor([[-100] * (K - len(t)) + t for t in tgts], device=model.device)
            logits = model(input_ids=ids, attention_mask=att, position_ids=pos, logits_to_keep=K + 1).logits[:, :-1].float()
            loss = torch.nn.functional.cross_entropy(logits.reshape(-1, logits.size(-1)), lab.reshape(-1), ignore_index=-100)
            (loss * len(mb) / (a.micro * a.accum)).backward(); run += loss.item(); n_run += 1
            seen += len(mb)
            if seen >= a.micro * a.accum or m == len(micro):
                seen = 0
                torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 1.0)
                opt.step(); sched.step(); opt.zero_grad(set_to_none=True)
            if m % 50 == 0:
                torch.cuda.empty_cache()
                log(f"epoch {ep} micro-batch {m}/{len(micro)} loss {run / n_run:.4f} ({time.time() - t0:.0f}s)"); run, n_run = 0.0, 0
        ad = out / f"epoch{ep}"; model.save_pretrained(ad)
        log(f"epoch {ep} done in {time.time() - t0:.0f}s; adapter saved to {ad}")
        t1 = time.time(); preds = decode(model, tok, [example(r) for r in val_rows], max_new)
        with open(out / f"qwen_validation_epoch{ep}_predictions.jsonl", "w", encoding="utf-8") as f:
            for r in val_rows:
                f.write(json.dumps({"id": r["id"], **preds[r["id"]]}, ensure_ascii=False) + "\n")
        _, s = score(val_rows, preds, inventory)
        history.append({"epoch": ep, "val_strict_F1": s["coarse"]["F1"], "val_exact": s["coarse"]["exact_pct"], "val_valid": s["valid_pct"]})
        log(report(f"Qwen validation, epoch {ep}", s) + f"\n  decoding {time.time() - t1:.0f}s")
    best = max(history, key=lambda h: h["val_strict_F1"])
    json.dump({"config": vars(a), "trainable_parameters": n_train, "history": history, "selected_epoch": best["epoch"]},
              open(out / "train_summary.json", "w"), indent=1)
    log(f"selected epoch by validation strict F1: {best['epoch']}")


if __name__ == "__main__":
    main()
