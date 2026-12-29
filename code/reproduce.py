"""One command for the figures of the paper that can be recomputed from this repository.

Usage: python reproduce.py            (Python 3.8 or later, standard library only; a few minutes)

It runs, in this order: the validator of the treebank file; the corpus statistics; the agreement figures; the parsing
scores of every system output (fixed split, cross-validation, further seeds, training sizes); and the evaluation
beyond the test set, with the two forms of clause attachment.
"""
import statistics as st
import subprocess, sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import score as S
import score_outputs as O

OUT = HERE.parent / "outputs"
SPLIT = ("charlstm", "glot500", "seqlab", "pcfg", "charlstm_goldpos", "glot500_goldpos", "qwen3", "gpt41")


def run(script):
    print(f"\n{'=' * 100}\n{script}\n{'=' * 100}", flush=True)
    subprocess.run([sys.executable, str(HERE / script)], check=False)


def row(name, recs, boot=10000):
    s = S.summarize(recs, boot=boot); lo, hi = s["coarse"]["F1_ci"]
    print(f"  {name:36} valid {s['valid']:4}/{s['n']:<4}  F1 {s['coarse']['F1']:.2f} ({lo:.1f}-{hi:.1f})  EM {s['coarse']['exact_pct']:.1f}  "
          f"full F1 {s['full_emp']['F1']:.2f}  full EM {s['full_emp']['exact_pct']:.1f}", flush=True)
    return s


def mean_sd(name, runs):
    f = [s["coarse"]["F1"] for s in runs]; e = [s["coarse"]["exact_pct"] for s in runs]; u = [s["full_emp"]["F1"] for s in runs]
    sd = lambda v: st.stdev(v) if len(v) > 1 else 0.0
    print(f"  {name:36} runs {len(runs)}  F1 {st.mean(f):.2f} +- {sd(f):.2f}  EM {st.mean(e):.1f} +- {sd(e):.1f}  full F1 {st.mean(u):.2f}")


if __name__ == "__main__":
    run("validate.py"); run("corpus_statistics.py"); run("score_agreement.py")
    print(f"\n{'=' * 100}\nparsing scores\n{'=' * 100}")
    print("Fixed split (150 test sentences)")
    for name in SPLIT + ("gpt41_first_configuration",):
        f = OUT / "test_split" / f"{name}.jsonl"
        if f.exists():
            row(name, O.records(f))
    print("Cross-validation (five folds of 600 sentences; mean and standard deviation over folds)")
    for name in ("charlstm", "glot500", "seqlab", "pcfg"):
        mean_sd(name, [S.summarize(O.records(OUT / "cross_validation" / f"{name}_fold{k}.jsonl", fold=k), boot=10) for k in range(5)])
    if (OUT / "seeds").exists():
        print("Seeds on the fixed split (seed 42 is the run of the main table)")
        for name in ("charlstm", "glot500"):
            files = [OUT / "test_split" / f"{name}.jsonl"] + sorted((OUT / "seeds").glob(f"{name}_seed*.jsonl"))
            if len(files) > 1:
                mean_sd(name, [S.summarize(O.records(f), boot=10) for f in files])
        for f in sorted((OUT / "seeds").glob("glot500_goldpos_seed*.jsonl")):      # one of these runs diverged in training (see the README)
            row(f.stem, O.records(f))
    if (OUT / "learning_curve").exists():
        print("Training size (fixed split; 2,400 is the run of the main table)")
        for name in ("pcfg", "charlstm", "glot500"):
            for n in (300, 600, 1200, 1800):
                f = OUT / "learning_curve" / f"{name}_n{n}.jsonl"
                if f.exists():
                    row(f"{name}, {n} training sentences", O.records(f, train_size=n), boot=1000)
    run("evaluate_beyond_test_set.py"); run("clause_attachment.py")
