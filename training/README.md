# Training and decoding code

These are the scripts that produced the system outputs in `outputs/`. They read the files written by
`prepare_data.py` and score with `code/score.py`, the scorer of the paper.

## Set-up

```
pip install -r requirements.txt
python prepare_data.py
```

The neural parser is the Berkeley Neural Parser, version 0.2.0 (Kitaev and Klein, 2018; Kitaev et al., 2019). Download its
source from https://github.com/nikitakit/self-attentive-parser (tag v0.2.0) and place it in
`training/third_party/self-attentive-parser-master/`. `neural_parser.py` calls its training code unchanged, except that
checkpoints are selected with `code/score.py` instead of the compiled EVALB program.

## One command per system

| System of the paper | Command |
|---|---|
| PCFG, fixed split | `python pcfg.py work/split out/pcfg` |
| PCFG, cross-validation | `python pcfg_cv.py work` |
| Neural parser, CharLSTM, words | `python neural_parser.py work/split out/charlstm charlstm 42` |
| Neural parser, Glot500, words | `python neural_parser.py work/split out/glot500 pretrained:cis-lmu/glot500-base 42` |
| Sequence labeller, Glot500, words | `python sequence_labelling.py work/split out/seqlab 42` |
| Neural parser with gold tags | the same commands with `charlstm+pos` or `pretrained:cis-lmu/glot500-base+pos` |
| Cross-validation, neural | the same commands with `work/fold0` ... `fold4` as the data folder |
| Qwen3-1.7B, fine-tuned | `python qwen_finetune.py train --data work/split --out out/qwen`, then `decode` (see the script) |
| GPT-4.1, in-context | `python gpt41_in_context.py work/split out/gpt41` (needs `OPENAI_API_KEY`; about 3 US dollars) |
| Other seeds | the neural commands with 1 or 2 in place of 42 |
| Training sizes | the PCFG and neural commands with `work/curve/n300` ... `n1800` as the data folder |

Fine-tuning Glot500 can diverge. On the fixed split with gold tags, the run with seed 42 did: its validation F1 fell
from 70 to below 40 and did not recover. The paper reports seed 1 for this system and gives all three seeds; a run
whose validation F1 collapses in this way should be repeated with another seed.

Settings that are not on the command line are fixed in the scripts and listed in the appendix of the paper
(table "Configuration of the parsing systems"). The last argument of `neural_parser.py` is the random seed.

## What each script does

- `pcfg.py`, `pcfg_cv.py`: read a probabilistic grammar off the training trees (relative frequencies, no smoothing) and
  parse the gold tag sequence with NLTK's Viterbi parser. In cross-validation the grammar is read off the training and
  validation parts of a fold, because it needs no model selection.
- `neural_parser.py`: converts the trees (an empty category is recorded on the label of its parent and restored after
  parsing), trains, selects the checkpoint with the best validation F1, and parses the validation and test parts.
- `sequence_labelling.py`: parsing as sequence labelling (Gómez-Rodríguez and Vilares, 2018): every tree is turned into labels for its
  words without loss, Glot500 is fine-tuned to predict them, and the tree is rebuilt from the predicted labels.
- `qwen_finetune.py`: QLoRA fine-tuning and greedy decoding of Qwen3-1.7B; input: sentence and gold tags.
- `gpt41_in_context.py`: no fine-tuning. For each sentence it retrieves the training sentences with the most similar
  tag sequence, shows them with their trees, and checks the answer against the input only. The number of examples
  (10 or 40) is chosen on 60 validation sentences, and the test set is then decoded once with that configuration. This
  configuration was developed on validation data, but after an earlier one (10 examples, no conventions in the prompt, no
  check of the output) had been run on the test set; the output of the earlier one is
  `outputs/test_split/gpt41_first_configuration.jsonl`.

Every script writes one JSON line per sentence, `{"id": ..., "prediction": ...}`, which `code/score_outputs.py` scores.

The GPT-4.1 outputs in `outputs/` come from runs made before the last corrections of the trees: the examples were drawn from
the training trees as they then stood (56 of the 2,400 were corrected afterwards in more than spelling), and for 4 of the 150 test
sentences the words or tags shown to the model differ from the corrected ones. The outputs are scored against the corrected trees.
`gpt41_in_context.py` run on `data/treebank.csv` uses the corrected trees throughout.
