# Central Kurdish Constituency Treebank

> Anonymous copy for peer review. It accompanies the submission *A Constituency Treebank for Central Kurdish: Annotation,
> Reliability, and Parsing Baselines*. Author information has been removed.

To our knowledge, this is the first constituency treebank for Central Kurdish: 3,000 sentences in Arabic script with
part-of-speech tags and Penn Treebank-style phrase structure. Experts built every tree in a workflow in which a chart
parser proposed candidates, an independent second annotator re-annotated 400 sentences, and eight parsing systems give
baselines for future work. This repository holds the trees, the agreement sample, the grammar, the data splits, the
outputs of all systems, the code for training and scoring, and two of the trained models.

**One dataset.** `data/treebank.csv` is the only version of the trees. The statistics and the scores of the paper are
computed on this file; the agreement study and the GPT-4.1 runs were made before the last corrections of the trees, and the GPT-4.1 outputs are
scored against the corrected trees. One command recomputes the corpus counts, the agreement
figures and the parsing scores from the files of this repository (Python 3.8 or later, standard library only):

```
python code/reproduce.py
```

## Overview

| | |
|---|---|
| Language | Central Kurdish, Arabic script |
| Entries | 3,000 sentences (2,892 distinct) |
| Size | 18,800 words; 22,550 tokens with punctuation; 6.3 words per sentence on average |
| POS layer | 80 documented tags; `docs/annotation_scheme.md` compares the list with the tags in the trees. The ezafe, bound pronouns, postpositions, and the copula are encoded in composite tags |
| Phrase structure | Penn Treebank-style brackets, layered verb phrases, an empty category for dropped subjects |
| Annotation | POS tags by one annotator and reviewed by a second; trees selected, corrected, or built by a syntax expert from the candidates of a chart parser |
| Grammar | 442 context-free rules that proposed the candidates |
| Agreement (400 sentences) | POS 97.24% (Cohen's kappa 0.971); labelled constituent F1 96.51; identical trees 57.75% |
| Baselines | a PCFG, neural parsers of two kinds (chart parsing, sequence labelling), a fine-tuned open-weights LLM, and GPT-4.1 with in-context examples |
| Best results | 88.47 F1 in five-fold cross-validation from words alone; 88.68 F1 on the test split with gold POS tags |

## Repository contents

```
data/         the treebank, the log of corrections, repeated entries, tag strings with their class, the fixed split,
              the cross-validation folds, the order of the training subsets
docs/         the annotation scheme (tagset, phrase labels, conventions, example trees) and the data statement
grammar/      the 442 rules of the annotation grammar
agreement/    the 400-sentence agreement sample: both annotations, the adjudication decisions, the adjudicated trees
outputs/      the output of every system: test split, cross-validation, further seeds, training sizes
models/       the induced PCFG and the LoRA adapter of the fine-tuned LLM
code/         validation, corpus statistics, the scorer, the agreement scorer, the comparison with EVALB, reproduce.py
training/     the training and decoding scripts of all systems, with the software versions
SHA256SUMS    checksums of all files in data/, grammar/, agreement/ and outputs/
```

## 1. The treebank

`data/treebank.csv` has one row per sentence: `dataset_id`, `sentence`, `parse_tree` (Penn-style brackets, POS tags as
preterminals), and `duplicate_group`. Empty categories are written `(NP-EMP (EMP ))`. A leaf may hold several words
when a compound verb carries one tag. The sentence string is the word sequence of the tree.

### 1.1 Sources

The corpus consists of single sentences, not complete articles.

| Part | Sentences | Origin |
|---|---:|---|
| Syntax core | 1,000 | Example sentences from four published studies of Kurdish syntax, and sentences that Kurdish syntax experts adapted or wrote on the same patterns. The paper cites the four studies. |
| News | 1,750 | Headlines and single sentences from four Kurdish news sites: politics (500), sports, economics, literature, health, and culture (250 each) |
| Encyclopedia | 250 | Sentences on history from Wikipedia |

The experts set a ratio of about 40:35:25 of simple, compound, and complex sentences for every source, so the corpus
covers coordination and subordination; these quotas are planned figures, not measured frequencies. In all parts, the
experts corrected spelling and grammar and rephrased sentences where needed. The syntax core should be read as
constructed examples, not as attested text. [`docs/data_statement.md`](docs/data_statement.md) describes the sources, the
annotation, the licences, and the limits in one place.

### 1.2 How the trees were made

1. **Guidelines.** Written guidelines for the POS tags, the phrase labels, bracketing, empty categories, and ambiguous
   constructions were tested on a pilot of 500 sentences and revised.
2. **POS tagging.** One annotator tagged every word; a second, experienced linguist reviewed the whole layer.
3. **Bracketing.** A chart parser with a hand-written grammar proposed the trees that the grammar licenses. A syntax expert
   selected the tree that matched the sentence, corrected it, or built the tree by hand. No tree was accepted automatically.
4. **Quality control.** Disagreements were resolved against the guidelines.

The grammar licenses 1,634 of the finished trees in full (54.5%) and returns at least one candidate for 2,832 sentences
(94.4%), so the expert's decision, not the grammar, determined the trees: 1,366 trees use a production that the grammar
does not contain.

### 1.3 Annotation scheme

[`docs/annotation_scheme.md`](docs/annotation_scheme.md) lists the 80 documented tags and the phrase labels with their
frequencies, classifies the tag strings outside the list, states the main conventions, and shows example trees. A tree
looks as follows:

```
(S
  (NP-SUB (NNP ئازاد))
  (VP
    (ADVP (RB جوان))
    (VP (VBI یاریدەکات)))
  (SENT .))
```

*ئازاد جوان یاریدەکات.* 'Azad plays well.'

### 1.4 Figures

| | |
|---|---:|
| Verb phrases (`VP`), layered | 6,966 |
| Noun phrases (`NP`) | 4,342 |
| Subject phrases (`NP-SUB`) | 2,771 |
| Dropped subjects (`NP-EMP`) | 909 |
| Prepositional phrases (`PP`) | 1,669 |
| Word forms | 6,476 |
| Word–tag pairs | 7,288 |

72.3% of the sentences have a single clause, 26.0% have linked clauses, and 1.6% have only an embedded
subordinate clause. `python code/corpus_statistics.py` prints the counts of this page.

### 1.5 Reliability

A second linguist annotated 400 sentences from the raw text and the guidelines, without access to the existing tags or
trees. An adjudicator then decided every disagreement.

| | Treebank vs. second annotator | Treebank vs. adjudicated | Second annotator vs. adjudicated |
|---|---:|---:|---:|
| POS agreement (%) | 97.24 | 98.90 | 98.35 |
| Cohen's kappa (POS) | 0.971 | 0.988 | 0.982 |
| Labelled constituent F1 | 96.51 | 98.59 | 97.92 |
| Unlabelled constituent F1 | 98.64 | 99.29 | 99.34 |
| Identical trees (%) | 57.75 | 83.50 | 74.25 |

The first column is the reliability estimate. Its 95% bootstrap intervals over the 400 sentences are 96.6–97.8 (POS),
0.964–0.977 (kappa), 95.8–97.2 (labelled F1), and 53.0–62.5 (identical trees). `python code/score_agreement.py` prints
the table and the intervals from the files in `agreement/`, which hold the three annotations as they were compared,
before the corrections of section 1.6. In `adjudication_decisions.csv` and `sample_adjudicated.csv`, `A1` stands for the
treebank annotation and `B` for the second annotation.

### 1.6 Validation and corrections

`code/validate.py` checks every entry: the tree is one well-formed bracketing with root `S`, every tag has a word, tag
labels have the form of the tagset, the tree ends with a final punctuation mark, and the sentence string equals the
words of the tree. All 3,000 entries pass.

The trees were checked and corrected before the experiments. Unbalanced brackets were repaired in 131 trees, and two
malformed trees were corrected by hand. In 123 trees, typing errors were removed, dropped subjects and copulas were
given the notation of the guidelines, and four trees that lacked words of their sentence were completed.
`data/correction_log.csv` lists every change.
108 groups of entries have the same words; the column `duplicate_group` marks them, and the cross-validation folds
keep each group on one side.

## 2. Evaluation

Standard scores follow the PARSEVAL measures: labels are compared up to the first hyphen, and punctuation and empty
categories are ignored. Full scores compare complete labels and count empty categories. An output that is not one
well-formed tree over exactly the input words counts as wrong in every score.

**The scorer and EVALB.** `code/score.py` was checked against the compiled EVALB program with the parameter file
`code/evalb_kurdish.prm`. For all 13 system outputs (the test split and the outputs pooled over the folds),
precision, recall, F1, and exact match are identical to two decimals on the 13,275 valid outputs that EVALB accepts.
EVALB rejects 11 further valid outputs, in which a system gave a punctuation tag to a word or the reverse; our scorer
keeps them. `code/compare_with_evalb.py` repeats the comparison.

### Part 1: fixed split (2,400 training, 445 validation, 150 test sentences)

No test sentence, and no sentence with the same words, is in the training or validation data.

| System | Input | Valid outputs | F1 (95% interval) | Exact match | Full F1 | Full exact match |
|---|---|---:|---:|---:|---:|---:|
| Neural parser, CharLSTM | words | 150 | 80.39 (77.4–83.3) | 36.7 | 76.15 | 33.3 |
| Neural parser, Glot500 | words | 150 | 85.18 (82.7–87.6) | 35.3 | 81.53 | 30.0 |
| Sequence labeller, Glot500 | words | 150 | 80.33 (77.4–83.1) | 33.3 | 76.81 | 30.0 |
| PCFG | gold POS | 148 | 80.87 (78.0–83.7) | 26.7 | 76.60 | 25.3 |
| Neural parser, CharLSTM | words, gold POS | 149 | 85.00 (82.3–87.6) | 42.0 | 81.55 | 38.7 |
| Neural parser, Glot500 | words, gold POS | 149 | **88.68** (86.2–91.0) | **46.7** | **84.98** | **42.0** |
| Qwen3-1.7B, fine-tuned | words, gold POS | 138 | 75.68 (71.5–79.8) | 36.0 | 72.47 | 33.3 |
| GPT-4.1, 40 in-context examples | words, gold POS | 144 | 83.39 (80.1–86.5) | 40.7 | 80.40 | 38.0 |

The neural parser uses seed 42, except Glot500 with gold tags, whose training with seed 42 diverged: seed 1 is reported (Part 4).

GPT-4.1 was run before the last corrections of the trees; its stored outputs are scored against the corrected trees. For 4 of the 150 test sentences, the words or tags shown to the model differ from the corrected ones (see the paper, Appendix G).

### Part 2: five-fold cross-validation (all 3,000 sentences)

Each fold has 2,160 training, 240 validation, and 600 test sentences. Repeated sentences stay on one side. The scores are
means over the five folds with their standard deviation.

| System | Input | F1 | Exact match | Full F1 |
|---|---|---:|---:|---:|
| Neural parser, CharLSTM | words | 82.75 ± 0.32 | 31.4 ± 0.5 | 79.77 |
| Neural parser, Glot500 | words | **88.47 ± 0.69** | **39.7 ± 2.3** | **85.89** |
| Sequence labeller, Glot500 | words | 84.40 ± 0.47 | 33.2 ± 1.5 | 81.64 |
| PCFG | gold POS | 82.77 ± 0.76 | 32.1 ± 3.1 | 78.85 |

### Part 3: beyond the test set

The test split has only 150 sentences, and earlier experiments had used it. The first score below does not rest on these
sentences, and the second does not rest on the treebank's own annotation.

**Sentences outside the test split.** In cross-validation, these 2,850 sentences give:

| System | Input | F1 (95% interval) | Exact match |
|---|---|---:|---:|
| Neural parser, CharLSTM | words | 82.95 (82.3–83.6) | 31.6 |
| Neural parser, Glot500 | words | **88.61** (88.1–89.1) | 40.1 |
| Sequence labeller, Glot500 | words | 84.63 (84.0–85.2) | 33.5 |
| PCFG | gold POS | 82.79 (82.1–83.4) | 32.0 |

**An independent annotation.** The second annotator of the agreement sample worked without the parser, the grammar, or
the existing trees. The cross-validation outputs for these 391 sentences, scored against each annotation (F1):

| System | Treebank annotation | Second annotation, independent | Adjudicated trees |
|---|---:|---:|---:|
| Neural parser, CharLSTM | 83.15 | 82.31 | 82.77 |
| Neural parser, Glot500 | 89.20 | **88.33** | 88.87 |
| Sequence labeller, Glot500 | 84.73 | 83.99 | 84.52 |
| PCFG | 84.34 | 83.56 | 84.02 |

The two annotations agree with each other at 98.78 on the same measure. Of the 391 sentences,
21 are test sentences of the split or copies of them; without these, the scores against the second annotation are 82.71
(CharLSTM), 88.60 (Glot500), 84.52 (sequence labeller), and 83.47 (PCFG).

**Two forms of clause attachment.** A later clause is attached inside `Sc` in 348 sentences and under `S` in 424. The script
`clause_attachment.py` converts trees and outputs to one form. With every later clause inside `Sc`, F1 in cross-validation is
83.40 (CharLSTM), 89.06 (Glot500), and 83.94 (PCFG); with every later clause under `S`, 83.31, 88.97, and 83.86.

### Part 4: random seeds and training size

**Random seeds.** The neural parser on words was trained with three seeds (42, 1, 2) on the fixed split. Seed 42 is the
run of Part 1.

| Parser | F1 of each run | F1 | Exact match | Full F1 |
|---|---|---:|---:|---:|
| Neural parser, CharLSTM | 80.39 / 79.56 / 77.71 | 79.22 ± 1.37 | 31.8 ± 5.4 | 75.00 |
| Neural parser, Glot500 | 85.18 / 85.44 / 85.94 | 85.52 ± 0.38 | 34.4 ± 2.1 | 81.72 |

**Glot500 with gold tags.** This parser was trained with the same three seeds. Training with seed 42 diverged: its validation F1 fell from 70.0 to 27.4 and did not recover.
Part 1 therefore reports seed 1; the choice was made on the validation data.

| Seed | Best validation F1 | Test F1 | Exact match | Full F1 | |
|---:|---:|---:|---:|---:|---|
| 42 | 70.00 | 68.10 | 10.7 | 63.12 | diverged |
| 1 | 92.16 | 88.68 | 46.7 | 84.98 | reported in Part 1 |
| 2 | 92.14 | 87.53 | 44.0 | 84.55 |  |

**Training size.** The same systems trained on nested subsets of the 2,400 training sentences of the fixed split
(seed 42; validation and test data unchanged). Standard F1 / exact match on the 150 test sentences:

| Training sentences | PCFG, gold POS | CharLSTM, words | Glot500, words |
|---:|---:|---:|---:|
| 300 | 73.49 / 22.7 | 64.51 / 14.0 | 80.32 / 28.0 |
| 600 | 77.70 / 25.3 | 71.18 / 21.3 | 82.41 / 26.7 |
| 1,200 | 78.57 / 26.7 | 74.02 / 20.0 | 84.94 / 30.7 |
| 1,800 | 79.68 / 26.0 | 77.69 / 28.0 | 84.54 / 32.7 |
| 2,400 | 80.87 / 26.7 | 80.39 / 36.7 | 85.18 / 35.3 |

### Reproducing the scores

```
python code/reproduce.py                                                    # everything below, in one run
python code/validate.py
python code/corpus_statistics.py
python code/score_agreement.py
python code/score_outputs.py outputs/test_split/glot500.jsonl
python code/score_outputs.py outputs/cross_validation/glot500_fold0.jsonl --fold 0
python code/score_outputs.py outputs/seeds/glot500_seed1.jsonl
python code/score_outputs.py outputs/learning_curve/glot500_n300.jsonl --train-size 300
python code/evaluate_beyond_test_set.py
python code/clause_attachment.py                                            # add --under-s for the opposite form
python code/compare_with_evalb.py path/to/evalb                             # needs the compiled EVALB program
```

The names of the output files follow the tables: `charlstm`, `glot500`, `seqlab`, `pcfg`, `charlstm_goldpos`, `glot500_goldpos`, `qwen3`, `gpt41`, and `gpt41_first_configuration`, an earlier GPT-4.1
configuration that the paper reports in its appendix.

## 3. Training code

[`training/`](training/README.md) holds the scripts that produced the outputs, one command per system, with the software
versions. The neural parser needs the source of the Berkeley Neural Parser; the GPT-4.1 script needs an API key.

## 4. Models

`models/` holds the induced PCFG and the LoRA adapter of the fine-tuned Qwen3-1.7B. The checkpoints of the neural
parsers are too large for this repository; their outputs are in `outputs/`. See [`models/README.md`](models/README.md).

## Limits

The treebank is a modest starting resource of short, edited sentences. A third of them are examples taken from or
modelled on syntax studies. The test set has 150 sentences and had been used in earlier experiments. This copy
has no column that names the source of each entry. The paper discusses these limits.

## Licences and sources

Our licences cover our own work: annotations and documentation are under CC BY-NC-SA 4.0 and code under the MIT licence.
They grant no rights in the source sentences. Trees over Wikipedia sentences follow CC BY-SA 4.0. News sentences remain
the property of their publishers; they are included as
single, edited sentences for non-commercial research under the quotation and daily-news provisions of the copyright law
of the Kurdistan Region (Law No. 17 of 2012, Art. 5 and 22), and we remove any sentence at a publisher's request. See
[`LICENSE.md`](LICENSE.md).
