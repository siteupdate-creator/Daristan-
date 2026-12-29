# Data statement

This page describes the treebank as a dataset: what it contains, how it was made, what may be done with it, and where
its limits are. The paper gives the full account.

## What it is

3,000 Central Kurdish sentences in Arabic script (modern written language), each with part-of-speech tags and a
constituency tree. The sentences are single sentences, not running text.

| Part | Sentences | Origin | Rights in the sentences |
|---|---:|---|---|
| Syntax core | 1,000 | Examples from four published studies of Kurdish syntax (cited in the paper), and sentences that Kurdish syntax experts adapted or wrote on the same patterns. Which sentences are verbatim was not recorded. | Our own text, or short cited examples from scholarly works |
| News | 1,750 | Headlines and single sentences from four Kurdish news sites (rudaw.net, kurdistan24.net, peyam.net, kurdsat.tv), corrected and partly rephrased by the experts | Property of the publishers; the pages are freely accessible. Included under the copyright law of the Kurdistan Region (see "Licences and their scope") |
| Encyclopedia | 250 | Sentences on history from Wikipedia, edited | CC BY-SA 4.0, the licence of the source |

This copy has no column that names the source of each entry.

## How it was made

- **Selection.** Experts selected the sentences to quotas (about 40% simple, 35% compound, 25% complex sentences per
  source), corrected spelling and grammar, and rephrased sentences where needed. Rejected sentences were not recorded,
  so a selection in favour of sentences that suit the annotation scheme cannot be ruled out.
- **Annotation.** POS tags by one annotator, reviewed by a second linguist. Trees selected, corrected, or built by a
  syntax expert from the candidates of a chart parser with a hand-written grammar of 442 rules.
- **Reliability.** An independent linguist annotated 400 sentences again; a third linguist adjudicated the
  differences. Before adjudication: POS agreement 97.24%, labelled constituent F1 96.51, identical trees 57.75%.
- **People.** All annotators are linguists and took part voluntarily and without payment. No personal data about
  them is part of the dataset. The sentences contain no private information.

## One dataset

`data/treebank.csv` is the only version of the trees: the statistics and the scores of the paper are computed on
it; the agreement study and the GPT-4.1 runs were made before the last corrections of the trees, and the GPT-4.1 outputs are
scored against the corrected trees. Every change made to a tree after annotation is in `data/correction_log.csv`. `SHA256SUMS` lists the checksum of
every data file.

## Licences and their scope

- Our annotations (tags and trees) and documentation: CC BY-NC-SA 4.0. Our code: MIT.
- These licences cover our own work. They grant no rights in the source sentences.
- Trees over Wikipedia sentences follow CC BY-SA 4.0, with attribution to Wikipedia.
- News sentences are included under the copyright law of the Kurdistan Region (Law No. 17 of 2012), which excludes
  daily news that has been published or broadcast from protection (Art. 5) and permits quoting passages of a published
  work for explanation, discussion, criticism, education, or testing, to the extent that the purpose justifies and with
  the work and its author named (Art. 22). The treebank quotes single sentences in order to analyse them linguistically,
  to test parsers, and to teach, which the authors read as falling within these purposes. The use is non-commercial linguistic research; the amount
  is small (headlines and single sentences); the sentences were edited and are stored without their articles, so no
  article can be reconstructed; and the four sites are named as the sources.
- **Removal.** A publisher can ask for the removal of any sentence; it is then removed, and the change is recorded
  in the log.

## Intended use and limits

Intended for research on Central Kurdish syntax, for training and testing parsers and taggers, and for teaching.

- The sentences are short (6.3 words on average) and edited; a third of them are constructed examples.
- Frequencies in the treebank follow the selection quotas and are not frequencies of the language.
- Other varieties of Kurdish, spoken language, and whole documents are not represented.
- The test split has 150 sentences and had been used in earlier experiments.
- Parsers trained on this data make errors, which the paper documents; their output should not be used unchecked.
