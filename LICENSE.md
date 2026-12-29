# Licences

## What the licences cover

- **Annotations and documentation** (the tags, the trees, the agreement sample, the grammar, the documents in `docs/`):
  CC BY-NC-SA 4.0.
- **Code** in `code/` and `training/`: MIT licence.
- The LoRA adapter in `models/` follows the Apache 2.0 licence of its base model, Qwen3-1.7B.

These licences cover the authors' own work. They grant no rights in the source sentences.

## The source sentences

- **Syntax core (1,000 sentences):** the authors' own text, or short cited examples from four published studies.
- **Wikipedia (250 sentences):** CC BY-SA 4.0, the licence of the source; trees over these sentences follow it.
- **News (1,750 sentences):** the sentences remain the property of their publishers (rudaw.net, kurdistan24.net,
  peyam.net, kurdsat.tv). The pages are freely accessible.
  The sentences are included under the copyright law of the Kurdistan Region (Law No. 17 of 2012), which excludes daily
  news that has been published or broadcast from protection (Art. 5) and permits quoting passages of a published work for
  explanation, discussion, criticism, education, or testing, to the extent that the purpose justifies and with the work
  and its author named (Art. 22). The treebank quotes single sentences in order to analyse them linguistically, to test
  parsers, and to teach, which the authors read as falling within these purposes. The sentences are included as single,
  edited sentences, without their articles, for non-commercial research, and the four sites are named as the sources.

## Removal

A publisher can ask for the removal of any sentence. The sentence is then removed, and the change is recorded in
`data/correction_log.csv`.

This is an anonymous copy for peer review.
