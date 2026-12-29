# Annotation scheme

This page summarizes the scheme of the treebank: the POS tagset, the phrase labels, the main bracketing conventions, and
three example trees. The paper gives the full account (Sections 4 and 5, Appendices C and D).

## Principles

- **Two layers.** Every token receives one POS tag; the tags are the preterminals of a Penn Treebank-style tree.
- **Enclitics stay on their hosts.** The ezafe, bound pronouns, postpositions, and the copula are not split off. A composite
  tag records them: `NN-TA` is a noun with the ezafe, `NN-DE-PRPB` a definite noun with a bound pronoun, `JJ-VBE` an
  adjective with the copula.
- **Subjects.** Overt subjects are labelled `NP-SUB`. A dropped subject is written `(NP-EMP (EMP ))`.
- **Verb phrases are layered.** Each argument or adjunct of the verb is attached in a `VP` layer of its own; complements and
  adjuncts are attached alike, and there are no function labels.
- **Coordination.** Coordinated phrases take the label of their conjuncts with the suffix `-C`, for example `NP-C → NP CC NP`.
- **Linked clauses.** `Sc` holds a first clause (`SR`) and a later clause (`SL`, or `SL-CC` when a conjunction introduces it).

## Example trees

**ئازاد جوان یاریدەکات.**  
*Azad plays well.* (entry 186)

```
(S
  (NP-SUB (NNP ئازاد))
  (VP
    (ADVP (RB جوان))
    (VP (VBI یاریدەکات)))
  (SENT .))
```

**من لە ماڵی هاوڕێکەمدا زۆرم خوارد.**  
*I ate a lot at my friend's house.* (entry 1597)

```
(S
  (NP-SUB (PRPS من))
  (VP
    (PP
      (IN لە)
      (NP-DT
        (NN-TA ماڵی)
        (NP-D (NN-DE-PX هاوڕێکەمدا))))
    (VP
      (ADVP (RB-PRPB زۆرم))
      (VBT خوارد)))
  (SENT .))
```

**بەریتانیا لە دژی ئەڵمانیا جەنگی ڕاگەیاند و جەنگ لە ساڵی 1918 كۆتاییهات.**  
*Britain declared war against Germany, and the war ended in 1918.* (entry 1214)

```
(S
  (Sc
    (SR
      (NP-SUB (NNP بەریتانیا))
      (VP
        (PP
          (IN لە)
          (NP
            (NN-TA دژی)
            (NP (NNP ئەڵمانیا))))
        (VP
          (NP (NN-PRPB جەنگی))
          (VBT ڕاگەیاند))))
    (SL-CC
      (CC و)
      (SL
        (NP-SUB (NN جەنگ))
        (VP
          (PP
            (IN لە)
            (NP (NN-TA ساڵی) (NUM 1918)))
          (VP (VBI كۆتاییهات)))))
    (SENT .)))
```

## POS tagset (80 documented tags)

The count is the number of tokens with the tag in `data/treebank.csv`. 11 tags of the list do not occur.

| No. | Tag | Description | Tokens |
|---:|---|---|---:|
| 1 | `NN` | Common Noun | 2,078 |
| 2 | `NN-PL` | Common Noun, Plural | 119 |
| 3 | `NN-PL-TA` | Common Noun, Plural, Ezafe | 109 |
| 4 | `NN-PX` | Common Noun, Postposition | 181 |
| 5 | `NN-PRPB` | Common Noun, Bound Pronoun | 425 |
| 6 | `NN-TA` | Common Noun, Ezafe | 2,032 |
| 7 | `NN-DE` | Definite Noun | 652 |
| 8 | `NN-DE-PX` | Definite Noun, Postposition | 75 |
| 9 | `NN-DE-PL` | Definite Noun, Plural | 457 |
| 10 | `NN-DE-PRPB` | Definite Noun, Bound Pronoun | 281 |
| 11 | `NN-DE-PLPB` | Definite Noun, Plural, Bound Pro | 70 |
| 12 | `NN-DE-TA` | Definite Noun, Ezafe | 5 |
| 13 | `NN-DE-VBE` | Definite Noun + Verb 'to be' | 11 |
| 14 | `NN-INDE` | Indefinite Noun | 414 |
| 15 | `NN-INDE-PRPB` | Indefinite Noun + Bound Pronoun | 72 |
| 16 | `NN-INDE-VBE` | Indefinite Noun + Verb 'to be' | 17 |
| 17 | `NN-VBE` | Common Noun + Verb 'to be' | 142 |
| 18 | `NNS` | Collective Noun | 4 |
| 19 | `NNP` | Proper Noun | 1,087 |
| 20 | `NNP-PRPB` | Proper Noun + Bound Pronoun | 38 |
| 21 | `NNP-TA` | Proper Noun, Ezafe | 57 |
| 22 | `NNP-VBE` | Proper Noun + Verb 'to be' | 23 |
| 23 | `PRPS` | Personal Pronoun | 312 |
| 24 | `PRPS-PRPB` | Personal Pronoun + Bound Pronoun | 22 |
| 25 | `PRPS-VBE` | Personal Pronoun + Verb 'to be' | 9 |
| 26 | `PRPR` | Reflexive Pronoun | 18 |
| 27 | `PRPR-PRPB` | Reflexive Pronoun + Bound Pronoun | 84 |
| 28 | `PRPR-PX` | Reflexive Pronoun, Postposition | 5 |
| 29 | `PRPR-VBE` | Reflexive Pronoun + Verb 'to be' | 1 |
| 30 | `PRPT` | Interrogative Pronoun | 10 |
| 31 | `PRPT-PRPB` | Interrogative Pronoun + Bound Pro | 0 |
| 32 | `PRPB-VBE` | Bound Pronoun + Verb 'to be' | 19 |
| 33 | `PRPT-VBE` | Interrogative Pronoun + Verb 'to be' | 2 |
| 34 | `PRPD` | Indefinite Pronoun | 40 |
| 35 | `PRPD-PRPB` | Indefinite Pronoun + Bound Pronoun | 26 |
| 36 | `PRPM` | Demonstrative Pronoun | 38 |
| 37 | `PRPM-PRPB` | Demonstrative Pronoun + Bound Pronoun | 5 |
| 38 | `PRPM-PX` | Demonstrative Pronoun, Postposition | 1 |
| 39 | `PRPM-VBE` | Demonstrative Pronoun + Verb 'to be' | 1 |
| 40 | `PRPP` | Possessive Pronoun | 5 |
| 41 | `PRPP-PRPB` | Possessive Pronoun + Bound Pronoun | 0 |
| 42 | `JJ` | Descriptive Adjective | 1,297 |
| 43 | `JJ-PRPB` | Descriptive Adjective + Bound Pro | 187 |
| 44 | `JJ-VBE` | Descriptive Adjective + Verb 'to be' | 175 |
| 45 | `JJD` | Demonstrative Adjective | 71 |
| 46 | `JJR` | Comparative Adjective | 31 |
| 47 | `JJR-PRPB` | Comparative Adjective + Bound Pronoun | 0 |
| 48 | `JJS` | Superlative Adjective | 38 |
| 49 | `JJS-PRPB` | Superlative Adjective + Bound Pronoun | 0 |
| 50 | `VBT` | Transitive Verb | 1,188 |
| 51 | `VBT-PRPB` | Transitive Verb + Bound Pronoun | 1,016 |
| 52 | `VBI` | Intransitive Verb | 384 |
| 53 | `VBI-PRPB` | Intransitive Verb + Bound Pronoun | 573 |
| 54 | `VBE` | Verb 'to be', Intransitive | 193 |
| 55 | `VBE-PRPB` | Verb 'to be' + Bound Pronoun | 95 |
| 56 | `VBIM` | Auxiliary Verb, Intransitive | 0 |
| 57 | `VBIM-PRPB` | Auxiliary Verb + Bound Pronoun | 2 |
| 58 | `INF` | Infinitive | 94 |
| 59 | `INF-PRPB` | Infinitive + Bound Pronoun | 17 |
| 60 | `INF-TA` | Infinitive, Ezafe | 298 |
| 61 | `AUXV` | Auxiliary (Modal) Verb | 64 |
| 62 | `RB` | Adverb | 713 |
| 63 | `RB-PRPB` | Adverb + Bound Pronoun | 17 |
| 64 | `RBR` | Place Adverb | 0 |
| 65 | `RBR-PRPB` | Place Adverb + Bound Pronoun | 0 |
| 66 | `RBS` | Descriptive Adverb | 0 |
| 67 | `RBS-PRPB` | Descriptive Adverb + Bound Pro | 0 |
| 68 | `IN` | Preposition | 1,692 |
| 69 | `PP` | Prepositional Phrase | 0 |
| 70 | `CC` | Coordinating Conjunction | 1,032 |
| 71 | `UH` | Emphatic Particle | 18 |
| 72 | `ADVBL` | Interjection | 0 |
| 73 | `ABR` | Abbreviation | 4 |
| 74 | `NUM` | Numeral | 56 |
| 75 | `CNUM` | Cardinal Number | 236 |
| 76 | `FW` | Foreign Word | 3 |
| 77 | `PUNC` | Punctuation | 21 |
| 78 | `SENT` | Sentence-break Punctuation | 3,000 |
| 79 | `SYM` | Symbol | 2 |
| 80 | `COMMA` | Comma | 719 |

In addition, 31 tag strings outside the list occur (367 tokens, 1.6%). A tag is a
base category followed by features from the closed set `DE`, `INDE`, `PL`, `TA`, `PX`, `PRPB`, `VBE`. The further strings fall
into four classes:

| Class | Strings | Tokens | Tag strings |
|---|---:|---:|---|
| bound pronoun written -PB instead of -PRPB | 4 | 91 | `NN-DE-PB` (69), `JJ-VBE-PB` (19), `NN-DE-PB-VBE` (2), `NN-DE-PL-PB` (1) |
| combination of a listed base tag with listed features | 21 | 219 | `NN-DE-PL-TA` (45), `NNP-PX` (38), `NN-DE-PL-PRPB` (21), `NN-DE-PL-PX` (18), `IN-PRPB` (15), `NN-INDE-TA` (15), `JJ-PX` (14), `INF-VBE` (11), `JJR-VBE` (10), `CNUM-TA` (5), `JJ-TA` (5), `CNUM-PRPB` (5), `RB-VBE` (4), `NN-DE-PRPB-PX` (3), `NN-DE-PL-VBE` (2), `NN-DE-PL-PRPB-PX` (2), `NUM-PX` (2), `PRPD-TA` (1), `NN-INDE-PX` (1), `PRPS-TA` (1), `NN-PL-VBE` (1) |
| tag outside the list | 4 | 52 | `RBF` (26), `AUXW` (18), `OPBR` (4), `CLBR` (4) |
| irregular string | 2 | 5 | `VBE-RB` (3), `VBT-PRPS` (2) |

The trees keep these strings as annotated: renaming a tag or merging two spellings is a decision about the tagset, not
the correction of a typing error. `data/tag_strings.csv` gives every string with its class and its frequency.

## Phrase labels

The count is the number of nodes with the label in `data/treebank.csv`.

| Label | Description | Nodes |
|---|---|---:|
| `S` | Sentence (clause) | 3,000 |
| `Sc` | Group of linked clauses | 754 |
| `SR` | First of several linked clauses | 776 |
| `SR-CC` | Conjunction followed by a clause (SR) | 288 |
| `SL` | Later clause among linked clauses | 781 |
| `SL-CC` | Conjunction followed by a later clause (SL) | 314 |
| `STH` | Third of several linked clauses | 5 |
| `STH-CC` | Conjunction followed by a third clause (STH) | 4 |
| `IP` | Sequence of clauses that share a preceding subject | 3 |
| `SP` | Subordinate clause embedded in a verb phrase | 101 |
| `SPI` | Subordinate clause introduced by a prepositional phrase | 2 |
| `NP` | Noun phrase | 4,342 |
| `NP-SUB` | Overt subject noun phrase | 2,771 |
| `NP-EMP` | Empty (dropped) subject; dominates the empty leaf EMP | 909 |
| `NP-D` | Noun phrase headed by a definite or indefinite noun | 1,459 |
| `NP-DT` | Definite or indefinite noun phrase whose head carries the ezafe | 103 |
| `NP-TA` | Noun phrase ending in an ezafe-marked noun or numeral | 11 |
| `NP-PS` | Possessive noun phrase with a dropped pronominal possessor | 1 |
| `NP-COMP` | Compound of nouns forming a title (e.g., `Professor Doctor') | 5 |
| `NP-C` | Coordinated noun phrases | 169 |
| `VP` | Verb phrase | 6,966 |
| `VP-P` | Verb phrase followed by a comma | 34 |
| `VP-C` | Coordinated verb phrases | 26 |
| `VPCL` | Coordinated verb phrases forming the predicate of a clause | 2 |
| `PP` | Prepositional phrase | 1,669 |
| `PP-C` | Coordinated prepositional phrases | 1 |
| `AVP` | Adjective phrase | 1,269 |
| `AVP-C` | Coordinated adjective phrases | 32 |
| `ADVP` | Adverb phrase | 590 |
| `ADVP-C` | Coordinated adverb phrases | 1 |
| `UHP` | Phrase headed by an emphatic particle (UH) | 3 |
| `INF-C` | Coordinated infinitives | 1 |
| `CNUM` | Complex numeral: numerals combined by coordination or modification (also used as a POS tag) | 18 |
| `NUMD` | Numeric date (number, separator, number, separator, number) | 1 |
