---
library_name: scikit-learn
tags:
- text-classification
- arxiv
- tf-idf
---

# Signal Desk TF-IDF classifier

## Model

TF-IDF word unigrams and bigrams with a logistic-regression classifier. The
classifier predicts one of four arXiv primary categories: `cs.AI`, `cs.CL`,
`cs.CV`, or `cs.LG`.

## Training and evaluation

The model was selected by validation macro-F1 from a fixed-seed 70/15/15 split
of 2,000 abstracts. The held-out shifted set contains 200 abstracts from an
earlier period and was excluded from training and model selection. See the
project README for measured results and the exact split dates.

## Intended use and limitations

This is an educational demonstration for short research abstracts. Categories
overlap, the dataset is small, and confidence values are not calibrated. The
model should not be used for high-stakes decisions.

## Data

Texts were collected from the public arXiv API and labeled by primary category.
The project keeps a collection script and record identifiers. Redistribution
of article text depends on the applicable submission license; check those
licenses before redistributing a text corpus.
