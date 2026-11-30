# The Signal Desk

An NLP capstone that classifies research abstracts into arXiv primary
categories and compares three model families under a time-based distribution
shift.

## Results

All models used the same fixed-seed split: 1,400 train, 300 validation, and 300
original test abstracts. The separate shifted set has 200 earlier abstracts
and was not used for training or model selection. Macro-F1 is the primary
metric.

| Model | Validation macro-F1 | Original test macro-F1 | Shifted test macro-F1 | Change on shift |
|---|---:|---:|---:|---:|
| TF-IDF + logistic regression | 0.699 | 0.682 | 0.615 | -0.066 |
| BiLSTM (PyTorch) | 0.553 | 0.499 | 0.471 | -0.028 |
| Fine-tuned DistilBERT | 0.689 | 0.680 | 0.661 | -0.019 |

The TF-IDF model was selected as the demo model using validation macro-F1
(0.699); the test sets were not used to select it. Fine-tuned DistilBERT scored
best on the shifted test set (0.661).

The TF-IDF baseline dropped the most, by 0.066 macro-F1, on the shifted test set.
The main sample covers November 2-27, 2026, while the shifted sample covers December 7-31, 2020; older wording and terminology may weaken sparse lexical matching.
DistilBERT had the smallest drop (0.019) and the highest shifted score, consistent with more stable contextual representations on this sample.
The BiLSTM started from random embeddings and scored lower overall, despite a smaller absolute drop than TF-IDF.

## Dataset

The collection script queries the public arXiv API and uses the source-provided
primary category as the label. The classes are `cs.AI`, `cs.CL`, `cs.CV`, and
`cs.LG`. It collected 500 main abstracts per class and 50 shifted abstracts per
class. The main query window is 2022-2026; the shifted query window is
2018-2020. API results are sorted by submission date, and seed 42 selects
random samples from the returned candidates. The observed dates are narrower:
2026-11-02 to 2026-11-27 for main data and 2020-12-07 to 2020-12-31 for shifted
data. The comparison is therefore a time shift on the same source, not a
cross-publisher test.

The local CSV is excluded from Git. The project includes the collection script
and source notes so the data can be collected locally. The collector stores no
author names, usernames, or email addresses. arXiv states that e-print
redistribution requires permission from the relevant copyright holder; review
the individual submission licenses before redistributing the CSV. See the
[arXiv API terms](https://info.arxiv.org/help/api/tou.html),
[license information](https://info.arxiv.org/help/license/index.html), and
[API manual](https://info.arxiv.org/help/api/user-manual.html).

## Setup and run

Use Python 3.11 or newer. Install the packages in `requirements.txt` in an
environment with a PyTorch build appropriate for your hardware. The fine-tuned
DistilBERT base checkpoint is downloaded from Hugging Face on first use.

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python scripts/collect_arxiv.py
python scripts/prepare_data.py
python scripts/train_classical.py
python scripts/train_lstm.py
python scripts/train_transformer.py
python scripts/summarize_results.py
```

Run `notebooks/signal_desk_analysis.ipynb` after those steps to inspect class
counts, the model comparison, the confusion matrix, and ten best-model errors.
The analysis notebook contains one-line hypotheses for the selected examples.

Run the local Gradio app after training with `python app.py`. It shows the top
three categories and confidence values. The selected model and all evaluation
artifacts are saved under `models/` and `results/` respectively; generated
weights and prediction text are not tracked in this code repository.

## Hugging Face deployment

The selected TF-IDF model is published at
[srivishnuvikyaths/signal-desk-tfidf](https://huggingface.co/srivishnuvikyaths/signal-desk-tfidf).
The public Gradio demo runs on Hugging Face ZeroGPU:
[The Signal Desk Space](https://huggingface.co/spaces/srivishnuvikyaths/the-signal-desk).
Its prediction callback uses the ZeroGPU decorator to request dynamic hardware;
the lightweight TF-IDF calculation itself runs on CPU. One sample remote
prediction was verified successfully. Free ZeroGPU accounts have a limited
daily GPU quota, as documented in the
[ZeroGPU guide](https://huggingface.co/docs/hub/spaces-zerogpu). The model
repository contains the trained classifier and model card, not the abstract
CSV.

- Model repository: https://huggingface.co/srivishnuvikyaths/signal-desk-tfidf
- Gradio Space: https://huggingface.co/spaces/srivishnuvikyaths/the-signal-desk (ZeroGPU)
- GitHub repository: https://github.com/SriVishnuVikyath/nlp_analytics_project

## Repository contents

- `scripts/collect_arxiv.py`: bounded, rate-limited arXiv API collection.
- `scripts/prepare_data.py`: text cleanup, duplicate removal, fixed-seed split,
  class counts, and distribution plot.
- `scripts/train_classical.py`, `scripts/train_lstm.py`,
  `scripts/train_transformer.py`: three model implementations.
- `notebooks/signal_desk_analysis.ipynb`: exploratory and error analysis.
- `app.py`: top-three prediction demo.
