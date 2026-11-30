"""Create the reproducible capstone analysis notebook without embedding data."""

from pathlib import Path

import nbformat as nbf


ROOT = Path(__file__).resolve().parents[1]
NOTEBOOK_DIR = ROOT / "notebooks"


def main() -> None:
    NOTEBOOK_DIR.mkdir(parents=True, exist_ok=True)
    notebook = nbf.v4.new_notebook()
    notebook.metadata = {
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python", "version": "3.11+"},
    }
    notebook.cells = [
        nbf.v4.new_markdown_cell(
            "# The Signal Desk: data and model analysis\n\n"
            "This notebook inspects the collected arXiv abstract dataset, verifies the fixed-seed split, "
            "compares the three models on the original and time-shifted test sets, and reviews ten errors "
            "from the validation-selected model.\n\n"
            "Run `python scripts/prepare_data.py`, all three `train_*.py` scripts, and "
            "`python scripts/summarize_results.py` before running this notebook. The shifted rows are never "
            "used for training or model selection."
        ),
        nbf.v4.new_code_cell(
            "from pathlib import Path\n"
            "import json\n"
            "import pandas as pd\n"
            "import matplotlib.pyplot as plt\n"
            "from IPython.display import display, Markdown\n\n"
            "ROOT = Path.cwd()\n"
            "if not (ROOT / 'data').exists():\n"
            "    ROOT = ROOT.parent\n"
            "DATA = ROOT / 'data' / 'processed'\n"
            "RESULTS = ROOT / 'results'\n"
            "report = json.loads((DATA / 'cleaning_report.json').read_text(encoding='utf-8'))\n"
            "comparison = pd.read_csv(RESULTS / 'model_comparison.csv')\n"
            "best = json.loads((RESULTS / 'best_model.json').read_text(encoding='utf-8'))\n"
            "print('Cleaning and split report')\n"
            "display(pd.Series(report))"
        ),
        nbf.v4.new_markdown_cell("## Class distribution"),
        nbf.v4.new_code_cell(
            "distribution = pd.read_csv(DATA / 'class_distribution.csv')\n"
            "display(distribution.pivot(index='label', columns='split', values='count'))\n"
            "ax = distribution.pivot(index='label', columns='split', values='count').plot(kind='bar', figsize=(10, 5))\n"
            "ax.set_title('Class distribution by split')\n"
            "ax.set_xlabel('arXiv primary category')\n"
            "ax.set_ylabel('Abstract count')\n"
            "ax.tick_params(axis='x', rotation=0)\n"
            "plt.tight_layout()"
        ),
        nbf.v4.new_markdown_cell("## Model comparison and the time-shift stress test"),
        nbf.v4.new_code_cell(
            "display(comparison[['model', 'validation_macro_f1', 'original_test_macro_f1', 'shifted_test_macro_f1', 'test_to_shifted_change']].round(3))\n"
            "largest_drop = comparison.loc[comparison['test_to_shifted_drop'].idxmax()]\n"
            "smallest_drop = comparison.loc[comparison['test_to_shifted_drop'].idxmin()]\n"
            "display(Markdown(\n"
            "    f\"{largest_drop['model']} dropped the most, by {largest_drop['test_to_shifted_drop']:.3f} macro-F1. \"\n"
            "    f\"The main sample is from November 2026 and the shifted sample is from December 2020, so this compares substantially different writing periods. \"\n"
            "    f\"The largest drop suggests this model relies more on period-specific lexical cues; the smaller drop for {smallest_drop['model']} suggests more stable features on this sample. \"\n"
            "    \"This is an observational comparison on one source and one older time window, not proof that time alone caused each score change.\"\n"
            "))"
        ),
        nbf.v4.new_markdown_cell("## Confusion matrix for the selected model"),
        nbf.v4.new_code_cell(
            "metric_file = RESULTS / f\"{best['model']}_metrics.json\"\n"
            "metrics = json.loads(metric_file.read_text(encoding='utf-8'))\n"
            "labels = best['labels']\n"
            "matrix = pd.DataFrame(metrics['test']['confusion_matrix'], index=labels, columns=labels)\n"
            "display(matrix)\n"
            "fig, ax = plt.subplots(figsize=(6, 5))\n"
            "image = ax.imshow(matrix.values, cmap='Blues')\n"
            "ax.set_xticks(range(len(labels)), labels, rotation=35, ha='right')\n"
            "ax.set_yticks(range(len(labels)), labels)\n"
            "ax.set_xlabel('Predicted category')\n"
            "ax.set_ylabel('True category')\n"
            "ax.set_title('Original test confusion matrix')\n"
            "for i in range(len(labels)):\n"
            "    for j in range(len(labels)):\n"
            "        ax.text(j, i, matrix.iloc[i, j], ha='center', va='center')\n"
            "fig.colorbar(image, ax=ax)\n"
            "plt.tight_layout()"
        ),
        nbf.v4.new_markdown_cell(
            "## Ten errors from the selected model\n\n"
            "The examples below are the ten highest-confidence mistakes on the original test set. "
            "The one-line explanations are hypotheses based on the overlapping topics and vocabulary visible in each abstract."
        ),
        nbf.v4.new_code_cell(
            "predictions = pd.read_csv(RESULTS / 'predictions' / f\"{best['model']}_test.csv\")\n"
            "pair_reasons = {\n"
            "    'cs.AI->cs.LG': 'Both areas use optimization and mathematical-method vocabulary, which can dominate the abstract wording.',\n"
            "    'cs.AI->cs.CV': 'The AI contribution is centered on vision or robotics, so visual-task vocabulary can resemble a CV paper.',\n"
            "    'cs.LG->cs.CV': 'The learning method is evaluated on images, making the task vocabulary look like a computer-vision contribution.',\n"
            "    'cs.CL->cs.AI': 'Language agents or reasoning systems straddle NLP and broader AI terminology.',\n"
            "    'cs.AI->cs.CL': 'A general AI method is described through language models, which adds strong NLP vocabulary.',\n"
            "    'cs.CV->cs.LG': 'The abstract emphasizes gradients or learning methods more than visual inputs, resembling general ML.',\n"
            "    'cs.LG->cs.AI': 'The paper uses broad intelligent-system language despite its primary ML category.',\n"
            "    'cs.CL->cs.LG': 'The NLP task is framed around model-training methods that also appear in general ML.',\n"
            "    'cs.LG->cs.CL': 'A learning method is applied to text or language data, creating overlap with NLP terms.',\n"
            "    'cs.CV->cs.AI': 'The visual application is framed as an AI system, so broad AI words can outweigh vision-specific signals.',\n"
            "}\n"
            "errors = predictions.loc[~predictions['correct']].sort_values('confidence', ascending=False).head(10).copy()\n"
            "errors['likely_reason'] = errors.apply(lambda row: pair_reasons.get(f\"{row['label']}->{row['predicted_label']}\", 'The abstract contains mixed category cues; the short text may not foreground the primary contribution.'), axis=1)\n"
            "errors['abstract_excerpt'] = errors['text'].str.slice(0, 260).str.rstrip() + '…'\n"
            "display(errors[['arxiv_id', 'label', 'predicted_label', 'confidence', 'abstract_excerpt', 'likely_reason']])\n"
            "assert len(errors) == 10, f'Expected 10 errors; found {len(errors)}'"
        ),
        nbf.v4.new_markdown_cell(
            "## Limits and next steps\n\n"
            "The main sample spans 2026-11-02 through 2026-11-27; the shifted sample spans 2020-12-07 through 2020-12-31. "
            "Both come from arXiv, so the shift tests an earlier period rather than a new publisher. The dataset is small and balanced by design. "
            "Before redistributing abstracts, review the applicable arXiv submission licenses."
        ),
    ]
    notebook_path = NOTEBOOK_DIR / "signal_desk_analysis.ipynb"
    nbf.write(notebook, notebook_path)
    print(f"Wrote {notebook_path}")


if __name__ == "__main__":
    main()
