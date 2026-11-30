"""Gradio demo for the validation-selected Signal Desk model."""

from __future__ import annotations

import os
import re
from pathlib import Path

import gradio as gr
import joblib
import numpy as np
from huggingface_hub import hf_hub_download
try:
    import spaces
except ImportError:  # Local CPU development; Hugging Face installs `spaces` in ZeroGPU builds.
    class spaces:  # type: ignore[no-redef]
        GPU = staticmethod(lambda function: function)


ROOT = Path(__file__).resolve().parent
MODEL_FILE = ROOT / "models" / "classical_tfidf.joblib"


def load_pipeline():
    if MODEL_FILE.exists():
        path = MODEL_FILE
    else:
        repo_file = ROOT / "model_repo.txt"
        repo_id = os.getenv("SIGNAL_DESK_MODEL_REPO") or (repo_file.read_text(encoding="utf-8").strip() if repo_file.exists() else "")
        if not repo_id:
            raise RuntimeError("Set SIGNAL_DESK_MODEL_REPO or place a local model at models/classical_tfidf.joblib.")
        path = hf_hub_download(repo_id=repo_id, filename="model.joblib")
    return joblib.load(path)


PIPELINE = load_pipeline()


@spaces.GPU
def predict_top3(text: str) -> dict[str, float]:
    cleaned = re.sub(r"\s+", " ", (text or "")).strip()
    if not cleaned:
        raise gr.Error("Enter an abstract or short research summary first.")
    probabilities = PIPELINE.predict_proba([cleaned])[0]
    classes = PIPELINE.classes_
    order = np.argsort(probabilities)[::-1][:3]
    return {str(classes[index]): float(probabilities[index]) for index in order}


with gr.Blocks(title="The Signal Desk") as demo:
    gr.Markdown(
        "# The Signal Desk\n"
        "Classify a research abstract into one of four arXiv primary categories. "
        "The model returns its three highest class confidences."
    )
    abstract = gr.Textbox(label="Research abstract", lines=7, placeholder="Paste an abstract or a short research summary…")
    output = gr.Label(label="Top three predictions", num_top_classes=3)
    button = gr.Button("Classify", variant="primary")
    button.click(predict_top3, inputs=abstract, outputs=output)
    abstract.submit(predict_top3, inputs=abstract, outputs=output)
    gr.Markdown("Classes: `cs.AI`, `cs.CL`, `cs.CV`, and `cs.LG`. Confidence values are model probabilities, not calibrated guarantees.")


if __name__ == "__main__":
    demo.launch()
