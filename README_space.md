---
title: The Signal Desk
emoji: 📡
colorFrom: blue
colorTo: purple
sdk: gradio
sdk_version: 6.32.0
python_version: 3.12
hardware: zero-a10g
app_file: app.py
pinned: false
---

# The Signal Desk

Enter a research abstract to see the three highest predicted arXiv primary
categories and their confidence scores. The public app loads the TF-IDF and
logistic-regression model from the linked Hugging Face model repository.
Predictions use ZeroGPU's dynamic allocation wrapper; the lightweight TF-IDF
calculation itself runs on CPU.

This is an educational NLP capstone. Scores are not calibrated probabilities
and should not be treated as authoritative subject classification.
