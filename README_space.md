---
title: The Signal Desk
emoji: 📡
colorFrom: blue
colorTo: purple
sdk: gradio
sdk_version: 6.32.0
app_file: app.py
pinned: false
---

# The Signal Desk

Enter a research abstract to see the three highest predicted arXiv primary
categories and their confidence scores. The public app loads the TF-IDF and
logistic-regression model from the linked Hugging Face model repository.

This is an educational NLP capstone. Scores are not calibrated probabilities
and should not be treated as authoritative subject classification.
