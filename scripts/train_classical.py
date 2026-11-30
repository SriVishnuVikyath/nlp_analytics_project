"""Train the TF-IDF logistic regression baseline."""

from __future__ import annotations

import joblib
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from common import LABELS, MODEL_DIR, load_split, write_model_results


def main() -> None:
    train, validation = load_split("train"), load_split("validation")
    test, shifted = load_split("test"), load_split("shifted_test")
    candidates = []
    for c_value in (0.5, 1.0, 2.0, 4.0):
        pipeline = Pipeline([
            ("tfidf", TfidfVectorizer(ngram_range=(1, 2), min_df=2, max_features=50000, sublinear_tf=True)),
            ("classifier", LogisticRegression(C=c_value, max_iter=2000, random_state=42)),
        ])
        pipeline.fit(train["text"], train["label"])
        validation_probability = pipeline.predict_proba(validation["text"])
        validation_prediction = pipeline.classes_[np.argmax(validation_probability, axis=1)]
        from sklearn.metrics import f1_score
        score = f1_score(validation["label"], validation_prediction, labels=LABELS, average="macro")
        candidates.append((score, c_value, pipeline))
        print(f"C={c_value:g} validation macro-F1={score:.4f}")
    score, best_c, model = max(candidates, key=lambda item: item[0])

    def predict(df):
        probs = model.predict_proba(df["text"])
        return model.classes_[np.argmax(probs, axis=1)].tolist(), probs

    val_pred, val_prob = predict(validation)
    test_pred, test_prob = predict(test)
    shifted_pred, shifted_prob = predict(shifted)
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, MODEL_DIR / "classical_tfidf.joblib")
    write_model_results(
        "classical_tfidf", validation, test, shifted,
        val_pred, test_pred, shifted_pred, val_prob, test_prob, shifted_prob,
        {"vectorizer": "TF-IDF word unigrams+bigrams", "classifier": "LogisticRegression", "C": best_c, "validation_macro_f1": float(score)},
    )


if __name__ == "__main__":
    main()
