"""Train a small bidirectional LSTM text classifier in PyTorch."""

from __future__ import annotations

import json
import random
import re
import time
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import f1_score
from torch import nn
from torch.nn.utils.rnn import pack_padded_sequence
from torch.utils.data import DataLoader, Dataset

from common import ID_TO_LABEL, LABELS, LABEL_TO_ID, MODEL_DIR, load_split, write_model_results


SEED = 42
MAX_LENGTH = 256
BATCH_SIZE = 32
EPOCHS = 8
MAX_VOCAB = 30000


def tokenize(text: str) -> list[str]:
    return re.findall(r"\w+|[^\w\s]", text.lower(), flags=re.UNICODE)


class AbstractDataset(Dataset):
    def __init__(self, df, vocab):
        self.items = []
        for text, label in zip(df["text"], df["label"]):
            tokens = tokenize(str(text))[:MAX_LENGTH]
            ids = [vocab.get(token, 1) for token in tokens] or [1]
            self.items.append((ids, LABEL_TO_ID[label]))

    def __len__(self):
        return len(self.items)

    def __getitem__(self, index):
        ids, label = self.items[index]
        return torch.tensor(ids, dtype=torch.long), torch.tensor(label, dtype=torch.long)


def collate(batch):
    sequences, labels = zip(*batch)
    lengths = torch.tensor([len(row) for row in sequences], dtype=torch.long)
    padded = nn.utils.rnn.pad_sequence(sequences, batch_first=True, padding_value=0)
    return padded, lengths, torch.stack(labels)


class BiLSTMClassifier(nn.Module):
    def __init__(self, vocab_size: int, embedding_dim: int = 128, hidden_dim: int = 96, dropout: float = 0.35):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embedding_dim, padding_idx=0)
        self.lstm = nn.LSTM(embedding_dim, hidden_dim, batch_first=True, bidirectional=True)
        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Linear(hidden_dim * 2, len(LABELS))

    def forward(self, input_ids, lengths):
        embedded = self.embedding(input_ids)
        packed = pack_padded_sequence(embedded, lengths.cpu(), batch_first=True, enforce_sorted=False)
        _, (hidden, _) = self.lstm(packed)
        features = torch.cat((hidden[-2], hidden[-1]), dim=1)
        return self.classifier(self.dropout(features))


def predict(model, loader, device):
    model.eval()
    all_prob, all_labels = [], []
    with torch.no_grad():
        for input_ids, lengths, labels in loader:
            logits = model(input_ids.to(device), lengths)
            all_prob.append(torch.softmax(logits, dim=1).cpu().numpy())
            all_labels.extend(labels.tolist())
    probabilities = np.concatenate(all_prob)
    predictions = [ID_TO_LABEL[int(index)] for index in probabilities.argmax(axis=1)]
    return predictions, probabilities


def main() -> None:
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(SEED)
        torch.backends.cudnn.benchmark = True
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    train, validation = load_split("train"), load_split("validation")
    test, shifted = load_split("test"), load_split("shifted_test")

    counts = Counter(token for text in train["text"] for token in tokenize(str(text)))
    tokens = [token for token, _ in counts.most_common(MAX_VOCAB - 2)]
    vocab = {"<PAD>": 0, "<UNK>": 1, **{token: i + 2 for i, token in enumerate(tokens)}}
    train_loader = DataLoader(AbstractDataset(train, vocab), batch_size=BATCH_SIZE, shuffle=True, collate_fn=collate)
    val_loader = DataLoader(AbstractDataset(validation, vocab), batch_size=64, shuffle=False, collate_fn=collate)
    test_loader = DataLoader(AbstractDataset(test, vocab), batch_size=64, shuffle=False, collate_fn=collate)
    shifted_loader = DataLoader(AbstractDataset(shifted, vocab), batch_size=64, shuffle=False, collate_fn=collate)

    model = BiLSTMClassifier(len(vocab)).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    criterion = nn.CrossEntropyLoss()
    best_f1, best_state, stale_epochs = -1.0, None, 0
    started = time.perf_counter()
    for epoch in range(1, EPOCHS + 1):
        model.train()
        for input_ids, lengths, labels in train_loader:
            optimizer.zero_grad(set_to_none=True)
            logits = model(input_ids.to(device), lengths)
            loss = criterion(logits, labels.to(device))
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
        val_pred, val_prob = predict(model, val_loader, device)
        score = f1_score(validation["label"], val_pred, labels=LABELS, average="macro", zero_division=0)
        print(f"epoch={epoch} val_macro_f1={score:.4f}")
        if score > best_f1:
            best_f1, best_state, stale_epochs = float(score), {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}, 0
        else:
            stale_epochs += 1
            if stale_epochs >= 2:
                break
    if best_state is None:
        raise RuntimeError("LSTM training did not produce a checkpoint.")
    model.load_state_dict(best_state)

    val_pred, val_prob = predict(model, val_loader, device)
    test_pred, test_prob = predict(model, test_loader, device)
    shifted_pred, shifted_prob = predict(model, shifted_loader, device)
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    torch.save({
        "state_dict": best_state,
        "vocab": vocab,
        "labels": LABELS,
        "max_length": MAX_LENGTH,
        "embedding_dim": 128,
        "hidden_dim": 96,
        "dropout": 0.35,
    }, MODEL_DIR / "bilstm.pt")
    (MODEL_DIR / "bilstm_vocab.json").write_text(json.dumps(vocab, ensure_ascii=False), encoding="utf-8")
    write_model_results(
        "bilstm", validation, test, shifted,
        val_pred, test_pred, shifted_pred, val_prob, test_prob, shifted_prob,
        {"architecture": "bidirectional LSTM", "embedding_dim": 128, "hidden_dim": 96, "max_length": MAX_LENGTH, "batch_size": BATCH_SIZE, "epochs_run": epoch, "best_validation_macro_f1": best_f1, "training_seconds": round(time.perf_counter() - started, 2), "device": str(device)},
    )


if __name__ == "__main__":
    main()
