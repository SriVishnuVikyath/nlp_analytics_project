"""Fine-tune a DistilBERT classifier and evaluate on both test periods."""

from __future__ import annotations

import random
import time

import numpy as np
import torch
from sklearn.metrics import f1_score
from torch import nn
from torch.utils.data import DataLoader, Dataset
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from common import ID_TO_LABEL, LABELS, LABEL_TO_ID, MODEL_DIR, load_split, write_model_results


MODEL_NAME = "distilbert/distilbert-base-uncased"
SEED = 42
MAX_LENGTH = 192
BATCH_SIZE = 16
EPOCHS = 3
LEARNING_RATE = 2e-5


class EncodedAbstracts(Dataset):
    def __init__(self, df, tokenizer):
        batch = tokenizer(
            df["text"].astype(str).tolist(),
            truncation=True,
            padding="max_length",
            max_length=MAX_LENGTH,
            return_tensors="pt",
        )
        self.input_ids = batch["input_ids"]
        self.attention_mask = batch["attention_mask"]
        self.labels = torch.tensor([LABEL_TO_ID[label] for label in df["label"]], dtype=torch.long)

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, index):
        return self.input_ids[index], self.attention_mask[index], self.labels[index]


def predict(model, loader, device):
    model.eval()
    all_prob = []
    with torch.no_grad():
        for input_ids, masks, _ in loader:
            output = model(input_ids=input_ids.to(device), attention_mask=masks.to(device))
            all_prob.append(torch.softmax(output.logits, dim=1).cpu().numpy())
    probabilities = np.concatenate(all_prob)
    predictions = [ID_TO_LABEL[int(index)] for index in probabilities.argmax(axis=1)]
    return predictions, probabilities


def main() -> None:
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(SEED)
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.benchmark = True
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    train, validation = load_split("train"), load_split("validation")
    test, shifted = load_split("test"), load_split("shifted_test")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    model = AutoModelForSequenceClassification.from_pretrained(
        MODEL_NAME,
        num_labels=len(LABELS),
        id2label=ID_TO_LABEL,
        label2id=LABEL_TO_ID,
    ).to(device)

    train_loader = DataLoader(EncodedAbstracts(train, tokenizer), batch_size=BATCH_SIZE, shuffle=True)
    val_loader = DataLoader(EncodedAbstracts(validation, tokenizer), batch_size=32, shuffle=False)
    test_loader = DataLoader(EncodedAbstracts(test, tokenizer), batch_size=32, shuffle=False)
    shifted_loader = DataLoader(EncodedAbstracts(shifted, tokenizer), batch_size=32, shuffle=False)

    optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=0.01)
    total_steps = EPOCHS * len(train_loader)
    warmup_steps = max(1, int(total_steps * 0.1))
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer,
        lambda step: min((step + 1) / warmup_steps, max(0.0, (total_steps - step) / max(1, total_steps - warmup_steps))),
    )
    criterion = nn.CrossEntropyLoss()
    best_f1, best_state, stale_epochs = -1.0, None, 0
    started = time.perf_counter()
    for epoch in range(1, EPOCHS + 1):
        model.train()
        for input_ids, masks, labels in train_loader:
            optimizer.zero_grad(set_to_none=True)
            output = model(input_ids=input_ids.to(device), attention_mask=masks.to(device))
            loss = criterion(output.logits, labels.to(device))
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()
        val_pred, _ = predict(model, val_loader, device)
        score = f1_score(validation["label"], val_pred, labels=LABELS, average="macro", zero_division=0)
        print(f"epoch={epoch} val_macro_f1={score:.4f}")
        if score > best_f1:
            best_f1 = float(score)
            best_state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
            stale_epochs = 0
        else:
            stale_epochs += 1
            if stale_epochs >= 2:
                break
    if best_state is None:
        raise RuntimeError("Transformer training did not produce a checkpoint.")
    model.load_state_dict(best_state)

    val_pred, val_prob = predict(model, val_loader, device)
    test_pred, test_prob = predict(model, test_loader, device)
    shifted_pred, shifted_prob = predict(model, shifted_loader, device)
    out_dir = MODEL_DIR / "distilbert"
    out_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(out_dir)
    tokenizer.save_pretrained(out_dir)
    write_model_results(
        "distilbert", validation, test, shifted,
        val_pred, test_pred, shifted_pred, val_prob, test_prob, shifted_prob,
        {"base_model": MODEL_NAME, "max_length": MAX_LENGTH, "batch_size": BATCH_SIZE, "epochs_run": epoch, "learning_rate": LEARNING_RATE, "best_validation_macro_f1": best_f1, "training_seconds": round(time.perf_counter() - started, 2), "device": str(device)},
    )


if __name__ == "__main__":
    main()
