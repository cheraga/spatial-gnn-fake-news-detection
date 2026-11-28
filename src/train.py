import argparse
import json
import random
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch_geometric.loader import DataLoader
from sklearn.metrics import log_loss

from src.data import load_upfd, dataset_fingerprint, labels_from_dataset
from src.model import SpatialGCN
from src.evaluate import binary_metrics, best_f1_threshold


SEEDS = [42,  123, 2025, 7, 21]
BATCH_SIZE = 32
HIDDEN_DIM = 64
DROPOUT = 0.4
LR = 1e-3
WEIGHT_DECAY = 1e-4
MAX_EPOCHS = 100
PATIENCE = 15


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


@torch.no_grad()
def predict(model, loader, device):
    model.eval()
    probabilities, labels = [], []
    for batch in loader:
        batch = batch.to(device)
        logits = model(batch.x, batch.edge_index, batch.batch)
        probabilities.extend(torch.sigmoid(logits).cpu().numpy().tolist())
        labels.extend(batch.y.view(-1).cpu().numpy().astype(int).tolist())
    return np.asarray(labels), np.asarray(probabilities)


def train_one(seed, train_ds, val_ds, test_ds, device, out_dir):
    set_seed(seed)
    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=BATCH_SIZE, shuffle=False)
    test_loader = DataLoader(test_ds, batch_size=BATCH_SIZE, shuffle=False)

    model = SpatialGCN(input_dim=train_ds[0].x.shape[1],
                       hidden_dim=HIDDEN_DIM, dropout=DROPOUT).to(device)

    train_labels = labels_from_dataset(train_ds).numpy()
    positives = int((train_labels == 1).sum())
    negatives = int((train_labels == 0).sum())
    pos_weight = torch.tensor([negatives / max(positives, 1)], device=device)
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    optimizer = torch.optim.Adam(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)

    best_val_loss = float("inf")
    best_state = None
    best_epoch = 0
    epochs_without_improvement = 0

    for epoch in range(1, MAX_EPOCHS + 1):
        model.train()
        for batch in train_loader:
            batch = batch.to(device)
            optimizer.zero_grad()
            logits = model(batch.x, batch.edge_index, batch.batch)
            targets = batch.y.view(-1).float()
            loss = criterion(logits, targets)
            loss.backward()
            optimizer.step()

        val_y, val_prob = predict(model, val_loader, device)
        val_loss = log_loss(val_y, np.clip(val_prob, 1e-7, 1 - 1e-7),
                            labels=[0, 1], sample_weight=None)
        if val_loss < best_val_loss:
            best_val_loss = float(val_loss)
            best_epoch = epoch
            best_state = {k: v.detach().cpu().clone()
                          for k, v in model.state_dict().items()}
            epochs_without_improvement = 0
        else:
            epochs_without_improvement += 1
            if epochs_without_improvement >= PATIENCE:
                break

    if best_state is None:
        raise RuntimeError("No model checkpoint was selected.")
    model.load_state_dict(best_state)

    val_y, val_prob = predict(model, val_loader, device)
    threshold, validation_f1 = best_f1_threshold(val_y, val_prob)
    test_y, test_prob = predict(model, test_loader, device)
    metrics = binary_metrics(test_y, test_prob, threshold)

    torch.save({
        "seed": seed,
        "model_state_dict": best_state,
        "threshold": threshold,
        "best_epoch": best_epoch,
        "validation_loss": best_val_loss,
        "config": {
            "hidden_dim": HIDDEN_DIM, "dropout": DROPOUT,
            "learning_rate": LR, "weight_decay": WEIGHT_DECAY,
            "max_epochs": MAX_EPOCHS, "patience": PATIENCE
        }
    }, out_dir / f"spatial_gcn_seed_{seed}.pt")

    pred_df = pd.DataFrame({
        "seed": seed,
        "test_index_within_split": np.arange(len(test_y)),
        "label": test_y,
        "probability": test_prob,
        "prediction": (test_prob >= threshold).astype(int),
        "threshold": threshold
    })
    return {
        "seed": seed, "best_epoch": best_epoch,
        "validation_loss": best_val_loss,
        "validation_f1_at_selected_threshold": validation_f1,
        "threshold": threshold, **metrics
    }, pred_df


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", default="./data/UPFD")
    parser.add_argument("--output", default="./outputs")
    args = parser.parse_args()

    out_dir = Path(args.output)
    out_dir.mkdir(parents=True, exist_ok=True)

    train_ds, val_ds, test_ds = load_upfd(args.root)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    fingerprint = dataset_fingerprint([train_ds, val_ds, test_ds])

    run_rows, prediction_frames = [], []
    for seed in SEEDS:
        print(f"Training seed={seed} on {device}")
        row, predictions = train_one(
            seed, train_ds, val_ds, test_ds, device, out_dir
        )
        run_rows.append(row)
        prediction_frames.append(predictions)
        print(row)

    runs = pd.DataFrame(run_rows)
    runs.to_csv(out_dir / "spatial_runs.csv", index=False)
    pd.concat(prediction_frames, ignore_index=True).to_csv(
        out_dir / "test_predictions.csv", index=False
    )

    metric_cols = ["accuracy", "precision", "recall", "f1", "roc_auc", "pr_auc"]
    summary = pd.DataFrame([{
        "metric": col,
        "mean": runs[col].mean(),
        "std_sample": runs[col].std(ddof=1),
        "minimum": runs[col].min(),
        "maximum": runs[col].max(),
        "number_of_runs": runs[col].count()
    } for col in metric_cols])
    summary.to_csv(out_dir / "spatial_summary.csv", index=False)

    metadata = {
        "dataset": "UPFD Politifact",
        "split_sizes": {"train": len(train_ds), "validation": len(val_ds),
                        "test": len(test_ds)},
        "feature_dim": int(train_ds[0].x.shape[1]),
        "device": str(device),
        "seeds": SEEDS,
        "dataset_sha256": fingerprint,
        "historical_test_use_limitation":
            "The test set was used repeatedly in prior exploratory work; "
            "it is not an untouched independent holdout."
    }
    (out_dir / "experiment_metadata.json").write_text(
        json.dumps(metadata, indent=2), encoding="utf-8"
    )
    print("\nSummary:")
    print(summary.to_string(index=False))
    print(f"\nOutputs saved to: {out_dir.resolve()}")


if __name__ == "__main__":
    main()