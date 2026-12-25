import argparse
import json
import pickle
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset, random_split


class SignLSTM(nn.Module):
    def __init__(self, input_size, hidden_size, num_layers, num_classes, dropout=0.3):
        super().__init__()
        self.lstm = nn.LSTM(input_size, hidden_size, num_layers, batch_first=True, dropout=dropout if num_layers > 1 else 0.0)
        self.drop = nn.Dropout(dropout)
        self.fc = nn.Linear(hidden_size, num_classes)

    def forward(self, x):
        _, (h, _) = self.lstm(x)
        return self.fc(self.drop(h[-1]))


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", default="nsl_sequences.npz")
    parser.add_argument("--model", default="models/nsl_lstm.pt")
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--hidden", type=int, default=128)
    parser.add_argument("--layers", type=int, default=2)
    parser.add_argument("--batch", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--test-size", type=float, default=0.2)
    return parser.parse_args()


def main():
    args = parse_args()
    data = np.load(args.dataset)
    X = torch.tensor(data["X"], dtype=torch.float32)
    y = torch.tensor(data["y"], dtype=torch.long)

    num_classes = int(y.max().item()) + 1
    input_size = X.shape[2]
    print(f"Sequences: {X.shape}  Classes: {num_classes}")

    dataset = TensorDataset(X, y)
    train_loader = DataLoader(dataset, batch_size=args.batch, shuffle=True)
    val_loader = DataLoader(dataset, batch_size=args.batch)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = SignLSTM(input_size, args.hidden, args.layers, num_classes).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    criterion = nn.CrossEntropyLoss()
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, patience=5, factor=0.5)

    for epoch in range(1, args.epochs + 1):
        model.train()
        for xb, yb in train_loader:
            xb, yb = xb.to(device), yb.to(device)
            optimizer.zero_grad()
            criterion(model(xb), yb).backward()
            optimizer.step()

        model.eval()
        correct = total = 0
        val_loss = 0.0
        with torch.no_grad():
            for xb, yb in val_loader:
                xb, yb = xb.to(device), yb.to(device)
                out = model(xb)
                val_loss += criterion(out, yb).item()
                correct += (out.argmax(1) == yb).sum().item()
                total += len(yb)
        acc = correct / total * 100
        scheduler.step(val_loss)
        if epoch % 10 == 0 or epoch == 1:
            print(f"Epoch {epoch:3d}/{args.epochs}  val_acc={acc:.1f}%")

    # load label map from companion JSON if it exists
    label_map = None
    json_path = Path(args.dataset).with_suffix(".json")
    if json_path.exists():
        import json
        label_map = json.loads(json_path.read_text())

    Path(args.model).parent.mkdir(parents=True, exist_ok=True)
    torch.save({
        "model_state": model.state_dict(),
        "input_size": input_size,
        "hidden_size": args.hidden,
        "num_layers": args.layers,
        "num_classes": num_classes,
        "label_map": label_map,
    }, args.model)
    print(f"\nModel saved -> {args.model}")


if __name__ == "__main__":
    main()
