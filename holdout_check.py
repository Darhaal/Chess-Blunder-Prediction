"""Held-out check on the committed sample (data/processed/X.npy, y.npy).

evaluate.py scores the model on the same positions it was trained on. This script
trains a fresh ChessCNN (same architecture, optimizer, loss, batch size and 5 epochs
as train.py) on the first part of the arrays and scores it on the rest.

The arrays do not store game ids. Positions are stored in game order, so a new game
is assumed to start where the board changes by 8 or more squares between neighbours.
The split is placed at the game boundary closest to 80% of the positions, so no game
is shared by train and test (given that assumption). The model code is not changed.
"""
import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from torch.utils.data import DataLoader, TensorDataset

from model import ChessCNN

X = np.load("data/processed/X.npy")
y = np.load("data/processed/y.npy")

jump = np.abs(np.diff(X, axis=0)).reshape(len(X) - 1, -1).sum(1)
starts = [0] + [i + 1 for i in np.where(jump >= 8)[0]] + [len(X)]
cut = min(starts[1:-1], key=lambda i: abs(i - 0.8 * len(X)))
Xtr, ytr, Xte, yte = X[:cut], y[:cut], X[cut:], y[cut:]
print(f"detected game starts: {len(starts) - 1}, train {len(Xtr)}, test {len(Xte)}")
print(f"blunders: train {int(ytr.sum())}, test {int(yte.sum())}")

test_aucs = []
for seed in range(5):
    torch.manual_seed(seed)
    model = ChessCNN()
    criterion = torch.nn.BCELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    loader = DataLoader(
        TensorDataset(torch.tensor(Xtr), torch.tensor(ytr).float().unsqueeze(1)),
        batch_size=32,
        shuffle=True,
    )
    for _ in range(5):
        for xb, yb in loader:
            loss = criterion(model(xb), yb)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
    model.eval()
    with torch.no_grad():
        preds = model(torch.tensor(Xte)).numpy().ravel()
    test_aucs.append(roc_auc_score(yte, preds))
    print(f"seed {seed}: test ROC-AUC = {test_aucs[-1]:.3f}")

print(f"CNN test ROC-AUC: mean {np.mean(test_aucs):.3f}, std {np.std(test_aucs):.3f}")

logreg = LogisticRegression(max_iter=2000).fit(Xtr.reshape(len(Xtr), -1), ytr)
logreg_auc = roc_auc_score(yte, logreg.predict_proba(Xte.reshape(len(Xte), -1))[:, 1])
print(f"Logistic regression test ROC-AUC: {logreg_auc:.3f}")
print("Constant prediction (class share only): ROC-AUC 0.500 by definition")
