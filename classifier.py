
import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import accuracy_score, precision_score, recall_score

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

class MLP(nn.Module):
    def __init__(self, input_dim, num_classes):
        super(MLP, self).__init__()
        self.fc1 = nn.Linear(input_dim, 128)
        self.relu = nn.ReLU()
        self.dropout = nn.Dropout(0.3)
        self.fc2 = nn.Linear(128, num_classes)

    def forward(self, x):
        x = self.fc1(x)
        x = self.relu(x)
        x = self.dropout(x)
        x = self.fc2(x)
        return x
    
def train_and_evaluate(embeddings, labels_encoded):

    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    accuracies, precisions, recalls = [], [], []

    for train_idx, test_idx in skf.split(embeddings, labels_encoded):

        X_train = torch.tensor(embeddings[train_idx], dtype=torch.float32).to(device)
        X_test = torch.tensor(embeddings[test_idx], dtype=torch.float32).to(device)

        y_train = torch.tensor(labels_encoded[train_idx], dtype=torch.long).to(device)
        y_test = torch.tensor(labels_encoded[test_idx], dtype=torch.long).to(device)

        model = MLP(input_dim=embeddings.shape[1],
                    num_classes=len(np.unique(labels_encoded))).to(device)

        class_counts = np.bincount(labels_encoded[train_idx])
        weights = torch.tensor(1. / class_counts, dtype=torch.float32).to(device)

        criterion = nn.CrossEntropyLoss(weight=weights)
        optimizer = optim.Adam(model.parameters(), lr=0.001)

        for epoch in range(20):
            model.train()
            optimizer.zero_grad()
            output = model(X_train)
            loss = criterion(output, y_train)
            loss.backward()
            optimizer.step()

        model.eval()
        with torch.no_grad():
            preds = torch.argmax(model(X_test), dim=1)

        y_test_np = y_test.cpu().numpy()
        preds_np = preds.cpu().numpy()

        accuracies.append(accuracy_score(y_test_np, preds_np))
        precisions.append(precision_score(y_test_np, preds_np, average="macro", zero_division=0))
        recalls.append(recall_score(y_test_np, preds_np, average="macro", zero_division=0))

    return np.mean(accuracies), np.mean(precisions), np.mean(recalls)