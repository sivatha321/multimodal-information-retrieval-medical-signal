import os
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
import wfdb
from scipy.signal import resample
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.metrics import accuracy_score, precision_score, recall_score
from transformers import AutoModel

# ==========================
# DEVICE
# ==========================
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Using device:", device)

# ==========================
# SETTINGS (RTX 4GB SAFE)
# ==========================
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_PATH = os.path.join(BASE_DIR, "data", "apnea_ecg")

SEGMENT_SECONDS = 20
TARGET_FS = 8000
BATCH_SIZE = 4

MODELS = [
    "facebook/wav2vec2-base",
    "facebook/wav2vec2-large",
    "microsoft/wavlm-base",
    "facebook/hubert-base-ls960",
    "superb/wav2vec2-base-superb-er"
]

# ==========================
# LOAD DATA
# ==========================
def load_apnea_dataset(base_path, segment_seconds=20):

    signals = []
    labels = []

    print("Loading Apnea-ECG dataset...")

    for file in os.listdir(base_path):

        if not file.endswith(".hea"):
            continue

        record_name = file.replace(".hea", "")

        if record_name.startswith("x"):
            continue
        if record_name.endswith("er"):
            continue

        record_path = os.path.join(base_path, record_name)

        try:
            record = wfdb.rdrecord(record_path)
            signal = record.p_signal[:, 0]
            fs = record.fs

            annotation = wfdb.rdann(record_path, 'apn')
            segment_length = segment_seconds * fs

            for i, symbol in enumerate(annotation.symbol):

                start = i * segment_length
                end = start + segment_length

                if end > len(signal):
                    break

                segment = signal[start:end]

                std = np.std(segment)
                if std == 0:
                    continue

                segment = (segment - np.mean(segment)) / std

                signals.append((segment, fs))
                labels.append("Apnea" if symbol == 'A' else "Normal")

        except:
            continue

    print("Total valid segments:", len(signals))
    return signals, labels


# ==========================
# PREPROCESS
# ==========================
def preprocess_signal(signal, original_fs, target_fs):

    num_samples = int(len(signal) * target_fs / original_fs)
    resampled = resample(signal, num_samples)

    std = np.std(resampled)
    if std == 0:
        return None

    resampled = (resampled - np.mean(resampled)) / std
    return torch.tensor(resampled, dtype=torch.float32)


# ==========================
# CLASSIFIER
# ==========================
class MLP(nn.Module):
    def __init__(self, input_dim):
        super().__init__()
        self.fc1 = nn.Linear(input_dim, 256)
        self.relu = nn.ReLU()
        self.dropout = nn.Dropout(0.4)
        self.fc2 = nn.Linear(256, 2)

    def forward(self, x):
        x = self.fc1(x)
        x = self.relu(x)
        x = self.dropout(x)
        return self.fc2(x)


# ==========================
# TRAIN + EVALUATE
# ==========================
def train_and_evaluate(embeddings, labels_encoded):

    scaler = StandardScaler()
    embeddings = scaler.fit_transform(embeddings)

    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    accuracies, precisions, recalls = [], [], []

    for train_idx, test_idx in skf.split(embeddings, labels_encoded):

        X_train = torch.tensor(embeddings[train_idx], dtype=torch.float32).to(device)
        X_test = torch.tensor(embeddings[test_idx], dtype=torch.float32).to(device)

        y_train = torch.tensor(labels_encoded[train_idx], dtype=torch.long).to(device)
        y_test = torch.tensor(labels_encoded[test_idx], dtype=torch.long).to(device)

        model = MLP(embeddings.shape[1]).to(device)

        # Better class weighting
        class_counts = np.bincount(labels_encoded[train_idx])
        class_weights = len(train_idx) / (2.0 * class_counts)
        weights = torch.tensor(class_weights, dtype=torch.float32).to(device)

        criterion = nn.CrossEntropyLoss(weight=weights)
        optimizer = optim.Adam(model.parameters(), lr=0.0005)

        for epoch in range(40):
            model.train()
            optimizer.zero_grad()
            outputs = model(X_train)
            loss = criterion(outputs, y_train)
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


# ==========================
# MAIN
# ==========================
signals, labels = load_apnea_dataset(DATA_PATH, SEGMENT_SECONDS)

le = LabelEncoder()
labels_encoded = le.fit_transform(labels)

results = []

for model_name in MODELS:

    print("\n====================================")
    print("Running model:", model_name)
    print("====================================")

    model = AutoModel.from_pretrained(model_name)
    model.to(device)
    model.eval()

    torch.cuda.empty_cache()

    embeddings = []
    valid_labels = []

    batch_tensors = []
    batch_labels = []

    for idx, ((signal, fs), label) in enumerate(zip(signals, labels_encoded)):

        tensor = preprocess_signal(signal, fs, TARGET_FS)
        if tensor is None:
            continue

        batch_tensors.append(tensor)
        batch_labels.append(label)

        if len(batch_tensors) == BATCH_SIZE:

            batch = torch.stack(batch_tensors).to(device)

            with torch.no_grad():
                output = model(batch)

            batch_embeddings = output.last_hidden_state.mean(dim=1)

            embeddings.extend(batch_embeddings.cpu().numpy())
            valid_labels.extend(batch_labels)

            batch_tensors = []
            batch_labels = []

            if (idx + 1) % 200 == 0:
                print(f"Processed {idx+1} segments")

    # Remaining batch
    if batch_tensors:
        batch = torch.stack(batch_tensors).to(device)
        with torch.no_grad():
            output = model(batch)
        batch_embeddings = output.last_hidden_state.mean(dim=1)
        embeddings.extend(batch_embeddings.cpu().numpy())
        valid_labels.extend(batch_labels)

    embeddings = np.array(embeddings)
    valid_labels = np.array(valid_labels)

    acc, prec, rec = train_and_evaluate(embeddings, valid_labels)

    print("Accuracy :", acc)
    print("Precision:", prec)
    print("Recall   :", rec)

    results.append({
        "Model": model_name,
        "Accuracy": acc,
        "Precision": prec,
        "Recall": rec
    })

    torch.cuda.empty_cache()

# ==========================
# FINAL TABLE
# ==========================
df = pd.DataFrame(results)
df["Efficiency"] = df[["Accuracy", "Precision", "Recall"]].mean(axis=1)

print("\n====================================")
print("FINAL COMPARISON TABLE")
print("====================================")
print(df)

best_model = df.loc[df["Efficiency"].idxmax(), "Model"]
print("\n🏆 BEST MODEL:", best_model)