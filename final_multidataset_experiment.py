import os
import ast
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
import wfdb

from scipy.signal import resample
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import accuracy_score, precision_score, recall_score
from transformers import AutoModel

# ==========================
# DEVICE
# ==========================
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Using device:", device)

# ==========================
# PREPROCESSING
# ==========================
def preprocess_signal(signal, original_fs, target_fs=16000):
    num_samples = int(len(signal) * target_fs / original_fs)
    resampled = resample(signal, num_samples)
    resampled = (resampled - np.mean(resampled)) / np.std(resampled)
    return torch.tensor(resampled, dtype=torch.float32)

# ==========================
# DATASET LOADERS
# ==========================

# ---- PTB-XL ----
def load_ptbxl(base_path="data/ptb-xl"):

    ptbxl_df = pd.read_csv(os.path.join(base_path, "ptbxl_database.csv"))
    scp_df = pd.read_csv(os.path.join(base_path, "scp_statements.csv"), index_col=0)

    ptbxl_df["scp_codes"] = ptbxl_df["scp_codes"].apply(lambda x: ast.literal_eval(x))
    scp_df = scp_df[scp_df["diagnostic"] == 1]
    scp_to_superclass = dict(zip(scp_df.index, scp_df["diagnostic_class"]))

    def get_superclass(scp_dict):
        for key in scp_dict.keys():
            if key in scp_to_superclass:
                return scp_to_superclass[key]
        return None

    ptbxl_df["superclass"] = ptbxl_df["scp_codes"].apply(get_superclass)
    ptbxl_df = ptbxl_df[ptbxl_df["superclass"].notna()]

    signals, labels = [], []

    for _, row in ptbxl_df.iterrows():
        record_path = os.path.join(base_path, row["filename_hr"])
        signal, meta = wfdb.rdsamp(record_path)
        lead = signal[:, 1]
        signals.append((lead, meta["fs"]))
        labels.append(row["superclass"])

    return signals, labels


# ---- CPSC 2018 ----
def load_cpsc2018(base_path="data/cpsc2018"):
    signals, labels = [], []

    for root, _, files in os.walk(base_path):
        for file in files:
            if file.endswith(".hea"):
                record_name = file.replace(".hea", "")
                record_path = os.path.join(root, record_name)
                record = wfdb.rdrecord(record_path)
                lead = record.p_signal[:, 1]

                dx = None
                for comment in record.comments:
                    if comment.startswith("Dx"):
                        dx = comment.split(": ")[1]
                        break

                if dx and "," not in dx:
                    signals.append((lead, record.fs))
                    labels.append(dx)

    return signals, labels


# ---- Bonn EEG ----
def load_bonn(base_path="data/bonn_eeg"):
    signals, labels = [], []

    for folder in os.listdir(base_path):
        folder_path = os.path.join(base_path, folder)
        if not os.path.isdir(folder_path):
            continue

        for file in os.listdir(folder_path):
            if file.endswith(".txt"):
                signal = np.loadtxt(os.path.join(folder_path, file))
                signals.append((signal, 173.61))
                labels.append(folder)

    return signals, labels


# ---- Apnea ECG ----
def load_apnea(data_dir="data/apnea_ecg", max_samples=200):

    signals = []
    labels = []

    for file in os.listdir(data_dir):

        if file.endswith(".hea"):

            record_name = file.replace(".hea", "")
            record_path = os.path.join(data_dir, record_name)

            try:
                record = wfdb.rdrecord(record_path)

                # Apnea ECG is single lead
                signal = record.p_signal[:, 0]

                # Normalize
                signal = (signal - np.mean(signal)) / np.std(signal)

                signals.append(signal)

                # Simple binary label (Normal / Apnea)
                # Apnea records start with 'a'
                if record_name.startswith("a"):
                    labels.append("Apnea")
                else:
                    labels.append("Normal")

            except Exception as e:
                print("Skipping:", record_name, "| Error:", e)

        if len(signals) >= max_samples:
            break

    return signals, labels


# ==========================
# CLASSIFIER
# ==========================
class MLP(nn.Module):
    def __init__(self, input_dim, num_classes):
        super().__init__()
        self.fc1 = nn.Linear(input_dim, 128)
        self.relu = nn.ReLU()
        self.dropout = nn.Dropout(0.3)
        self.fc2 = nn.Linear(128, num_classes)

    def forward(self, x):
        x = self.fc1(x)
        x = self.relu(x)
        x = self.dropout(x)
        return self.fc2(x)


def train_and_evaluate(embeddings, labels_encoded):

    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    accs, precs, recs = [], [], []

    for train_idx, test_idx in skf.split(embeddings, labels_encoded):

        X_train = torch.tensor(embeddings[train_idx], dtype=torch.float32).to(device)
        X_test = torch.tensor(embeddings[test_idx], dtype=torch.float32).to(device)
        y_train = torch.tensor(labels_encoded[train_idx], dtype=torch.long).to(device)
        y_test = torch.tensor(labels_encoded[test_idx], dtype=torch.long).to(device)

        model = MLP(embeddings.shape[1], len(np.unique(labels_encoded))).to(device)

        class_counts = np.bincount(labels_encoded[train_idx])
        weights = torch.tensor(1. / class_counts, dtype=torch.float32).to(device)

        criterion = nn.CrossEntropyLoss(weight=weights)
        optimizer = optim.Adam(model.parameters(), lr=0.001)

        for _ in range(20):
            model.train()
            optimizer.zero_grad()
            loss = criterion(model(X_train), y_train)
            loss.backward()
            optimizer.step()

        model.eval()
        with torch.no_grad():
            preds = torch.argmax(model(X_test), dim=1)

        y_test_np = y_test.cpu().numpy()
        preds_np = preds.cpu().numpy()

        accs.append(accuracy_score(y_test_np, preds_np))
        precs.append(precision_score(y_test_np, preds_np, average="macro", zero_division=0))
        recs.append(recall_score(y_test_np, preds_np, average="macro", zero_division=0))

    return np.mean(accs), np.mean(precs), np.mean(recs)


# ==========================
# EMBEDDING EXTRACTION
# ==========================
def extract_embeddings(signals, model_name):

    model = AutoModel.from_pretrained(model_name).to(device)
    model.eval()

    embeddings = []

    for signal, fs in signals:
        tensor = preprocess_signal(signal, fs).unsqueeze(0).to(device)

        with torch.no_grad():
            output = model(tensor)

        embedding = output.last_hidden_state.mean(dim=1)
        embeddings.append(embedding.cpu().numpy()[0])

    return np.array(embeddings)


# ==========================
# MAIN EXPERIMENT
# ==========================

DATASETS = {
    "PTB-XL": load_ptbxl,
    "CPSC": load_cpsc2018,
    "Bonn": load_bonn,
    "Apnea": load_apnea
}

MODELS = [
    "facebook/wav2vec2-base",
    "facebook/wav2vec2-large",
    "microsoft/wavlm-base",
    "facebook/hubert-base-ls960",
    "superb/wav2vec2-base-superb-er"
]

results = []

for dataset_name, loader in DATASETS.items():

    print(f"\nLoading {dataset_name}...")
    signals, labels = loader()

    le = LabelEncoder()
    labels_encoded = le.fit_transform(labels)

    for model_name in MODELS:
        print(f"\nRunning {dataset_name} + {model_name}")

        embeddings = extract_embeddings(signals, model_name)

        acc, prec, rec = train_and_evaluate(embeddings, labels_encoded)

        results.append({
            "Dataset": dataset_name,
            "Model": model_name,
            "Accuracy": acc,
            "Precision": prec,
            "Recall": rec
        })

        print(f"Accuracy: {acc:.4f}")
        print(f"Precision: {prec:.4f}")
        print(f"Recall: {rec:.4f}")

# ==========================
# RESULTS TABLE
# ==========================

df = pd.DataFrame(results)

print("\n================ DETAILED RESULTS ================")
print(df)

summary = df.groupby("Model")[["Accuracy","Precision","Recall"]].mean()
summary["Efficiency"] = summary.mean(axis=1)

print("\n=========== AVERAGE PERFORMANCE PER MODEL ==========")
print(summary)

best_model = summary["Efficiency"].idxmax()

print("\n🏆 BEST EMBEDDING MODEL:", best_model)