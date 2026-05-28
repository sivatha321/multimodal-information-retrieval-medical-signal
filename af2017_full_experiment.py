import os
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from scipy.io import loadmat
from scipy.signal import resample
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
from transformers import AutoModel

# ==========================
# DEVICE
# ==========================
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Using device:", device)

# ==========================
# PATHS
# ==========================
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
AF_PATH = os.path.join(BASE_DIR, "data", "af2017")
TRAIN_PATH = os.path.join(AF_PATH, "training2017")
REFERENCE_PATH = os.path.join(TRAIN_PATH, "REFERENCE.csv")

TARGET_FS = 8000
WINDOW_SECONDS = 30
FIXED_LENGTH = TARGET_FS * WINDOW_SECONDS
BATCH_SIZE = 16

MODELS = [
    "facebook/wav2vec2-base",
    "facebook/wav2vec2-large",
    "microsoft/wavlm-base",
    "facebook/hubert-base-ls960",
    "superb/wav2vec2-base-superb-er"
]

# ==========================
# LOAD DATASET
# ==========================
def load_af2017():
    print("Loading AF2017 dataset...")
    df = pd.read_csv(REFERENCE_PATH, header=None)
    df.columns = ["record", "label"]

    signals = []
    labels = []

    for _, row in df.iterrows():
        mat_path = os.path.join(TRAIN_PATH, row["record"] + ".mat")
        if not os.path.exists(mat_path):
            continue

        try:
            mat = loadmat(mat_path)
            signal = mat["val"][0]

            if np.std(signal) == 0:
                continue

            signal = (signal - np.mean(signal)) / np.std(signal)

            signals.append(signal)
            labels.append(row["label"])
        except:
            continue

    print("Total signals loaded:", len(signals))
    return signals, labels


# ==========================
# PREPROCESS (FIXED LENGTH)
# ==========================
def preprocess_signal(signal):

    original_fs = 300
    num_samples = int(len(signal) * TARGET_FS / original_fs)
    resampled = resample(signal, num_samples)

    if len(resampled) > FIXED_LENGTH:
        resampled = resampled[:FIXED_LENGTH]
    else:
        padding = FIXED_LENGTH - len(resampled)
        resampled = np.pad(resampled, (0, padding))

    return torch.tensor(resampled, dtype=torch.float32)


# ==========================
# CLASSIFIER
# ==========================
class MLP(nn.Module):
    def __init__(self, input_dim, num_classes):
        super().__init__()
        self.fc1 = nn.Linear(input_dim, 256)
        self.relu = nn.ReLU()
        self.dropout = nn.Dropout(0.4)
        self.fc2 = nn.Linear(256, num_classes)

    def forward(self, x):
        x = self.relu(self.fc1(x))
        x = self.dropout(x)
        return self.fc2(x)


# ==========================
# TRAIN + EVALUATE (WITH CLASS WEIGHTS)
# ==========================
def train_and_evaluate(embeddings, labels_encoded):

    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    accs, precs, recs, f1s = [], [], [], []

    for train_idx, test_idx in skf.split(embeddings, labels_encoded):

        X_train = torch.tensor(embeddings[train_idx], dtype=torch.float32).to(device)
        X_test = torch.tensor(embeddings[test_idx], dtype=torch.float32).to(device)

        y_train = torch.tensor(labels_encoded[train_idx], dtype=torch.long).to(device)
        y_test = torch.tensor(labels_encoded[test_idx], dtype=torch.long).to(device)

        # Compute class weights
        class_counts = np.bincount(labels_encoded[train_idx])
        class_weights = 1. / class_counts
        class_weights = torch.tensor(class_weights, dtype=torch.float32).to(device)

        model = MLP(embeddings.shape[1], len(np.unique(labels_encoded))).to(device)

        criterion = nn.CrossEntropyLoss(weight=class_weights)
        optimizer = optim.Adam(model.parameters(), lr=0.001)

        for epoch in range(20):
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
        precs.append(precision_score(y_test_np, preds_np, average="macro"))
        recs.append(recall_score(y_test_np, preds_np, average="macro"))
        f1s.append(f1_score(y_test_np, preds_np, average="macro"))

    return np.mean(accs), np.mean(precs), np.mean(recs), np.mean(f1s)


# ==========================
# MAIN
# ==========================
signals, labels = load_af2017()

le = LabelEncoder()
labels_encoded = le.fit_transform(labels)

results = []

for model_name in MODELS:

    print("\n====================================")
    print("Running model:", model_name)
    print("====================================")

    safe_name = model_name.replace("/", "_")
    embed_file = f"af2017_embeddings_{safe_name}.npy"

    if os.path.exists(embed_file):
        print("Loading cached embeddings...")
        embeddings = np.load(embed_file)
    else:
        print("Computing embeddings...")
        model = AutoModel.from_pretrained(model_name)
        model.to(device)
        model.eval()

        embeddings = []
        batch = []

        for idx, signal in enumerate(signals):

            tensor = preprocess_signal(signal)
            batch.append(tensor)

            if len(batch) == BATCH_SIZE:
                batch_tensor = torch.stack(batch).to(device)
                with torch.no_grad():
                    output = model(batch_tensor)
                batch_embeddings = output.last_hidden_state.mean(dim=1)
                embeddings.extend(batch_embeddings.cpu().numpy())
                batch = []

        if batch:
            batch_tensor = torch.stack(batch).to(device)
            with torch.no_grad():
                output = model(batch_tensor)
            batch_embeddings = output.last_hidden_state.mean(dim=1)
            embeddings.extend(batch_embeddings.cpu().numpy())

        embeddings = np.array(embeddings)
        np.save(embed_file, embeddings)
        print("Embeddings saved.")

    acc, prec, rec, f1 = train_and_evaluate(embeddings, labels_encoded)

    print("Accuracy :", acc)
    print("Precision:", prec)
    print("Recall   :", rec)
    print("F1-score :", f1)

    results.append({
        "Model": model_name,
        "Accuracy": acc,
        "Precision": prec,
        "Recall": rec,
        "F1": f1
    })


df = pd.DataFrame(results)
df["Efficiency"] = df[["Accuracy","Precision","Recall","F1"]].mean(axis=1)

print("\n====================================")
print("FINAL COMPARISON TABLE")
print("====================================")
print(df)

best_model = df.loc[df["Efficiency"].idxmax(), "Model"]
print("\n🏆 BEST MODEL:", best_model)