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
# PATH SETTINGS (FIXED)
# ==========================
PTB_PATH = r"C:\ECG_Projects\ECG_Embedding_Comparison\data\ptb-xl"
CSV_PATH = os.path.join(PTB_PATH, "ptbxl_database.csv")

TARGET_FS = 4000

MODELS = [
    "facebook/wav2vec2-base",
    "facebook/wav2vec2-large",
    "microsoft/wavlm-base",
    "facebook/hubert-base-ls960",
    "superb/wav2vec2-base-superb-er"
]

# ==========================
# LOAD PTB-XL
# ==========================
def load_ptbxl():

    print("Loading PTB-XL dataset...")

    df = pd.read_csv(CSV_PATH)

    signals = []
    labels = []

    for _, row in df.iterrows():

        record_path = os.path.join(PTB_PATH, row["filename_hr"])
        try:
            record = wfdb.rdrecord(record_path)
            signal = record.p_signal[:, 0]  # Lead I only
            fs = record.fs

            num_samples = int(len(signal) * TARGET_FS / fs)
            signal = resample(signal, num_samples)

            std = np.std(signal)
            if std == 0:
                continue

            signal = (signal - np.mean(signal)) / std

            scp_dict = ast.literal_eval(row["scp_codes"])

            if "NORM" in scp_dict:
                labels.append("Normal")
            else:
                labels.append("Abnormal")

            signals.append(signal)

        except Exception:
            continue

    print("Total signals loaded:", len(signals))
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
        x = self.relu(self.fc1(x))
        x = self.dropout(x)
        return self.fc2(x)


# ==========================
# TRAIN + EVAL
# ==========================
def train_and_evaluate(embeddings, labels_encoded):

    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    accs, precs, recs = [], [], []

    for train_idx, test_idx in skf.split(embeddings, labels_encoded):

        X_train = torch.tensor(embeddings[train_idx], dtype=torch.float32).to(device)
        X_test = torch.tensor(embeddings[test_idx], dtype=torch.float32).to(device)

        y_train = torch.tensor(labels_encoded[train_idx], dtype=torch.long).to(device)
        y_test = torch.tensor(labels_encoded[test_idx], dtype=torch.long).to(device)

        model = MLP(embeddings.shape[1], 2).to(device)

        criterion = nn.CrossEntropyLoss()
        optimizer = optim.Adam(model.parameters(), lr=0.001)

        for _ in range(15):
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

    return np.mean(accs), np.mean(precs), np.mean(recs)


# ==========================
# MAIN EXECUTION
# ==========================
signals, labels = load_ptbxl()

if len(signals) == 0:
    print("ERROR: No signals loaded. Check PTB path.")
    exit()

le = LabelEncoder()
labels_encoded = le.fit_transform(labels)

results = []

for model_name in MODELS:

    print("\n====================================")
    print("Running model:", model_name)
    print("====================================")

    safe_name = model_name.replace("/", "_")
    embed_file = f"ptbxl_embeddings_{safe_name}.npy"

    if os.path.exists(embed_file):
        print("Loading cached embeddings...")
        embeddings = np.load(embed_file)

    else:
        print("Computing embeddings...")

        model = AutoModel.from_pretrained(model_name)
        model.to(device)
        model.eval()

        embeddings = []

        for idx, signal in enumerate(signals):

            tensor = torch.tensor(signal, dtype=torch.float32).unsqueeze(0).to(device)

            with torch.no_grad():
                output = model(tensor)

            embedding = output.last_hidden_state.mean(dim=1)
            embeddings.append(embedding.cpu().numpy()[0])

            torch.cuda.empty_cache()

            if (idx + 1) % 200 == 0:
                print(f"Processed {idx+1}/{len(signals)}")

        embeddings = np.array(embeddings)
        np.save(embed_file, embeddings)
        print("Embeddings saved.")

    acc, prec, rec = train_and_evaluate(embeddings, labels_encoded)

    print("Accuracy :", acc)
    print("Precision:", prec)
    print("Recall   :", rec)

    results.append({
        "Model": model_name,
        "Accuracy": acc,
        "Precision": prec,
        "Recall": rec
    })


# ==========================
# FINAL TABLE
# ==========================
df_results = pd.DataFrame(results)
df_results["Efficiency"] = df_results[["Accuracy","Precision","Recall"]].mean(axis=1)

print("\n====================================")
print("FINAL COMPARISON TABLE")
print("====================================")
print(df_results)

best_model = df_results.loc[df_results["Efficiency"].idxmax(), "Model"]
print("\n🏆 BEST MODEL:", best_model)