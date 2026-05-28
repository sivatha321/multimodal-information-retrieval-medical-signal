import os
import ast
import torch
import wfdb
import numpy as np
import pandas as pd
from scipy.signal import resample
from transformers import Wav2Vec2Model
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import accuracy_score, precision_score, recall_score
import torch.nn as nn
import torch.optim as optim

# ==========================
# DEVICE
# ==========================
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Using device:", device)

# ==========================
# LOAD PTB-XL METADATA
# ==========================
ptbxl_df = pd.read_csv("data/ptb-xl/ptbxl_database.csv")
scp_df = pd.read_csv("data/ptb-xl/scp_statements.csv", index_col=0)

# Convert scp_codes string → dictionary
ptbxl_df["scp_codes"] = ptbxl_df["scp_codes"].apply(lambda x: ast.literal_eval(x))

# Keep only diagnostic SCP statements
scp_df = scp_df[scp_df["diagnostic"] == 1]

# Correct mapping: SCP index → diagnostic_class
scp_to_superclass = dict(zip(scp_df.index, scp_df["diagnostic_class"]))

def get_superclass(scp_dict):
    for key in scp_dict.keys():
        if key in scp_to_superclass:
            return scp_to_superclass[key]
    return None

ptbxl_df["superclass"] = ptbxl_df["scp_codes"].apply(get_superclass)

# Remove rows without superclass
ptbxl_df = ptbxl_df[ptbxl_df["superclass"].notna()]
ptbxl_df = ptbxl_df.head(200)   # Use first 200 samples

print("Total usable samples:", len(ptbxl_df))

# ==========================
# LOAD EMBEDDING MODEL
# ==========================
model_name = "superb/wav2vec2-base-superb-er"
embedding_model = Wav2Vec2Model.from_pretrained(model_name).to(device)
embedding_model.eval()

# ==========================
# EXTRACT EMBEDDINGS
# ==========================
embeddings = []
labels = []

for _, row in ptbxl_df.iterrows():

    record_path = os.path.join("data/ptb-xl", row["filename_hr"])

    if not os.path.exists(record_path + ".hea"):
        continue

    signal, meta = wfdb.rdsamp(record_path)
    lead = signal[:, 1]  # Lead II

    # Resample 500Hz → 16kHz
    original_fs = meta["fs"]
    target_fs = 16000
    num_samples = int(len(lead) * target_fs / original_fs)
    resampled = resample(lead, num_samples)

    # Normalize
    resampled = (resampled - np.mean(resampled)) / np.std(resampled)

    input_tensor = torch.tensor(resampled, dtype=torch.float32).unsqueeze(0).to(device)

    with torch.no_grad():
        outputs = embedding_model(input_tensor)

    embedding = outputs.last_hidden_state.mean(dim=1)

    embeddings.append(embedding.cpu().numpy()[0])
    labels.append(row["superclass"])

embeddings = np.array(embeddings)
labels = np.array(labels)

print("Embedding shape:", embeddings.shape)

# ==========================
# ENCODE LABELS
# ==========================
le = LabelEncoder()
labels_encoded = le.fit_transform(labels)
num_classes = len(np.unique(labels_encoded))

# ==========================
# DEFINE NEURAL NETWORK
# ==========================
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

# ==========================
# STRATIFIED 5-FOLD CV
# ==========================
skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

accuracies = []
precisions = []
recalls = []

for fold, (train_idx, test_idx) in enumerate(skf.split(embeddings, labels_encoded)):
    print(f"\nFold {fold+1}")

    X_train = torch.tensor(embeddings[train_idx], dtype=torch.float32).to(device)
    X_test = torch.tensor(embeddings[test_idx], dtype=torch.float32).to(device)

    y_train = torch.tensor(labels_encoded[train_idx], dtype=torch.long).to(device)
    y_test = torch.tensor(labels_encoded[test_idx], dtype=torch.long).to(device)

    # Compute class weights (from training data only)
    class_counts = np.bincount(labels_encoded[train_idx])
    class_weights = 1. / class_counts
    class_weights = torch.tensor(class_weights, dtype=torch.float32).to(device)

    model = MLP(input_dim=embeddings.shape[1], num_classes=num_classes).to(device)

    criterion = nn.CrossEntropyLoss(weight=class_weights)
    optimizer = optim.Adam(model.parameters(), lr=0.001)

    # Train
    for epoch in range(20):
        model.train()
        optimizer.zero_grad()
        outputs = model(X_train)
        loss = criterion(outputs, y_train)
        loss.backward()
        optimizer.step()

    # Evaluate
    model.eval()
    with torch.no_grad():
        outputs = model(X_test)
        predictions = torch.argmax(outputs, dim=1)

    y_test_np = y_test.cpu().numpy()
    preds_np = predictions.cpu().numpy()

    acc = accuracy_score(y_test_np, preds_np)
    prec = precision_score(y_test_np, preds_np, average="macro", zero_division=0)
    rec = recall_score(y_test_np, preds_np, average="macro", zero_division=0)

    accuracies.append(acc)
    precisions.append(prec)
    recalls.append(rec)

# ==========================
# FINAL RESULTS
# ==========================
print("\n==============================")
print("FINAL CROSS-VALIDATION RESULTS")
print("==============================")
print("Accuracy  :", np.mean(accuracies))
print("Precision :", np.mean(precisions))
print("Recall    :", np.mean(recalls))