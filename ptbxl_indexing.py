import os
import ast
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
import wfdb
import faiss
import optuna
from scipy.signal import resample
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
from transformers import AutoModel

optuna.logging.set_verbosity(optuna.logging.WARNING)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Using device:", device)

PTB_PATH = r"C:\ECG_Projects\ECG_Embedding_Comparison\data\ptb-xl"
CSV_PATH = os.path.join(PTB_PATH, "ptbxl_database.csv")
TARGET_FS = 4000

# Shared latent space dimension (all models projected to this size)
SHARED_DIM = 512

MODELS = [
    "facebook/wav2vec2-base",
    "facebook/wav2vec2-large",
    "microsoft/wavlm-base",
    "facebook/hubert-base-ls960",
    "superb/wav2vec2-base-superb-er"
]

# ==========================
# EARLY STOPPING CLASS
# ==========================
class EarlyStopping:
    def __init__(self, patience=10, min_delta=1e-4):
        self.patience   = patience
        self.min_delta  = min_delta
        self.best_loss  = np.inf
        self.counter    = 0
        self.best_state = None

    def step(self, val_loss, model):
        if val_loss < self.best_loss - self.min_delta:
            self.best_loss  = val_loss
            self.counter    = 0
            self.best_state = {k: v.clone() for k, v in model.state_dict().items()}
        else:
            self.counter += 1

    def should_stop(self):
        return self.counter >= self.patience

    def restore_best(self, model):
        if self.best_state is not None:
            model.load_state_dict(self.best_state)


# ==========================
# LOAD PTB-XL
# ==========================
def load_ptbxl():
    print("Loading PTB-XL dataset...")
    df = pd.read_csv(CSV_PATH)
    signals, labels = [], []
    for _, row in df.iterrows():
        record_path = os.path.join(PTB_PATH, row["filename_hr"])
        try:
            record = wfdb.rdrecord(record_path)
            signal = record.p_signal[:, 0]
            fs = record.fs
            num_samples = int(len(signal) * TARGET_FS / fs)
            signal = resample(signal, num_samples)
            std = np.std(signal)
            if std == 0:
                continue
            signal = (signal - np.mean(signal)) / std
            scp_dict = ast.literal_eval(row["scp_codes"])
            labels.append("Normal" if "NORM" in scp_dict else "Abnormal")
            signals.append(signal)
        except Exception:
            continue
    print("Total signals loaded:", len(signals))
    return signals, labels


# ==========================
# STEP 3: BUILD FAISS INDEX
# One index per embedding model
# ==========================
def build_faiss_index(embeddings, model_name):
    """
    Builds a FAISS L2 index for a single model's embeddings.
    Saves the index to disk.
    Returns the index.
    """
    safe_name  = model_name.replace("/", "_")
    index_file = f"faiss_index_{safe_name}.index"

    embeddings_f32 = embeddings.astype(np.float32)
    dim   = embeddings_f32.shape[1]

    # IndexFlatL2 = exact search using L2 (Euclidean) distance
    index = faiss.IndexFlatL2(dim)
    index.add(embeddings_f32)

    faiss.write_index(index, index_file)
    print(f"  FAISS index saved → {index_file}  "
          f"({index.ntotal} vectors, dim={dim})")
    return index


# ==========================
# STEP 4: EMBEDDING ALIGNMENT LAYER
# Learnable projection W : input_dim → SHARED_DIM
# ==========================
class EmbeddingAligner(nn.Module):
    """
    Deeper learnable projection that maps any model's embedding
    into a common shared latent space of size SHARED_DIM.
    """
    def __init__(self, input_dim, shared_dim=SHARED_DIM):
        super().__init__()
        self.projection = nn.Sequential(
            nn.Linear(input_dim, input_dim // 2),   # Fix 3: extra layer
            nn.LayerNorm(input_dim // 2),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(input_dim // 2, shared_dim),  # second projection
            nn.LayerNorm(shared_dim),
            nn.ReLU()
        )

    def forward(self, x):
        return self.projection(x)


def train_aligner(embeddings, labels_encoded, input_dim,
                  shared_dim=SHARED_DIM, epochs=100):   # Fix 2: was 50
    """
    Trains the projection layer using a simple classification loss
    so the shared space is discriminative (separates Normal/Abnormal).
    Returns the trained aligner and projected embeddings.
    """
    X = torch.tensor(embeddings, dtype=torch.float32).to(device)
    y = torch.tensor(labels_encoded, dtype=torch.long).to(device)

    aligner    = EmbeddingAligner(input_dim, shared_dim).to(device)
    classifier = nn.Linear(shared_dim, 2).to(device)

    optimizer = optim.Adam(
        list(aligner.parameters()) + list(classifier.parameters()),
        lr=1e-3
    )
    criterion = nn.CrossEntropyLoss()

    print(f"  Training aligner: {input_dim}D → {shared_dim}D ...")
    for epoch in range(epochs):
        aligner.train()
        classifier.train()
        optimizer.zero_grad()
        projected = aligner(X)
        loss      = criterion(classifier(projected), y)
        loss.backward()
        optimizer.step()

        if (epoch + 1) % 10 == 0:
            print(f"    Epoch {epoch+1}/{epochs}  loss={loss.item():.4f}")

    # Extract aligned embeddings
    aligner.eval()
    with torch.no_grad():
        aligned = aligner(X).cpu().numpy()

    return aligner, aligned


# ==========================
# STEP 5: BUILD ALIGNED FAISS INDEX
# Index built on projected (shared-space) embeddings
# ==========================
def build_aligned_faiss_index(aligned_embeddings, model_name):
    """
    Builds a FAISS index on the aligned (shared-space) embeddings.
    All models now have the same dimension → cross-model comparison possible.
    """
    safe_name  = model_name.replace("/", "_")
    index_file = f"faiss_aligned_index_{safe_name}.index"

    aligned_f32 = aligned_embeddings.astype(np.float32)
    dim         = aligned_f32.shape[1]

    index = faiss.IndexFlatL2(dim)
    index.add(aligned_f32)

    faiss.write_index(index, index_file)
    print(f"  Aligned FAISS index saved → {index_file}  "
          f"({index.ntotal} vectors, dim={dim})")
    return index


# ==========================
# DYNAMIC MLP CLASSIFIER
# ==========================
class DynamicMLP(nn.Module):
    def __init__(self, input_dim, num_classes, hidden_sizes, activation_fn, dropout_rate):
        super().__init__()
        act_map = {
            "relu":       nn.ReLU(),
            "leaky_relu": nn.LeakyReLU(),
            "elu":        nn.ELU(),
            "tanh":       nn.Tanh(),
            "silu":       nn.SiLU()
        }
        activation = act_map[activation_fn]
        layers = []
        in_features = input_dim
        for hidden_size in hidden_sizes:
            layers.append(nn.Linear(in_features, hidden_size))
            layers.append(activation)
            layers.append(nn.Dropout(dropout_rate))
            in_features = hidden_size
        layers.append(nn.Linear(in_features, num_classes))
        self.network = nn.Sequential(*layers)

    def forward(self, x):
        return self.network(x)


# ==========================
# TRAINING HELPER WITH EARLY STOPPING
# ==========================
def train_model(model, X_train, y_train, X_val, y_val,
                criterion, optimizer, max_epochs=100, patience=10):
    es = EarlyStopping(patience=patience, min_delta=1e-4)

    for epoch in range(max_epochs):
        model.train()
        optimizer.zero_grad()
        loss = criterion(model(X_train), y_train)
        loss.backward()
        optimizer.step()

        model.eval()
        with torch.no_grad():
            val_loss = criterion(model(X_val), y_val).item()

        es.step(val_loss, model)
        if es.should_stop():
            print(f"      Early stopping at epoch {epoch+1}/{max_epochs} "
                  f"(best val_loss={es.best_loss:.4f})")
            break

    es.restore_best(model)
    return model


# ==========================
# OPTUNA OBJECTIVE
# ==========================
def build_optuna_objective(X_tr, y_tr, X_val, y_val, input_dim):
    def objective(trial):
        torch.cuda.empty_cache()
        n_layers      = trial.suggest_int("n_layers", 1, 4)
        hidden_sizes  = [
            trial.suggest_categorical(f"hidden_size_l{i}", [32, 64, 128, 256, 512])
            for i in range(n_layers)
        ]
        activation_fn = trial.suggest_categorical(
            "activation_fn", ["relu", "leaky_relu", "elu", "tanh", "silu"]
        )
        dropout_rate  = trial.suggest_float("dropout_rate", 0.0, 0.6)
        lr            = trial.suggest_float("lr", 1e-4, 1e-2, log=True)

        model     = DynamicMLP(input_dim, 2, hidden_sizes, activation_fn, dropout_rate).to(device)
        criterion = nn.CrossEntropyLoss()
        optimizer = optim.Adam(model.parameters(), lr=lr)

        model = train_model(model, X_tr, y_tr, X_val, y_val,
                            criterion, optimizer, max_epochs=100, patience=10)

        model.eval()
        with torch.no_grad():
            preds = torch.argmax(model(X_val), dim=1)

        return f1_score(y_val.cpu().numpy(), preds.cpu().numpy(), average="macro")

    return objective


# ==========================
# TRAIN + EVALUATE
# Split ratio: 60% train | 20% val | 20% test
# ==========================
def train_and_evaluate(embeddings, labels_encoded, n_optuna_trials=200):

    accs, precs, recs, f1s = [], [], [], []
    skf       = StratifiedKFold(n_splits=2, shuffle=True, random_state=42)
    input_dim = embeddings.shape[1]

    for fold, (trainval_idx, test_idx) in enumerate(skf.split(embeddings, labels_encoded)):
        print(f"  Fold {fold+1}/2 — running Optuna ({n_optuna_trials} trials)...")

        train_idx, val_idx = train_test_split(
            trainval_idx, test_size=0.25,
            stratify=labels_encoded[trainval_idx], random_state=42
        )

        X_train = torch.tensor(embeddings[train_idx], dtype=torch.float32).to(device)
        X_val   = torch.tensor(embeddings[val_idx],   dtype=torch.float32).to(device)
        X_test  = torch.tensor(embeddings[test_idx],  dtype=torch.float32).to(device)
        y_train = torch.tensor(labels_encoded[train_idx], dtype=torch.long).to(device)
        y_val   = torch.tensor(labels_encoded[val_idx],   dtype=torch.long).to(device)
        y_test  = torch.tensor(labels_encoded[test_idx],  dtype=torch.long).to(device)

        study = optuna.create_study(direction="maximize")
        study.optimize(
            build_optuna_objective(X_train, y_train, X_val, y_val, input_dim),
            n_trials=n_optuna_trials,
            show_progress_bar=False,
            catch=(RuntimeError, torch.cuda.OutOfMemoryError)
        )

        best_params  = study.best_params
        print(f"    Best params: {best_params}")

        hidden_sizes = [best_params[f"hidden_size_l{i}"]
                        for i in range(best_params["n_layers"])]

        best_model = DynamicMLP(input_dim, 2, hidden_sizes,
                                best_params["activation_fn"],
                                best_params["dropout_rate"]).to(device)

        X_trainval = torch.cat([X_train, X_val], dim=0)
        y_trainval = torch.cat([y_train, y_val], dim=0)
        criterion  = nn.CrossEntropyLoss()
        optimizer  = optim.Adam(best_model.parameters(), lr=best_params["lr"])

        best_model = train_model(best_model, X_trainval, y_trainval,
                                 X_val, y_val, criterion, optimizer,
                                 max_epochs=100, patience=10)

        best_model.eval()
        with torch.no_grad():
            preds = torch.argmax(best_model(X_test), dim=1)

        y_test_np = y_test.cpu().numpy()
        preds_np  = preds.cpu().numpy()

        accs.append(accuracy_score(y_test_np, preds_np))
        precs.append(precision_score(y_test_np, preds_np, average="macro"))
        recs.append(recall_score(y_test_np, preds_np, average="macro"))
        f1s.append(f1_score(y_test_np, preds_np, average="macro"))

    return np.mean(accs), np.mean(precs), np.mean(recs), np.mean(f1s)


# ==========================
# MAIN
# ==========================
signals, labels = load_ptbxl()
if len(signals) == 0:
    print("ERROR: No signals loaded.")
    exit()

le = LabelEncoder()
labels_encoded = le.fit_transform(labels)
results        = []

# Store all aligned embeddings for cross-model comparison
all_aligned = {}

for model_name in MODELS:
    print("\n====================================")
    print("Running model:", model_name)
    print("====================================")

    safe_name  = model_name.replace("/", "_")
    embed_file = f"ptbxl_embeddings_{safe_name}.npy"

    # ── Generate / load raw embeddings ──────────────────────────────────────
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
            embeddings.append(output.last_hidden_state.mean(dim=1).cpu().numpy()[0])
            torch.cuda.empty_cache()
            if (idx + 1) % 200 == 0:
                print(f"Processed {idx+1}/{len(signals)}")
        embeddings = np.array(embeddings)
        np.save(embed_file, embeddings)
        print("Embeddings saved.")

    # ── STEP 3: Build per-model FAISS index (raw embeddings) ────────────────
    print("\n[Step 3] Building FAISS index (raw embeddings)...")
    build_faiss_index(embeddings, model_name)

    # ── STEP 4: Train embedding alignment layer ──────────────────────────────
    print("\n[Step 4] Training embedding alignment layer...")
    input_dim          = embeddings.shape[1]
    aligner, aligned   = train_aligner(embeddings, labels_encoded,
                                       input_dim, shared_dim=SHARED_DIM)
    all_aligned[model_name] = aligned

    # Save aligned embeddings
    aligned_file = f"ptbxl_aligned_{safe_name}.npy"
    np.save(aligned_file, aligned)
    print(f"  Aligned embeddings saved → {aligned_file}")

    # ── STEP 5: Build per-model FAISS index (aligned embeddings) ────────────
    print("\n[Step 5] Building FAISS index (aligned embeddings)...")
    build_aligned_faiss_index(aligned, model_name)

    # ── Classification on aligned embeddings ────────────────────────────────
    print("\n[Classification] Running on aligned embeddings...")
    acc, prec, rec, f1 = train_and_evaluate(aligned, labels_encoded,
                                            n_optuna_trials=200)
    print("Accuracy :", acc)
    print("Precision:", prec)
    print("Recall   :", rec)
    print("F1-score :", f1)

    results.append({
        "Model":     model_name,
        "Accuracy":  acc,
        "Precision": prec,
        "Recall":    rec,
        "F1":        f1
    })

# ==========================
# FINAL TABLE
# ==========================
df_results = pd.DataFrame(results)
df_results["Efficiency"] = df_results[["Accuracy","Precision","Recall","F1"]].mean(axis=1)
print("\n====================================")
print("FINAL COMPARISON TABLE")
print("====================================")
print(df_results)
print("\n🏆 BEST MODEL:", df_results.loc[df_results["Efficiency"].idxmax(), "Model"])

# ==========================
# CROSS-MODEL COMPARISON INFO
# ==========================
print("\n====================================")
print("CROSS-MODEL INDEX SUMMARY")
print("====================================")
print(f"All models projected to shared dim: {SHARED_DIM}")
print("Aligned index files:")
for model_name in MODELS:
    safe_name = model_name.replace("/", "_")
    print(f"  faiss_aligned_index_{safe_name}.index")
print("\nAll aligned indexes share the same dimension →")
print("Cross-model retrieval and comparison is now possible ✅")
