import os
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
import optuna
from scipy.io import loadmat
from scipy.signal import resample
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
from transformers import AutoModel

optuna.logging.set_verbosity(optuna.logging.WARNING)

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
# DYNAMIC MLP (Optuna-controlled)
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
# OPTUNA OBJECTIVE
# ==========================
def build_optuna_objective(X_tr, y_tr, X_val, y_val, input_dim, num_classes, class_weights):

    def objective(trial):
        # ---- Hyperparameters to search (narrowed for better results) ----
        n_layers      = trial.suggest_int("n_layers", 1, 3)                          # Fix 4: was 1-4
        hidden_sizes  = [
            trial.suggest_categorical(f"hidden_size_l{i}", [128, 256, 512])          # Fix 4: removed 64
            for i in range(n_layers)
        ]
        activation_fn = trial.suggest_categorical(
            "activation_fn", ["relu", "leaky_relu", "elu", "tanh", "silu"]
        )
        dropout_rate  = trial.suggest_float("dropout_rate", 0.2, 0.5)               # Fix 4: was 0.0-0.5
        lr            = trial.suggest_float("lr", 1e-4, 1e-2, log=True)
        # -----------------------------------

        model = DynamicMLP(input_dim, num_classes, hidden_sizes, activation_fn, dropout_rate).to(device)
        criterion = nn.CrossEntropyLoss(weight=class_weights)
        optimizer = optim.Adam(model.parameters(), lr=lr)

        for _ in range(50):                                                           # Fix 2: was 20
            model.train()
            optimizer.zero_grad()
            loss = criterion(model(X_tr), y_tr)
            loss.backward()
            optimizer.step()

        model.eval()
        with torch.no_grad():
            preds = torch.argmax(model(X_val), dim=1)

        return f1_score(y_val.cpu().numpy(), preds.cpu().numpy(), average="macro")   # Fix 5: was accuracy

    return objective


# ==========================
# TRAIN + EVALUATE (WITH OPTUNA + CLASS WEIGHTS)
# ==========================
def train_and_evaluate(embeddings, labels_encoded, n_optuna_trials=100):          # Fix 1: was 30

    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    input_dim  = embeddings.shape[1]
    num_classes = len(np.unique(labels_encoded))

    accs, precs, recs, f1s = [], [], [], []

    for fold, (train_idx, test_idx) in enumerate(skf.split(embeddings, labels_encoded)):

        print(f"  Fold {fold+1}/5 — running Optuna ({n_optuna_trials} trials)...")

        X_train = torch.tensor(embeddings[train_idx], dtype=torch.float32).to(device)
        X_test  = torch.tensor(embeddings[test_idx],  dtype=torch.float32).to(device)
        y_train = torch.tensor(labels_encoded[train_idx], dtype=torch.long).to(device)
        y_test  = torch.tensor(labels_encoded[test_idx],  dtype=torch.long).to(device)

        # Compute class weights for this fold
        class_counts  = np.bincount(labels_encoded[train_idx])
        class_weights = torch.tensor(1. / class_counts, dtype=torch.float32).to(device)

        # Fix 3: increased inner split from 0.8 to 0.9
        inner_split_idx = int(0.9 * len(train_idx))
        X_tr  = X_train[:inner_split_idx]
        X_val = X_train[inner_split_idx:]
        y_tr  = y_train[:inner_split_idx]
        y_val = y_train[inner_split_idx:]

        study = optuna.create_study(direction="maximize")
        study.optimize(
            build_optuna_objective(X_tr, y_tr, X_val, y_val, input_dim, num_classes, class_weights),
            n_trials=n_optuna_trials,
            show_progress_bar=False
        )

        best_params = study.best_params
        print(f"    Best params: {best_params}")

        hidden_sizes = [
            best_params[f"hidden_size_l{i}"]
            for i in range(best_params["n_layers"])
        ]

        best_model = DynamicMLP(
            input_dim, num_classes,
            hidden_sizes,
            best_params["activation_fn"],
            best_params["dropout_rate"]
        ).to(device)

        criterion = nn.CrossEntropyLoss(weight=class_weights)
        optimizer = optim.Adam(best_model.parameters(), lr=best_params["lr"])

        for _ in range(50):                                                        # Fix 2: was 20
            best_model.train()
            optimizer.zero_grad()
            loss = criterion(best_model(X_train), y_train)
            loss.backward()
            optimizer.step()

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
signals, labels = load_af2017()

le = LabelEncoder()
labels_encoded = le.fit_transform(labels)

results = []

for model_name in MODELS:

    print("\n====================================")
    print("Running model:", model_name)
    print("====================================")

    safe_name  = model_name.replace("/", "_")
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

    acc, prec, rec, f1 = train_and_evaluate(embeddings, labels_encoded, n_optuna_trials=100)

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
df = pd.DataFrame(results)
df["Efficiency"] = df[["Accuracy","Precision","Recall","F1"]].mean(axis=1)

print("\n====================================")
print("FINAL COMPARISON TABLE")
print("====================================")
print(df)

best_model = df.loc[df["Efficiency"].idxmax(), "Model"]
print("\n🏆 BEST MODEL:", best_model)