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

PTB_PATH   = r"C:\ECG_Projects\ECG_Embedding_Comparison\data\ptb-xl"
CSV_PATH   = os.path.join(PTB_PATH, "ptbxl_database.csv")
TARGET_FS  = 4000
SHARED_DIM = 512

K_CLUSTERS = 20
TOP_P      = 3
TOP_N      = 10
MMR_LAMBDA = 0.5

MODELS = [
    "facebook/wav2vec2-base",
    "facebook/wav2vec2-large",
    "microsoft/wavlm-base",
    "facebook/hubert-base-ls960",
    "superb/wav2vec2-base-superb-er"
]


# ============================================================
# EARLY STOPPING
# ============================================================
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


# ============================================================
# LOAD PTB-XL
# ============================================================
def load_ptbxl():
    print("Loading PTB-XL dataset...")
    df = pd.read_csv(CSV_PATH)
    signals, labels = [], []
    for _, row in df.iterrows():
        record_path = os.path.join(PTB_PATH, row["filename_hr"])
        try:
            record = wfdb.rdrecord(record_path)
            signal = record.p_signal[:, 0]
            fs     = record.fs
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


# ============================================================
# EMBEDDING ALIGNMENT
# ============================================================
class EmbeddingAligner(nn.Module):
    def __init__(self, input_dim, shared_dim=SHARED_DIM):
        super().__init__()
        self.projection = nn.Sequential(
            nn.Linear(input_dim, input_dim // 2),
            nn.LayerNorm(input_dim // 2),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(input_dim // 2, shared_dim),
            nn.LayerNorm(shared_dim),
            nn.ReLU()
        )

    def forward(self, x):
        return self.projection(x)


def train_aligner(embeddings, labels_encoded, input_dim,
                  shared_dim=SHARED_DIM, epochs=100):
    X = torch.tensor(embeddings, dtype=torch.float32).to(device)
    y = torch.tensor(labels_encoded, dtype=torch.long).to(device)

    aligner    = EmbeddingAligner(input_dim, shared_dim).to(device)
    classifier = nn.Linear(shared_dim, 2).to(device)
    optimizer  = optim.Adam(
        list(aligner.parameters()) + list(classifier.parameters()), lr=1e-3)
    criterion  = nn.CrossEntropyLoss()

    print(f"  Training aligner: {input_dim}D -> {shared_dim}D ...")
    for epoch in range(epochs):
        aligner.train(); classifier.train()
        optimizer.zero_grad()
        projected = aligner(X)
        loss = criterion(classifier(projected), y)
        loss.backward(); optimizer.step()
        if (epoch + 1) % 20 == 0:
            print(f"    Epoch {epoch+1}/{epochs}  loss={loss.item():.4f}")

    aligner.eval()
    with torch.no_grad():
        aligned = aligner(X).cpu().numpy()
    return aligner, aligned


# ============================================================
# STEP 3: RAW FAISS INDEX
# ============================================================
def build_faiss_index(embeddings, model_name):
    safe_name  = model_name.replace("/", "_")
    index_file = f"faiss_index_{safe_name}.index"
    emb_f32    = embeddings.astype(np.float32)
    index      = faiss.IndexFlatL2(emb_f32.shape[1])
    index.add(emb_f32)
    faiss.write_index(index, index_file)
    print(f"  Raw FAISS index -> {index_file} ({index.ntotal} vectors)")
    return index


# ============================================================
# STEP 6: K-MEDOID CLUSTERING (memory-efficient batched version)
# ============================================================
def _batched_cost(embeddings, members, candidate, batch_size=256):
    """
    Computes total L2 distance from candidate to all members
    in small batches to avoid memory allocation errors.
    """
    total_cost = 0.0
    candidate_vec = embeddings[candidate]
    for start in range(0, len(members), batch_size):
        batch = embeddings[members[start: start + batch_size]]
        total_cost += np.sum(np.linalg.norm(batch - candidate_vec, axis=1))
    return total_cost


def kmedoid_clustering(embeddings, k=K_CLUSTERS, max_iter=100):
    print(f"  Running K-Medoid clustering (k={k})...")
    n   = len(embeddings)
    rng = np.random.default_rng(42)
    medoid_indices = rng.choice(n, size=k, replace=False)

    for iteration in range(max_iter):
        # ── Assignment step (FAISS-based, memory-safe) ───────────────────────
        
        # Build FAISS index on current medoids
        medoid_vecs = embeddings[medoid_indices].astype(np.float32)
        faiss_index = faiss.IndexFlatL2(embeddings.shape[1])
        faiss_index.add(medoid_vecs)

        cluster_labels = np.zeros(n, dtype=int)
        batch_size_assign = 512

        for start in range(0, n, batch_size_assign):
            end = min(start + batch_size_assign, n)
            batch = embeddings[start:end].astype(np.float32)

            # Search nearest medoid
            _, labels = faiss_index.search(batch, 1)
            cluster_labels[start:end] = labels.flatten()

        # ── Update step (unchanged) ──────────────────────────────────────────
        new_medoids = medoid_indices.copy()
        changed     = False

        for c in range(k):
            members = np.where(cluster_labels == c)[0]
            if len(members) == 0:
                continue

            best_cost   = np.inf
            best_member = medoid_indices[c]

            for m in members:
                cost = _batched_cost(embeddings, members, m, batch_size=256)
                if cost < best_cost:
                    best_cost   = cost
                    best_member = m

            if best_member != new_medoids[c]:
                new_medoids[c] = best_member
                changed = True

        medoid_indices = new_medoids

        if not changed:
            print(f"    Converged at iteration {iteration+1}")
            break

    print(f"  K-Medoid done. Medoid indices: {medoid_indices[:5]} ...")
    return medoid_indices, cluster_labels


# ============================================================
# STEP 7: CLUSTER HEAD FAISS DB + PER-CLUSTER FAISS DBs
# ============================================================
def build_cluster_indexes(aligned, medoid_indices, cluster_labels,
                          model_name, k=K_CLUSTERS):
    safe_name   = model_name.replace("/", "_")
    dim         = aligned.shape[1]   # already float32

    # Head vector DB — only medoid vectors
    head_vectors = aligned[medoid_indices]
    head_index   = faiss.IndexFlatL2(dim)
    head_index.add(head_vectors)
    head_file = f"faiss_heads_{safe_name}.index"
    faiss.write_index(head_index, head_file)
    print(f"  Head FAISS index -> {head_file} ({head_index.ntotal} heads)")

    cluster_indexes = []
    cluster_data    = []

    for c in range(k):
        members = np.where(cluster_labels == c)[0]
        cluster_data.append(members)

        if len(members) == 0:
            cluster_indexes.append(None)
            continue

        c_index = faiss.IndexFlatL2(dim)

        # ✅ FIX + SPEED: batched addition
        batch_size = 512
        for start in range(0, len(members), batch_size):
            batch_ids = members[start:start + batch_size]
            c_index.add(aligned[batch_ids])

        cluster_indexes.append(c_index)
        faiss.write_index(c_index, f"faiss_cluster_{safe_name}_c{c}.index")

    print(f"  {k} cluster FAISS indexes built.")
    return head_index, head_vectors, cluster_indexes, cluster_data
# ============================================================
# STEP 8: MMR RETRIEVAL ON HEAD INDEX
# ============================================================
def _cosine_sim(a, b):
    denom = np.linalg.norm(a) * np.linalg.norm(b)
    return float(np.dot(a, b) / denom) if denom > 0 else 0.0


def mmr_search_heads(query_vec, head_index, head_vectors,
                     top_p=TOP_P, lam=MMR_LAMBDA):
    """
    MMR search on cluster head index.
    head_vectors : numpy array (k, dim) — actual medoid vectors
    Returns list of selected head positions (indices into head_vectors).
    """
    fetch_k   = min(head_index.ntotal, top_p * 3)
    query_f32 = query_vec.astype(np.float32).reshape(1, -1)

    distances, candidates = head_index.search(query_f32, fetch_k)
    candidates = candidates[0]
    distances  = distances[0]

    similarities = 1.0 / (1.0 + distances)

    selected  = []
    remaining = list(range(len(candidates)))

    while len(selected) < top_p and remaining:
        if not selected:
            best_idx = remaining[np.argmax([similarities[i] for i in remaining])]
        else:
            mmr_scores = []
            for i in remaining:
                rel = similarities[i]
                red = max(
                    _cosine_sim(head_vectors[candidates[i]],
                                head_vectors[candidates[s]])
                    for s in selected
                )
                mmr_scores.append(lam * rel - (1 - lam) * red)
            best_idx = remaining[np.argmax(mmr_scores)]

        selected.append(best_idx)
        remaining.remove(best_idx)

    selected_head_positions = [int(candidates[i]) for i in selected]
    print(f"  MMR selected cluster heads: {selected_head_positions}")
    return selected_head_positions


# ============================================================
# STEP 9: SEARCH SELECTED CLUSTERS
# ============================================================
def search_selected_clusters(query_vec, selected_head_positions,
                             cluster_indexes, cluster_data,
                             top_n_per_cluster=20):
    query_f32  = query_vec.astype(np.float32).reshape(1, -1)
    candidates = []

    for head_pos in selected_head_positions:
        # Guard: skip out-of-range or empty clusters
        if head_pos >= len(cluster_indexes):
            continue
        c_index = cluster_indexes[head_pos]
        members = cluster_data[head_pos]

        if c_index is None or len(members) == 0:
            continue

        k_search = min(top_n_per_cluster, len(members))
        dists, local_ids = c_index.search(query_f32, k_search)

        for local_id, dist in zip(local_ids[0], dists[0]):
            if 0 <= local_id < len(members):
                candidates.append((int(members[local_id]), float(dist)))

    print(f"  Total candidates from clusters: {len(candidates)}")
    return candidates


# ============================================================
# STEP 10: RERANKING
# ============================================================
def rerank_candidates(query_vec, candidates, aligned, top_n=TOP_N):
    query_norm = query_vec / (np.linalg.norm(query_vec) + 1e-8)
    scored     = []

    for orig_idx, _ in candidates:
        cand_vec  = aligned[orig_idx]
        cand_norm = cand_vec / (np.linalg.norm(cand_vec) + 1e-8)
        score     = float(np.dot(query_norm, cand_norm))
        scored.append((orig_idx, score))

    scored.sort(key=lambda x: x[1], reverse=True)
    return scored[:top_n]


# ============================================================
# FULL RETRIEVAL PIPELINE (Steps 8 to 10)
# ============================================================
def retrieve(query_signal, hf_model, aligner, aligned,
             head_index, head_vectors,
             cluster_indexes, cluster_data, labels_encoded,
             top_p=TOP_P, top_n=TOP_N):
    """
    Step 1 : raw signal -> HF model -> raw embedding (768D)
             raw embedding -> aligner -> aligned query vector (512D)
    Step 2 : MMR search on head index -> select top_p cluster heads
    Step 3 : Search selected clusters -> candidate results
    Step 4 : Rerank by cosine similarity -> top_n final results
    """
    print("\n----------------------------------")
    print("RETRIEVAL PIPELINE")
    print("----------------------------------")

    # Step 1a: Raw signal -> HF model on CPU -> raw embedding
    # HF model runs on CPU to avoid GPU OOM
    tensor_cpu = torch.tensor(
        query_signal, dtype=torch.float32).unsqueeze(0)  # stays on CPU
    hf_model.eval()
    with torch.no_grad():
        hf_out    = hf_model(tensor_cpu)
        raw_embed = hf_out.last_hidden_state.mean(dim=1)  # (1, 768) on CPU

    # Step 1b: Move only the small embedding to GPU for aligner
    raw_embed_gpu = raw_embed.to(device)
    aligner.eval()
    with torch.no_grad():
        query_vec = aligner(raw_embed_gpu).cpu().numpy()[0]  # (512,)

    print(f"  Query embedding shape : {query_vec.shape}")

    # Step 2: MMR on head index
    print(f"\n  [Step 2] MMR search on head index (top_p={top_p})...")
    selected_heads = mmr_search_heads(
        query_vec, head_index, head_vectors, top_p=top_p)

    # Step 3: Search selected clusters
    print(f"\n  [Step 3] Searching selected clusters...")
    candidates = search_selected_clusters(
        query_vec, selected_heads, cluster_indexes, cluster_data)

    if len(candidates) == 0:
        print("  No candidates found. Try increasing TOP_P or K_CLUSTERS.")
        return []

    # Step 4: Rerank
    print(f"\n  [Step 4] Reranking {len(candidates)} candidates...")
    top_results = rerank_candidates(query_vec, candidates, aligned, top_n)

    # Print results
    label_names = {0: "Abnormal", 1: "Normal"}
    print(f"\n  -- Top {top_n} Results --")
    for rank, (idx, score) in enumerate(top_results, 1):
        lbl = label_names.get(int(labels_encoded[idx]), "?")
        print(f"  Rank {rank:2d} | Signal idx: {idx:5d} | "
              f"Cosine: {score:.4f} | Label: {lbl}")

    return top_results


# ============================================================
# DYNAMIC MLP CLASSIFIER
# ============================================================
class DynamicMLP(nn.Module):
    def __init__(self, input_dim, num_classes, hidden_sizes,
                 activation_fn, dropout_rate):
        super().__init__()
        act_map = {
            "relu": nn.ReLU(), "leaky_relu": nn.LeakyReLU(),
            "elu":  nn.ELU(),  "tanh":       nn.Tanh(),
            "silu": nn.SiLU()
        }
        activation  = act_map[activation_fn]
        layers      = []
        in_features = input_dim
        for hs in hidden_sizes:
            layers += [nn.Linear(in_features, hs), activation,
                       nn.Dropout(dropout_rate)]
            in_features = hs
        layers.append(nn.Linear(in_features, num_classes))
        self.network = nn.Sequential(*layers)

    def forward(self, x):
        return self.network(x)


def train_model(model, X_train, y_train, X_val, y_val,
                criterion, optimizer, max_epochs=100, patience=10):
    es = EarlyStopping(patience=patience, min_delta=1e-4)
    for epoch in range(max_epochs):
        model.train()
        optimizer.zero_grad()
        loss = criterion(model(X_train), y_train)
        loss.backward(); optimizer.step()

        model.eval()
        with torch.no_grad():
            val_loss = criterion(model(X_val), y_val).item()
        es.step(val_loss, model)
        if es.should_stop():
            break
    es.restore_best(model)
    return model


def build_optuna_objective(X_tr, y_tr, X_val, y_val, input_dim):
    def objective(trial):
        torch.cuda.empty_cache()
        n_layers     = trial.suggest_int("n_layers", 1, 4)
        hidden_sizes = [trial.suggest_categorical(
            f"hidden_size_l{i}", [32, 64, 128, 256, 512])
            for i in range(n_layers)]
        activation_fn = trial.suggest_categorical(
            "activation_fn", ["relu", "leaky_relu", "elu", "tanh", "silu"])
        dropout_rate  = trial.suggest_float("dropout_rate", 0.0, 0.6)
        lr            = trial.suggest_float("lr", 1e-4, 1e-2, log=True)

        model     = DynamicMLP(input_dim, 2, hidden_sizes,
                               activation_fn, dropout_rate).to(device)
        criterion = nn.CrossEntropyLoss()
        optimizer = optim.Adam(model.parameters(), lr=lr)
        model     = train_model(model, X_tr, y_tr, X_val, y_val,
                                criterion, optimizer,
                                max_epochs=100, patience=10)
        model.eval()
        with torch.no_grad():
            preds = torch.argmax(model(X_val), dim=1)
        return f1_score(y_val.cpu().numpy(), preds.cpu().numpy(),
                        average="macro")
    return objective


def train_and_evaluate(embeddings, labels_encoded, n_optuna_trials=200):
    accs, precs, recs, f1s = [], [], [], []
    skf       = StratifiedKFold(n_splits=2, shuffle=True, random_state=42)
    input_dim = embeddings.shape[1]

    for fold, (trainval_idx, test_idx) in enumerate(
            skf.split(embeddings, labels_encoded)):
        print(f"  Fold {fold+1}/2 — Optuna ({n_optuna_trials} trials)...")
        train_idx, val_idx = train_test_split(
            trainval_idx, test_size=0.25,
            stratify=labels_encoded[trainval_idx], random_state=42)

        X_train = torch.tensor(embeddings[train_idx],
                               dtype=torch.float32).to(device)
        X_val   = torch.tensor(embeddings[val_idx],
                               dtype=torch.float32).to(device)
        X_test  = torch.tensor(embeddings[test_idx],
                               dtype=torch.float32).to(device)
        y_train = torch.tensor(labels_encoded[train_idx],
                               dtype=torch.long).to(device)
        y_val   = torch.tensor(labels_encoded[val_idx],
                               dtype=torch.long).to(device)
        y_test  = torch.tensor(labels_encoded[test_idx],
                               dtype=torch.long).to(device)

        study = optuna.create_study(direction="maximize")
        study.optimize(
            build_optuna_objective(X_train, y_train, X_val, y_val, input_dim),
            n_trials=n_optuna_trials, show_progress_bar=False,
            catch=(RuntimeError, torch.cuda.OutOfMemoryError))

        best_params  = study.best_params
        print(f"    Best params: {best_params}")
        hidden_sizes = [best_params[f"hidden_size_l{i}"]
                        for i in range(best_params["n_layers"])]
        best_model   = DynamicMLP(input_dim, 2, hidden_sizes,
                                  best_params["activation_fn"],
                                  best_params["dropout_rate"]).to(device)
        X_tv = torch.cat([X_train, X_val], dim=0)
        y_tv = torch.cat([y_train, y_val], dim=0)
        best_model = train_model(
            best_model, X_tv, y_tv, X_val, y_val,
            nn.CrossEntropyLoss(),
            optim.Adam(best_model.parameters(), lr=best_params["lr"]),
            max_epochs=100, patience=10)

        best_model.eval()
        with torch.no_grad():
            preds = torch.argmax(best_model(X_test), dim=1)

        accs.append(accuracy_score(y_test.cpu().numpy(), preds.cpu().numpy()))
        precs.append(precision_score(y_test.cpu().numpy(),
                                     preds.cpu().numpy(), average="macro"))
        recs.append(recall_score(y_test.cpu().numpy(),
                                 preds.cpu().numpy(), average="macro"))
        f1s.append(f1_score(y_test.cpu().numpy(),
                            preds.cpu().numpy(), average="macro"))

    return np.mean(accs), np.mean(precs), np.mean(recs), np.mean(f1s)


# ============================================================
# MAIN
# ============================================================
signals, labels = load_ptbxl()
if len(signals) == 0:
    print("ERROR: No signals loaded.")
    exit()

le             = LabelEncoder()
labels_encoded = le.fit_transform(labels)
results        = []
all_aligned    = {}
all_aligners   = {}

for model_name in MODELS:
    print("\n====================================")
    print("Running model:", model_name)
    print("====================================")

    safe_name  = model_name.replace("/", "_")
    embed_file = f"ptbxl_embeddings_{safe_name}.npy"

    # Generate / load raw embeddings
    if os.path.exists(embed_file):
        print("Loading cached embeddings...")
        embeddings = np.load(embed_file)
    else:
        print("Computing embeddings on full data...")
        hf_model = AutoModel.from_pretrained(model_name).to(device)
        hf_model.eval()
        embeddings = []
        for idx, signal in enumerate(signals):
            tensor = torch.tensor(
                signal, dtype=torch.float32).unsqueeze(0).to(device)
            with torch.no_grad():
                out = hf_model(tensor)
            embeddings.append(
                out.last_hidden_state.mean(dim=1).cpu().numpy()[0])
            torch.cuda.empty_cache()
            if (idx + 1) % 200 == 0:
                print(f"  Processed {idx+1}/{len(signals)}")
        embeddings = np.array(embeddings)
        np.save(embed_file, embeddings)
        print("  Embeddings saved.")
        del hf_model
        torch.cuda.empty_cache()

    # STEP 3
    print("\n[Step 3] Building raw FAISS index...")
    build_faiss_index(embeddings, model_name)

    # STEP 4
    print("\n[Step 4] Training embedding aligner...")
    input_dim        = embeddings.shape[1]
    aligner, aligned = train_aligner(embeddings, labels_encoded, input_dim)
    all_aligned[model_name]  = aligned
    all_aligners[model_name] = aligner
    np.save(f"ptbxl_aligned_{safe_name}.npy", aligned)
    print(f"  Aligned embeddings saved -> ptbxl_aligned_{safe_name}.npy")

    # STEP 5
    print("\n[Step 5] Building aligned FAISS index...")

    # ✅ Convert ONCE (global fix)
    aligned = aligned.astype(np.float32)

    aligned_idx = faiss.IndexFlatL2(aligned.shape[1])
    aligned_idx.add(aligned)
    faiss.write_index(aligned_idx, f"faiss_aligned_index_{safe_name}.index")
    print(f"  Saved faiss_aligned_index_{safe_name}.index")

    # STEP 6
    print(f"\n[Step 6] K-Medoid clustering (k={K_CLUSTERS})...")
    medoid_indices, cluster_labels = kmedoid_clustering(aligned, k=K_CLUSTERS)
    np.save(f"kmedoid_medoids_{safe_name}.npy", medoid_indices)
    np.save(f"kmedoid_labels_{safe_name}.npy",  cluster_labels)
    print(f"  Cluster assignments saved.")

    # STEP 7
    print(f"\n[Step 7] Building cluster head and per-cluster FAISS indexes...")
    head_index, head_vectors, cluster_indexes, cluster_data = \
        build_cluster_indexes(aligned, medoid_indices, cluster_labels,
                              model_name, k=K_CLUSTERS)

    # Classification
    print("\n[Classification] Running Optuna MLP on aligned embeddings...")
    acc, prec, rec, f1 = train_and_evaluate(
        aligned, labels_encoded, n_optuna_trials=200)
    print("Accuracy :", acc)
    print("Precision:", prec)
    print("Recall   :", rec)
    print("F1-score :", f1)

    results.append({
        "Model": model_name, "Accuracy": acc,
        "Precision": prec, "Recall": rec, "F1": f1
    })

    # STEPS 8-10: Retrieval demo
    # Load HF model on CPU to avoid OOM (GPU is already full after classification)
    print(f"\n[Steps 8-10] Retrieval demo for model: {model_name}")
    torch.cuda.empty_cache()
    hf_model_cpu = AutoModel.from_pretrained(model_name)  # CPU only, no .to(device)
    hf_model_cpu.eval()

    query_signal = signals[0]   # change index to query a different signal
    retrieve(
        query_signal, hf_model_cpu, aligner, aligned,
        head_index, head_vectors,
        cluster_indexes, cluster_data,
        labels_encoded, top_p=TOP_P, top_n=TOP_N
    )

    del hf_model_cpu
    torch.cuda.empty_cache()

# Final table
df_results = pd.DataFrame(results)
df_results["Efficiency"] = df_results[
    ["Accuracy","Precision","Recall","F1"]].mean(axis=1)

print("\n====================================")
print("FINAL COMPARISON TABLE")
print("====================================")
print(df_results)
print("\nBEST MODEL:",
      df_results.loc[df_results["Efficiency"].idxmax(), "Model"])

print("\n====================================")
print("PIPELINE SUMMARY")
print("====================================")
print(f"K-Medoid clusters    : {K_CLUSTERS}")
print(f"MMR top-p heads      : {TOP_P}")
print(f"Final candidates     : {TOP_N}")
print(f"Shared embedding dim : {SHARED_DIM}")
print("All steps complete")