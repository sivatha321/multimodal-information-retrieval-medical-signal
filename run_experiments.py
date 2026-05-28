
import pandas as pd
from sklearn.preprocessing import LabelEncoder
from datasets import load_cpsc2018, load_bonn_eeg, load_apnea_ecg
from embeddings import extract_embeddings
from classifier import train_and_evaluate

DATASETS = {
    "cpsc": load_cpsc2018,
    "bonn": load_bonn_eeg,
    "apnea": load_apnea_ecg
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

        print("Accuracy:", acc)
        print("Precision:",prec)
        print("Recall:",rec)

df = pd.DataFrame(results)
df.to_csv("final_results.csv", index=False)

print("All experiments completed.")

