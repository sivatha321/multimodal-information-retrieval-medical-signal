
import os
import wfdb
import numpy as np

def load_cpsc2018(base_path="data/cpsc2018"):
    signals = []
    labels = []

    for group in os.listdir(base_path):
        group_path = os.path.join(base_path, group)

        if not os.path.isdir(group_path):
            continue

        for file in os.listdir(group_path):
            if file.endswith(".hea"):
                record_name = file.replace(".hea", "")
                record_path = os.path.join(group_path, record_name)

                record = wfdb.rdrecord(record_path)
                lead = record.p_signal[:, 1]  # Lead II

                dx = None
                for comment in record.comments:
                    if comment.startswith("Dx"):
                        dx = comment.split(": ")[1]
                        break

                # Keep only single-label samples
                if dx and "," not in dx:
                    signals.append((lead, record.fs))
                    labels.append(dx)

    return signals, labels

def load_bonn_eeg(base_path="data/bonn_eeg"):
    signals = []
    labels = []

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