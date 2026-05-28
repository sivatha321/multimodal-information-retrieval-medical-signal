# preprocessing.py

import numpy as np
import torch
from scipy.signal import resample

def preprocess_signal(signal, original_fs, target_fs=16000):
    # Resample
    num_samples = int(len(signal) * target_fs / original_fs)
    resampled = resample(signal, num_samples)

    # Normalize
    resampled = (resampled - np.mean(resampled)) / np.std(resampled)

    return torch.tensor(resampled, dtype=torch.float32)