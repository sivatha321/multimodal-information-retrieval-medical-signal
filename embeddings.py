# embeddings.py

import torch
import numpy as np
from transformers import AutoModel
from preprocessing import preprocess_signal

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

def extract_embeddings(signals, model_name):
  
    model = AutoModel.from_pretrained(model_name)
    model.eval()

    embeddings = []

    for signal, fs in signals:
        tensor = preprocess_signal(signal, fs).unsqueeze(0).to(device)

        with torch.no_grad():
            output = model(tensor)

        embedding = output.last_hidden_state.mean(dim=1)
        embeddings.append(embedding.cpu().numpy()[0])

    return np.array(embeddings)