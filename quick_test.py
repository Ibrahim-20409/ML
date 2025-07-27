import torch
import torch.nn.functional as F
import numpy as np
import matplotlib.pyplot as plt
from model.AnomalyTransformer import AnomalyTransformer

# 1. Set the device (GPU if available, else CPU)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# 2. Load your data
data_path = './data/CMAPS/train_FD001.npy'
X = np.load(data_path)
print("Loaded shape:", X.shape)

# 3. Define window size (must match your model)
window_size = 32
n_features = 26  # Set this to match your dataset's features

# 4. Create the model and move to device
model = AnomalyTransformer(win_size=window_size, enc_in=n_features, c_out=n_features).to(device)
model.eval()

# 5. Run over dataset in a sliding window and compute anomaly scores
all_scores = []
with torch.no_grad():
    for i in range(len(X) - window_size):
        window = torch.tensor(X[i:i+window_size], dtype=torch.float32).to(device)
        out, *_ = model(window.unsqueeze(0))  # Shape: [1, window_size, n_features]
        error = F.mse_loss(out, window.unsqueeze(0), reduction='none')  # [1, window_size, n_features]
        score = error.mean().item()  # Mean over batch, time, and features
        all_scores.append(score)

all_scores = np.array(all_scores)

# 6. Flag anomalies (mean + 3*std threshold)
threshold = all_scores.mean() + 3 * all_scores.std()
anomaly_labels = (all_scores > threshold).astype(int)

print("Threshold:", threshold)
print("First 50 anomaly scores:", all_scores[:50])
print("First 50 anomaly labels:", anomaly_labels[:50])

# 7. Plot results
plt.figure(figsize=(12, 5))
plt.plot(all_scores, label="Anomaly Score")
plt.axhline(threshold, color='red', linestyle='--', label='Threshold')
plt.scatter(np.arange(len(all_scores)), all_scores, c=anomaly_labels, cmap='cool', marker='o', label='Anomaly Detected')
plt.xlabel("Window Start Index")
plt.ylabel("Anomaly Score")
plt.title("Anomaly Detection over Whole Dataset")
plt.legend()
plt.tight_layout()
plt.show()
