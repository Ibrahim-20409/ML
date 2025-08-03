import torch
import torch.nn as nn
import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import precision_recall_fscore_support, roc_curve, auc
from model.AnomalyTransformer import AnomalyTransformer

# CONFIG
DATA_FILE = './processed_data/torque05.npy'
MODEL_PATH = './checkpoints/torque05_trained.pth'
WINDOW_SIZE = 32
BATCH_SIZE = 128
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

print(f"Using device: {DEVICE}")
X = np.load(DATA_FILE)
print(f"Loaded data: {X.shape}")

# Sliding windows
windows = [X[i:i + WINDOW_SIZE] for i in range(len(X) - WINDOW_SIZE)]
windows = np.array(windows, dtype=np.float32)

split = int(0.8 * len(windows))
test_data = windows[split:]

test_tensor = torch.tensor(test_data, dtype=torch.float32).to(DEVICE)

n_features = X.shape[1]
model = AnomalyTransformer(win_size=WINDOW_SIZE, enc_in=n_features, c_out=n_features).to(DEVICE)
model.load_state_dict(torch.load(MODEL_PATH))
model.eval()
print("Model loaded successfully.")

# Anomaly Scores
all_scores = []
with torch.no_grad():
    for i in range(0, len(test_tensor), BATCH_SIZE):
        batch = test_tensor[i:i + BATCH_SIZE]
        out, *_ = model(batch)
        error = nn.functional.mse_loss(out, batch, reduction='none')
        score = error.mean(dim=(1, 2))
        all_scores.extend(score.cpu().numpy())

all_scores = np.array(all_scores)
threshold = all_scores.mean() + 2 * all_scores.std()
anomaly_labels = (all_scores > threshold).astype(int)

print("Threshold:", threshold)
print("First 20 anomaly scores:", all_scores[:20])
print("First 20 anomaly labels:", anomaly_labels[:20])

# Full anomaly score plot
plt.figure(figsize=(12, 5))
plt.plot(all_scores, label="Anomaly Score")
plt.axhline(threshold, color='red', linestyle='--', label='Threshold')
plt.legend()
plt.title("Anomaly Detection - Full Data")
plt.tight_layout()
plt.show()

# First 20 samples
plt.figure(figsize=(10, 4))
plt.plot(all_scores[:20], marker='o', label="First 20 Scores")
plt.axhline(threshold, color='red', linestyle='--', label='Threshold')
plt.legend()
plt.title("Anomaly Scores (First 20 Samples)")
plt.tight_layout()
plt.show()

# Histogram
plt.figure(figsize=(8, 4))
plt.hist(all_scores, bins=50, color='skyblue', edgecolor='black')
plt.axvline(threshold, color='red', linestyle='--', label="Threshold")
plt.title("Distribution of Anomaly Scores")
plt.legend()
plt.tight_layout()
plt.show()

# ROC & F1 Score (if labels exist)
true_labels = np.zeros_like(anomaly_labels)  # Placeholder
precision, recall, f1, _ = precision_recall_fscore_support(true_labels, anomaly_labels, average='binary', zero_division=0)
print(f"Precision: {precision:.4f} | Recall: {recall:.4f} | F1 Score: {f1:.4f}")

fpr, tpr, _ = roc_curve(true_labels, all_scores)
roc_auc = auc(fpr, tpr)
plt.figure(figsize=(6, 6))
plt.plot(fpr, tpr, color='blue', label=f'ROC curve (AUC = {roc_auc:.4f})')
plt.plot([0, 1], [0, 1], 'r--')
plt.title("ROC Curve")
plt.legend()
plt.tight_layout()
plt.show()
