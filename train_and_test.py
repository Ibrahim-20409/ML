import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import matplotlib.pyplot as plt
import h5py
from model.AnomalyTransformer import AnomalyTransformer
from tqdm import tqdm

# ========== CONFIG ==========
data_path = './data/dataset/struct_r1b_R1.mat'
torque_level = 'torque05'
window_size = 32
batch_size = 128  # Reduced to avoid GPU OOM
epochs = 10
learning_rate = 1e-3
model_save_path = "checkpoints/torque05_trained.pth"
# =============================

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")

# 1. Load Data
signals = [
    'Ia', 'Ib', 'Ic', 'Va', 'Vb', 'Vc',
    'Vib_acpe', 'Vib_acpi', 'Vib_axial',
    'Vib_base', 'Vib_carc', 'Trigger'
]

def read_dataset(ref, file):
    obj = file[ref]
    return np.array(obj).astype(np.float32).flatten()

data_list = []
min_length = None
with h5py.File(data_path, 'r') as f:
    for sig in signals:
        ref = f[f'r1b/{torque_level}/{sig}'][0][0]
        arr = read_dataset(ref, f)
        if min_length is None or len(arr) < min_length:
            min_length = len(arr)
        data_list.append(arr)

data_list = [arr[:min_length] for arr in data_list]
X = np.stack(data_list, axis=1)
print(f"Loaded {torque_level} | Shape: {X.shape}")

# 2. Create Sliding Windows
windows = []
for i in range(len(X) - window_size):
    windows.append(X[i:i + window_size])
windows = np.array(windows, dtype=np.float32)

# Train/Validation split
split = int(0.8 * len(windows))
train_data = windows[:split]
test_data = windows[split:]

train_tensor = torch.tensor(train_data, dtype=torch.float32).to(device)
test_tensor = torch.tensor(test_data, dtype=torch.float32).to(device)

# 3. Model
n_features = X.shape[1]
model = AnomalyTransformer(win_size=window_size, enc_in=n_features, c_out=n_features).to(device)
criterion = nn.MSELoss()
optimizer = optim.Adam(model.parameters(), lr=learning_rate)
scaler = torch.amp.GradScaler()  # Automatic Mixed Precision

# 4. Training Loop
print("Starting training...")
for epoch in range(epochs):
    model.train()
    total_loss = 0
    pbar = tqdm(range(0, len(train_tensor), batch_size), desc=f"Epoch {epoch+1}/{epochs}")

    for i in pbar:
        batch = train_tensor[i:i + batch_size]
        optimizer.zero_grad()

        with torch.amp.autocast(device_type='cuda', dtype=torch.float16):
            out, *_ = model(batch)
            loss = criterion(out, batch)

        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()

        total_loss += loss.item()
        pbar.set_postfix({"loss": f"{loss.item():.4f}"})

    avg_loss = total_loss / (len(train_tensor) / batch_size)

    # Validation
    model.eval()
    val_loss = 0
    with torch.no_grad():
        for i in range(0, len(test_tensor), batch_size):
            batch = test_tensor[i:i + batch_size]
            with torch.amp.autocast(device_type='cuda', dtype=torch.float16):
                val_out, *_ = model(batch)
                val_loss += criterion(val_out, batch).item()
    val_loss /= (len(test_tensor) / batch_size)

    print(f"Epoch [{epoch+1}/{epochs}] | Train Loss: {avg_loss:.4f} | Val Loss: {val_loss:.4f}")

# Save Model
torch.save(model.state_dict(), model_save_path)
print(f"Model saved at {model_save_path}")

# ========== TEST PHASE ==========
print("Testing anomaly detection on validation data...")
model.eval()
all_scores = []

with torch.no_grad():
    for i in range(0, len(test_tensor), batch_size):
        batch = test_tensor[i:i + batch_size]
        with torch.amp.autocast(device_type='cuda', dtype=torch.float16):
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

# Plot anomaly scores
plt.figure(figsize=(12, 5))
plt.plot(all_scores, label="Anomaly Score", color="blue")
plt.axhline(threshold, color='red', linestyle='--', label='Threshold')
plt.scatter(np.arange(len(all_scores)), all_scores, c=anomaly_labels, cmap='cool', marker='o', label='Anomaly Detected')
plt.xlabel("Window Start Index")
plt.ylabel("Anomaly Score")
plt.title(f"Anomaly Detection - {torque_level} (Validation/Tes Set)")
plt.legend()
plt.tight_layout()
plt.show()
