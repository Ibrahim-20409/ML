import torch
import torch.nn as nn
import torch.optim as optim
import matplotlib.pyplot as plt
from model.AnomalyTransformer import AnomalyTransformer
from data_factory.data_loader import get_loader_segment
import os
from tqdm import tqdm

# ========== CONFIG ==========

TRAIN_FOLDER = './data/CWRU_Preprocessed_Normal'
TEST_FOLDER = './data/CWRU_Test_Preprocessed'
MODEL_PATH = 'checkpoints/cwru_trained.pth'

EPOCHS = 10
BATCH_SIZE = 64
LEARNING_RATE = 1e-3
WINDOW_SIZE = 32
STEP = 8

# =============================

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")

# 1. Load Data using DataLoader
train_loader = get_loader_segment(TRAIN_FOLDER, TEST_FOLDER, BATCH_SIZE, win_size=WINDOW_SIZE, step=STEP, mode='train')
val_loader = get_loader_segment(TRAIN_FOLDER, TEST_FOLDER, BATCH_SIZE, win_size=WINDOW_SIZE, step=STEP, mode='val')

# 2. Model Setup
sample_input, _ = next(iter(train_loader))
n_features = sample_input.shape[-1]

model = AnomalyTransformer(win_size=WINDOW_SIZE, enc_in=n_features, c_out=n_features).to(device)
criterion = nn.MSELoss()
optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE)

train_losses, val_losses = [], []

# 3. Training Loop
print("Starting training...")
for epoch in range(EPOCHS):
    model.train()
    total_loss = 0
    for batch_x, _ in tqdm(train_loader, desc=f"Epoch {epoch+1}/{EPOCHS}"):
        batch_x = batch_x.to(device)
        optimizer.zero_grad()
        out, *_ = model(batch_x)
        loss = criterion(out, batch_x)
        loss.backward()
        optimizer.step()
        total_loss += loss.item()

    avg_train_loss = total_loss / len(train_loader)
    train_losses.append(avg_train_loss)

    # Validation
    model.eval()
    val_total_loss = 0
    with torch.no_grad():
        for val_x, _ in val_loader:
            val_x = val_x.to(device)
            val_out, *_ = model(val_x)
            val_loss = criterion(val_out, val_x)
            val_total_loss += val_loss.item()

    avg_val_loss = val_total_loss / len(val_loader)
    val_losses.append(avg_val_loss)

    print(f"Epoch [{epoch+1}/{EPOCHS}] | Train Loss: {avg_train_loss:.6f} | Val Loss: {avg_val_loss:.6f}")

# 4. Save Model
os.makedirs('checkpoints', exist_ok=True)
torch.save(model.state_dict(), MODEL_PATH)
print(f"Model saved to {MODEL_PATH}")

# 5. Plot
plt.figure(figsize=(8, 4))
plt.plot(range(1, EPOCHS + 1), train_losses, label="Train Loss", color="blue")
plt.plot(range(1, EPOCHS + 1), val_losses, label="Val Loss", color="orange")
plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.title("Training and Validation Loss")
plt.legend()
plt.tight_layout()
plt.show()
