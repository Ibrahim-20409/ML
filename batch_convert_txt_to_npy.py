import numpy as np
import os

folder = "data/CMaps"

for filename in os.listdir(folder):
    if filename.endswith(".txt"):
        txt_path = os.path.join(folder, filename)
        npy_path = os.path.join(folder, filename.replace(".txt", ".npy"))
        try:
            data = np.loadtxt(txt_path)
            np.save(npy_path, data)
            print(f"Converted {filename} -> {os.path.basename(npy_path)}  Shape: {data.shape}")
        except Exception as e:
            print(f"Failed to convert {filename}: {e}")
