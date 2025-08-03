import torch
import torch.nn as nn
import numpy as np
import matplotlib.pyplot as plt
from model.AnomalyTransformer import AnomalyTransformer
from data_factory.data_loader import get_loader_segment
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix
import seaborn as sns
from tqdm import tqdm
import os

# ========== CONFIG ==========

TRAIN_FOLDER = './data/CWRU_Preprocessed_Normal'
TEST_FOLDER = './data/CWRU_Test_Preprocessed'
MODEL_PATH = 'checkpoints/cwru_trained.pth'

BATCH_SIZE = 64
WINDOW_SIZE = 32
STEP = 8
THRESHOLD_PERCENTILE = 95  # For anomaly detection threshold

# =============================

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")

def calculate_anomaly_score(original, reconstructed):
    """Calculate reconstruction error as anomaly score"""
    return torch.mean(torch.pow(original - reconstructed, 2), dim=(1, 2))

def evaluate_model(model, test_loader, val_loader, criterion, threshold=None):
    """Evaluate model and return metrics"""
    model.eval()
    
    # Get threshold from validation data if not provided
    if threshold is None:
        print("Calculating threshold from validation data...")
        val_scores = []
        with torch.no_grad():
            for val_x, _ in tqdm(val_loader, desc="Calculating threshold"):
                val_x = val_x.to(device)
                val_out, *_ = model(val_x)
                scores = calculate_anomaly_score(val_x, val_out)
                val_scores.extend(scores.cpu().numpy())
        
        threshold = np.percentile(val_scores, THRESHOLD_PERCENTILE)
        print(f"Threshold set at {THRESHOLD_PERCENTILE}th percentile: {threshold:.6f}")
    
    # Evaluate on test data
    all_scores = []
    all_labels = []
    all_predictions = []
    test_loss = 0
    
    print("Evaluating on test data...")
    with torch.no_grad():
        for test_x, test_y in tqdm(test_loader, desc="Testing"):
            test_x = test_x.to(device)
            test_y = test_y.to(device)
            
            test_out, *_ = model(test_x)
            loss = criterion(test_out, test_x)
            test_loss += loss.item()
            
            # Calculate anomaly scores
            scores = calculate_anomaly_score(test_x, test_out)
            predictions = (scores > threshold).int()
            
            all_scores.extend(scores.cpu().numpy())
            all_labels.extend(test_y.cpu().numpy())
            all_predictions.extend(predictions.cpu().numpy())
    
    avg_test_loss = test_loss / len(test_loader)
    
    return np.array(all_scores), np.array(all_labels), np.array(all_predictions), threshold, avg_test_loss

def plot_results(scores, labels, predictions, threshold):
    """Plot various evaluation results"""
    
    # 1. Score distribution
    plt.figure(figsize=(15, 10))
    
    plt.subplot(2, 3, 1)
    normal_scores = scores[labels == 0]
    anomaly_scores = scores[labels == 1]
    
    plt.hist(normal_scores, bins=50, alpha=0.7, label='Normal', color='blue', density=True)
    plt.hist(anomaly_scores, bins=50, alpha=0.7, label='Anomaly', color='red', density=True)
    plt.axvline(threshold, color='black', linestyle='--', label=f'Threshold: {threshold:.4f}')
    plt.xlabel('Anomaly Score')
    plt.ylabel('Density')
    plt.title('Anomaly Score Distribution')
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    # 2. Confusion Matrix
    plt.subplot(2, 3, 2)
    cm = confusion_matrix(labels, predictions)
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                xticklabels=['Normal', 'Anomaly'], 
                yticklabels=['Normal', 'Anomaly'])
    plt.title('Confusion Matrix')
    plt.ylabel('True Label')
   