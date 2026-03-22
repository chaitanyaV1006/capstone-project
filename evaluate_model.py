import torch
import torch.nn as nn
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from torch.utils.data import TensorDataset, DataLoader
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix
from torchinfo import summary

# --- RE-DEFINE THE TCN CLASS (Must match your "Big Brain" exactly) ---
class PedIntentTCN(nn.Module):
    def __init__(self):
        super(PedIntentTCN, self).__init__()
        self.network = nn.Sequential(
            nn.Conv1d(4, 64, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.BatchNorm1d(64),
            nn.Dropout(0.3),
            nn.Conv1d(64, 128, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.BatchNorm1d(128),
            nn.Dropout(0.3),
            nn.Conv1d(128, 128, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.AdaptiveAvgPool1d(1)
        )
        self.fc = nn.Linear(128, 1)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        x = x.permute(0, 2, 1) 
        features = self.network(x).squeeze(-1)
        return self.sigmoid(self.fc(features))

# --- CONFIG ---
MODEL_PATH = "models/my_tcn_model.pth"
BATCH_SIZE = 64

def evaluate():
    # 1. Load Data
    print("Loading data...")
    try:
        X = np.load('X_train.npy')
        y = np.load('y_train.npy')
    except:
        print("ERROR: Data files not found.")
        return

    # Use a subset (e.g., last 20% of data) to simulate "Test Set"
    # Note: Ideally, we split this *before* training, but this works for a quick check.
    split_idx = int(len(X) * 0.8)
    X_test = X[split_idx:]
    y_test = y[split_idx:]
    
    print(f"Evaluating on {len(X_test)} samples...")

    tensor_x = torch.Tensor(X_test)
    tensor_y = torch.Tensor(y_test).unsqueeze(1)
    dataset = TensorDataset(tensor_x, tensor_y)
    dataloader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=False)

    # 2. Load Model
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = PedIntentTCN().to(device)
    model.load_state_dict(torch.load(MODEL_PATH, map_location=device))
    model.eval() # Important: Turns off Dropout for testing

    # 3. Run Predictions
    all_preds = []
    all_labels = []

    print("Running inference...")
    with torch.no_grad():
        for inputs, labels in dataloader:
            inputs = inputs.to(device)
            outputs = model(inputs)
            
            # Convert probability to 0 or 1 (Threshold 0.5)
            preds = (outputs > 0.5).float().cpu().numpy()
            all_preds.extend(preds)
            all_labels.extend(labels.numpy())

    # 4. Calculate Metrics
    accuracy = accuracy_score(all_labels, all_preds)
    precision = precision_score(all_labels, all_preds)
    recall = recall_score(all_labels, all_preds)
    f1 = f1_score(all_labels, all_preds)

    print("\n" + "="*40)
    print(f"FINAL MODEL RESULTS")
    print("="*40)
    print(f" Accuracy:  {accuracy:.4f}  (Should be > 0.85)")
    print(f" Precision: {precision:.4f} (Low False Alarms)")
    print(f" Recall:    {recall:.4f}    (Catches real crossings)")
    print(f" F1-Score:  {f1:.4f}     (Balance of both)")
    print("="*40 + "\n")

    # 5. Generate Confusion Matrix Plot
    cm = confusion_matrix(all_labels, all_preds)
    plt.figure(figsize=(6, 5))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=['Wait', 'Cross'], yticklabels=['Wait', 'Cross'])
    plt.xlabel('Predicted')
    plt.ylabel('Actual')
    plt.title('Pedestrian Intent Confusion Matrix')
    plt.savefig('confusion_matrix.png')
    print("Graph saved as 'confusion_matrix.png'")

    
    #print model summary
    print(summary(model))
if __name__ == "__main__":
    evaluate()