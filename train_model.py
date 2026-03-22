import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import os
from torch.utils.data import TensorDataset, DataLoader

# --- THE BIGGER, STRONGER BRAIN ---
class PedIntentTCN(nn.Module):
    def __init__(self):
        super(PedIntentTCN, self).__init__()
        self.network = nn.Sequential(
            # Layer 1: Wider (32 -> 64)
            nn.Conv1d(4, 64, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.BatchNorm1d(64),
            nn.Dropout(0.3), # Drops 30% of connections to prevent overfitting

            # Layer 2: Deeper & Wider (64 -> 128)
            nn.Conv1d(64, 128, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.BatchNorm1d(128),
            nn.Dropout(0.3),

            # Layer 3: Extra Depth for Complex Patterns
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

# 2. Load Data
print("Loading balanced data...")
try:
    X = np.load('X_train.npy')
    y = np.load('y_train.npy')
except:
    print("Error: X_train.npy not found. Run extract_data.py first!")
    exit()

tensor_x = torch.Tensor(X)
tensor_y = torch.Tensor(y).unsqueeze(1)
dataset = TensorDataset(tensor_x, tensor_y)
dataloader = DataLoader(dataset, batch_size=64, shuffle=True) # Increased batch size

# 3. Train
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Training on: {device}")

model = PedIntentTCN().to(device)
optimizer = optim.Adam(model.parameters(), lr=0.001) 
criterion = nn.BCELoss()

print("Starting Training (Stronger Model)...")
# Increased Epochs because Dropout makes learning harder (but better)
for epoch in range(30): 
    total_loss = 0
    model.train() 
    for inputs, labels in dataloader:
        inputs, labels = inputs.to(device), labels.to(device)
        optimizer.zero_grad()
        outputs = model(inputs)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()
        total_loss += loss.item()
    
    avg_loss = total_loss / len(dataloader)
    if (epoch+1) % 5 == 0:
        print(f"Epoch {epoch+1}: Average Loss = {avg_loss:.4f}")

# 4. Save
if not os.path.exists('models'): os.makedirs('models')
torch.save(model.state_dict(), 'models/my_tcn_model.pth')
print("Big Model saved to 'models/my_tcn_model.pth'!")