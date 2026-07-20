"""
Following same 5 steps:
    1. Import libraries
    2. Load and prepare data
    3. Create and train NN model and plot the train validation loss
    4. Analyze the graph
    5. Save the model
"""

# ===== Import Library =====
import os 
import pandas as pd 
import numpy as np
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import r2_score

import torch
import torch.nn as nn 
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader


# ===== Load and prepare data =====
class SuperconductivityDataset(Dataset):
    """ Superconductivity dataset from UCI"""
    def __init__(self, features, targets):
        self.X = torch.tensor(features, dtype=torch.float32)
        self.y = torch.tensor(targets, dtype=torch.float32)

    def __len__(self):
        return len(self.X) 

    def __getitem__(self, idx):
        return self.X[idx], self.y[idx]

def make_dataloader(csv_path, target_col, batch_size=32, val_size=0.15, test_size=0.15):
    df = pd.read_csv(csv_path)

    X = df.drop(columns=[target_col]).values
    y = df[target_col].values

    # Split:
    X_train, X_temp, y_train, y_temp = train_test_split(
        X, y, test_size=(val_size + test_size), random_state=42
    )
    relative_test_size = test_size / (val_size + test_size)
    X_val, X_test, y_val, y_test = train_test_split(
        X_temp, y_temp, test_size=relative_test_size, random_state=42
    )

    print("Val y variance:", np.var(y_val))
    print("Val y mean:", np.mean(y_val))
    # Fit Scaler on traininig data and apply to all splits
    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    X_val = scaler.transform(X_val)
    X_test = scaler.transform(X_test)

    train_ds = SuperconductivityDataset(X_train, y_train)
    val_ds = SuperconductivityDataset(X_val, y_val)
    test_ds = SuperconductivityDataset(X_test, y_test)

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False)
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False)

    return train_loader, val_loader, test_loader, scaler

train_loader, val_loader, test_loader, _ = make_dataloader(
    "data/superconductivity.csv", target_col="critical_temp", batch_size=32
)


# ===== Create Neural Network =====
# Same structure as in tensorflow implementation
class ModelNN(nn.Module):
    def __init__(self, input_dim=81, output_dim=1):
        super().__init__()
        self.fc1 = nn.Linear(input_dim, 64) # Input to H1
        self.fc2 = nn.Linear(64, 32) # H1 to H2
        self.fc3 = nn.Linear(32, 16) # H2 to H3
        self.fc4 = nn.Linear(16, output_dim) # H3 to output
        self.relu = nn.ReLU()

    def forward(self, x):
        x = self.relu(self.fc1(x)) # Linear -> ReLU
        x = self.relu(self.fc2(x))
        x = self.relu(self.fc3(x))
        x = self.fc4(x) # no activation on output for regression
        return x

input_dim = next(iter(train_loader))[0].shape[1] # infer from data (just in case)
model = ModelNN(input_dim=input_dim) 
criterion = nn.MSELoss()
optimizer = optim.Adam(model.parameters(), lr=1e-3)

# # Training
# epochs = 100 # Same structure as in tensorflow implementation
# train_history = []
# val_history = []
# r2_history = [] 

# for epoch in range(epochs):
#     # --- Train ---
#     model.train()
#     train_loss = 0 
#     for X_batch_train, y_batch_train in train_loader:
#         optimizer.zero_grad() 
#         output_train = model(X_batch_train).squeeze()
#         loss_train = criterion(output_train, y_batch_train)
#         loss_train.backward()
#         optimizer.step()
#         train_loss += loss_train.item()

#     avg_train_loss = train_loss / len(train_loader)
#     train_history.append(avg_train_loss)

#     # --- Eval ---
#     model.eval()
#     val_loss = 0 
#     all_preds = []
#     all_targets = []
#     with torch.no_grad():
#         for X_batch_val, y_batch_val in val_loader:
#             output_val = model(X_batch_val).squeeze()
#             loss_val = criterion(output_val, y_batch_val)
#             val_loss += loss_val.item()

#             all_preds.append(output_val)
#             all_targets.append(y_batch_val)
   
#     avg_val_loss = val_loss / len(val_loader)
#     val_history.append(avg_val_loss)

#     all_preds = torch.cat(all_preds).numpy()
#     all_targets = torch.cat(all_targets).numpy()
#     r2 = r2_score(all_targets, all_preds)
#     r2_history.append(r2)

#     print(f"Epoch {epoch+1}/{epochs} r2: {r2:.4f} train_ loss: {(train_loss / len(train_loader)):.4f} validation_loss: {(val_loss / len(val_loader)):.4f}")

# # train validation loss plot
# def plot_loss(train_loss=train_history, val_loss=val_history):
#     epochs = np.arange(1, len(train_loss) + 1)
#     fig, ax = plt.subplots(figsize=(8, 6))
#     ax.plot(epochs, train_loss, label="Train Loss")
#     ax.plot(epochs, val_loss, label="Validation Loss")
#     ax.set_xlabel("Epoch")
#     ax.set_ylabel("Loss")
#     ax.set_title("Train Validation Loss")
#     plt.legend()
#     plt.show()

# plot_loss(train_history, val_history)

