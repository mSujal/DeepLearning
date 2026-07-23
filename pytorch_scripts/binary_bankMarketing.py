# ===== IMPORT LIBRARY =====
import os 
import pandas as pd 
import numpy as np 
import matplotlib.pyplot as plt 
import seaborn as sns 

import torch 
import torch.nn as nn 
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    accuracy_score, confusion_matrix, classification_report, 
    roc_auc_score, roc_curve, precision_recall_curve, average_precision_score
)
from imblearn.over_sampling import SMOTE


# ===== PREPARE DATA =====
class BankDataset(Dataset):
    """Bank Marketing Dataset from UCI"""
    def __init__(self, features, targets):
        self.X = torch.tensor(features, dtype=torch.float32)
        self.y = torch.tensor(targets, dtype=torch.float32)

    def __len__(self):
        return len(self.X)

    def __getitem__(self, idx):
        return self.X[idx], self.y[idx]


def make_dataloader(csv_path, target_col, batch_size=32, val_size=0.15, test_size=0.15):
    df = pd.read_csv(csv_path)

    X, y = df.drop(columns=[target_col]).values, df[target_col].values

    # Split:
    X_train, X1, y_train, y1 = train_test_split(
        X, y, test_size=(val_size + test_size), random_state=42
    )
    relative_size = test_size / (val_size + test_size)
    X_val, X_test, y_val, y_test = train_test_split(
        X1, y1, test_size=relative_size, random_state=42
    )

    # Scale data:
    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    X_val = scaler.transform(X_val)
    X_test = scaler.transform(X_test)
    
    # Oversampling with SMOTE
    smote = SMOTE(random_state=42)
    X_train_res, y_train_res = smote.fit_resample(X_train, y_train)

    train_ds = BankDataset(X_train_res, y_train_res)
    val_ds = BankDataset(X_val, y_val)
    test_ds = BankDataset(X_test, y_test)

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False)
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False)

    return train_loader, val_loader, test_loader

train_loader, val_loader, test_loader = make_dataloader(
    "data/bank_marketing_clean.csv", target_col="y", batch_size=32
)


# ===== CREATE NEURAL NETWORK =====
class ModelNN(nn.Module):
    def __init__(self, input_dim, output_dim):
        super().__init__()
        self.fc1 = nn.Linear(input_dim, 16)
        self.fc2 = nn.Linear(16, 8)
        self.fc3 = nn.Linear(8, 4)
        self.fc4 = nn.Linear(4, output_dim)
        self.dropout = nn.Dropout(0.3)
        self.relu = nn.ReLU()

    def forward(self, x):
        x = self.relu(self.fc1(x))
        x = self.dropout(x)
        x = self.relu(self.fc2(x))
        x = self.dropout(x)
        x = self.relu(self.fc3(x))
        x = self.fc4(x)
        return x

input_dim = next(iter(train_loader))[0].shape[1]
model = ModelNN(input_dim=input_dim, output_dim=1)
criterion = nn.BCEWithLogitsLoss()
optimizer = optim.Adam(model.parameters(), lr=1e-3)

# Training
epochs = 100 
train_history = []
val_history = []
accuracy_history = []

for epoch in range(epochs):
    # --- Train --- 
    model.train()
    train_loss = 0 
    for X_batch_train, y_batch_train in train_loader:
        optimizer.zero_grad() 
        output_train = model(X_batch_train).squeeze()
        loss_train = criterion(output_train, y_batch_train)
        loss_train.backward()
        optimizer.step()
        train_loss += loss_train.item()

    avg_train_loss = train_loss / len(train_loader) 
    train_history.append(avg_train_loss)

    # --- Eval ---
    model.eval() 
    val_loss = 0
    all_preds = [] 
    all_targets = [] 
    with torch.no_grad():
        for X_batch_val, y_batch_val in val_loader:
            output_val = model(X_batch_val).squeeze() 
            loss_val = criterion(output_val, y_batch_val)
            val_loss += loss_val.item() 

            probs = torch.sigmoid(output_val)
            preds = (probs > 0.5).float()
            all_preds.append(preds)
            all_targets.append(y_batch_val)

    avg_val_loss = val_loss / len(val_loader)
    val_history.append(avg_val_loss)

    all_preds = torch.cat(all_preds).numpy()
    all_targets = torch.cat(all_targets).numpy()
    accuracy = accuracy_score(all_targets, all_preds)
    accuracy_history.append(accuracy)

    print(f"Epoch {epoch+1}/{epochs} val_accuracy: {accuracy:.4f} train_ loss: {(train_loss / len(train_loader)):.4f} validation_loss: {(val_loss / len(val_loader)):.4f}")


# Metric
def metric(model, model_name, X, y):
    model.eval()
    X_tensor = torch.tensor(X, dtype=torch.float32)
    
    with torch.no_grad():
        logits = model(X_tensor).squeeze()
        y_proba = torch.sigmoid(logits).numpy()
    
    y_pred = (y_proba > 0.5).astype(int)
    
    print(f"----- {model_name} -----")
    print(classification_report(y, y_pred))
    print(f"ROC-AUC: {roc_auc_score(y, y_proba)}")
    print(f"PR-AUC: {average_precision_score(y, y_proba)}")
    
    fpr, tpr, _ = roc_curve(y, y_proba, pos_label=1)
    precision, recall, _ = precision_recall_curve(y, y_proba, pos_label=1)
    
    fig, ax = plt.subplots(2, 2, figsize=(10, 8))
    ax = ax.flatten()
    sns.heatmap(confusion_matrix(y, y_pred), annot=True, fmt="d", cmap="coolwarm", cbar=False, ax=ax[0])
    ax[1].axis('off')
    
    sns.lineplot(x=fpr, y=tpr, ax=ax[2])
    ax[2].set_title("ROC Curve")
    ax[2].set_xlabel("False Positive Rate")
    ax[2].set_ylabel("True Positive Rate")
    
    sns.lineplot(x=recall, y=precision, ax=ax[3])
    ax[3].set_title("Precision Recall Curve")
    ax[3].set_xlabel("Recall")
    ax[3].set_ylabel("Precision")
    
    plt.tight_layout()
    plt.show()
    fig.savefig(f"Images/bankMarketing_metric_{model_name.replace(' ', '')}_pytorch.png")


# Train validation plot 
def plot_loss(train_loss=train_history, val_loss=val_history):
    epochs = np.arange(1, len(train_loss) + 1)
    fig, ax = plt.subplots(figsize=(8, 6))
    ax.plot(epochs, train_loss, label="Train Loss")
    ax.plot(epochs, val_loss, label="Validation Loss")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Loss")
    ax.set_title("Train Validation Loss")
    plt.legend()
    plt.show()
    fig.savefig("Images/bankMarketing_loss_pytorch.png", dpi=300, bbox_inches="tight")


X_test = test_loader.dataset.X.numpy()
y_test = test_loader.dataset.y.numpy()

# Metric
metric(model, "Neural Net PyTorch", X_test, y_test)

# Loss plot
plot_loss(train_history, val_history)
