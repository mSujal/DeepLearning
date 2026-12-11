"""
Devnagari digit classification using Neural Network
"""
import os 
import numpy as np

import torch 
import torch.nn as nn 
import torch.optim as optim 
from torchvision.io import read_image
from torch.utils.data import Dataset

class DevnagariModel(nn.Module):
    def __init__(self, input_dim, output_dim, dropout=0.2):
        super().__init__()
        self.fc1 = nn.Linear(input_dim, 128)
        self.fc2 = nn.Linear(128, 128)
        self.fc3 = nn.Linear(128, 64)
        self.fc4 = nn.Linear(64, 32)
        self.fc5 = nn.Linear(32, output_dim)

        self.dropout = nn.Dropout(dropout)
        self.relu = nn.ReLU()

    def forward(self, x):
        x = self.relu(self.fc1(x))
        x = self.dropout(x)
        x = self.relu(self.fc2(x))
        x = self.dropout(x)
        x = self.relu(self.fc3(x))
        x = self.dropout(x)
        x = self.relu(self.fc4(x))
        x = self.fc5(x)
        return x 

def accuracy_score(targets, logits):
    preds = logits.argmax(dim=1)
    return (preds == targets).float().mean.item()

input_dim = 1
output_dim = 1 # place holders only

model = DevnagariModel(input_dim=input_dim, output_dim=output_dim, dropout=0.2)
optimizer = optim.Adam(model.parameters(), lr=1e-2)
criterion = nn.CrossEntropyLoss() 

epochs = 100
train_history = []
val_history = [] 

for epoch in range(epochs):
    train_loss = 0
    model.train() 
    for X_train_batch, y_train_batch in train_loader:
        optimizer.zero_grad()
        output = model(X_train_batch)
        loss_train = criterion(output, y_train_batch)
        loss_train.backward()
        optimizer.step() 
        train_loss += loss_train.item()

    avg_train_loss = train_loss / len(train_loader)
    train_history.append(avg_train_loss)


    val_loss = 0
    all_preds = [] 
    all_targets = [] 
    model.eval()
    with torch.no_grad():
        for X_val_batch, y_val_batch in val_loader:
            output = model(X_val_batch)
            loss_val = criterion(output, y_val_batch)
            val_loss += loss_val.item()

            all_preds.append(output) 
            all_targets.append(y_val_batch)

    avg_val_loss = val_loss / len(val_loader)
    val_history.append(avg_val_loss)

    all_preds = torch.cat(all_preds)
    all_targets = torch.cat(all_targets)
    accuracy = accuracy_score(targets=all_targets, logits=all_preds) 

    print(f"{epoch+1}/{epoch} val_accuracy: {accuracy:.4f} train_loss: {avg_train_loss:.4f} val_loss: {avg_val_loss:.4f}")



