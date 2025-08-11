import pandas as pd
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from sklearn.model_selection import train_test_split
import sys
sys.path.append('utils')
sys.path.append('models')
from models.model import HeartNet

# 1. Load preprocessed categorical data
df = pd.read_csv('data/heart_preprocessed.csv')

# 2. Split features and target
X = df.drop('HeartDisease', axis=1).values
y = df['HeartDisease'].values

# 3. Train/test split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# 4. Convert to PyTorch tensors
X_train = torch.tensor(X_train, dtype=torch.float32)
X_test = torch.tensor(X_test, dtype=torch.float32)
y_train = torch.tensor(y_train, dtype=torch.float32).unsqueeze(1)
y_test = torch.tensor(y_test, dtype=torch.float32).unsqueeze(1)

# 5. Define neural network
model = HeartNet(X_train.shape[1])

print(model)
total_params = sum(p.numel() for p in model.parameters())
print(f'Total parameters: {total_params}')

if __name__ == "__main__":
    criterion = nn.BCELoss()
    optimizer = optim.Adam(model.parameters(), lr=0.001)
    n_epochs = 100
    for epoch in range(n_epochs):
        model.train()
        optimizer.zero_grad()
        outputs = model(X_train)
        loss = criterion(outputs, y_train)
        loss.backward()
        optimizer.step()
        if (epoch+1) % 10 == 0:
            print(f'Epoch {epoch+1}/{n_epochs}, Loss: {loss.item():.4f}')
    torch.save(model.state_dict(), 'models/heart_model.pth')
    model.eval()
    with torch.no_grad():
        preds = model(X_test)
        predicted = (preds > 0.5).float()
        accuracy = (predicted.eq(y_test).sum() / y_test.shape[0]).item()
        print(f'Test Accuracy: {accuracy*100:.2f}%')
