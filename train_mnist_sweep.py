"""
MNIST Training with command line arguments
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from tqdm import tqdm
import json
import os
import argparse
from datetime import datetime
from sklearn.metrics import confusion_matrix

from src.architectures.clements_mesh import ClementsMesh

class OpticalMNISTNet(nn.Module):
    def __init__(self, hidden_dim=64, num_classes=10):
        super().__init__()
        self.downsample = nn.Linear(784, hidden_dim, bias=False)
        self.optical_mesh = ClementsMesh(hidden_dim, trainable=True)
        self.classifier = nn.Sequential(
            nn.ReLU(),
            nn.Linear(hidden_dim, 128),
            nn.ReLU(),
            nn.Linear(128, num_classes)
        )
    
    def forward(self, x):
        x = x.view(x.size(0), -1)
        x = self.downsample(x)
        x = x.to(torch.complex64)
        x = self.optical_mesh(x)
        x = torch.abs(x)**2
        x = x.float()
        return self.classifier(x)

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--lr', type=float, default=0.001)
    parser.add_argument('--batch_size', type=int, default=64)
    parser.add_argument('--epochs', type=int, default=20)
    parser.add_argument('--hidden_dim', type=int, default=64)
    args = parser.parse_args()
    
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    config = {
        'batch_size': args.batch_size,
        'learning_rate': args.lr,
        'epochs': args.epochs,
        'hidden_dim': args.hidden_dim,
        'device': device
    }
    
    print(f"\nConfig: LR={args.lr}, BS={args.batch_size}, Epochs={args.epochs}")
    
    # Data
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.1307,), (0.3081,))
    ])
    
    train_loader = DataLoader(
        datasets.MNIST('./data', train=True, download=True, transform=transform),
        batch_size=args.batch_size, shuffle=True
    )
    test_loader = DataLoader(
        datasets.MNIST('./data', train=False, transform=transform),
        batch_size=args.batch_size, shuffle=False
    )
    
    # Model
    model = OpticalMNISTNet(hidden_dim=args.hidden_dim).to(device)
    optimizer = optim.Adam(model.parameters(), lr=args.lr)
    criterion = nn.CrossEntropyLoss()
    
    best_acc = 0
    for epoch in range(args.epochs):
        # Train
        model.train()
        for data, target in tqdm(train_loader, desc=f"Epoch {epoch+1}"):
            data, target = data.to(device), target.to(device)
            optimizer.zero_grad()
            loss = criterion(model(data), target)
            loss.backward()
            optimizer.step()
        
        # Test
        model.eval()
        correct = 0
        total = 0
        with torch.no_grad():
            for data, target in test_loader:
                data, target = data.to(device), target.to(device)
                output = model(data)
                _, predicted = output.max(1)
                total += target.size(0)
                correct += predicted.eq(target).sum().item()
        
        acc = 100. * correct / total
        if acc > best_acc:
            best_acc = acc
        print(f"Epoch {epoch+1}: Test Acc = {acc:.2f}%")
    
    print(f"\nBest accuracy: {best_acc:.2f}%")
    return best_acc

if __name__ == "__main__":
    main()
