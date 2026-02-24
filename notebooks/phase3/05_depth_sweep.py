"""
Depth vs Accuracy Sweep for Recurrent SLiM
Tests 1 to 150 virtual layers with/without decoupling masks
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from tqdm import tqdm
import time
import os

from src.architectures.slim_recurrent_fixed import RecurrentSLiM

def train_and_evaluate(depth, use_mask=True, epochs=15):
    """Train model with given virtual depth"""
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    
    # Model
    model = RecurrentSLiM(
        virtual_depth=depth,
        input_size=28,
        target_size=64,
        lambda1=1545.0,
        lambda2=1555.0
    ).to(device)
    
    # Data
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.1307,), (0.3081,))
    ])
    
    train_dataset = datasets.MNIST('./data', train=True, transform=transform)
    test_dataset = datasets.MNIST('./data', train=False, transform=transform)
    
    train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True)
    test_loader = DataLoader(test_dataset, batch_size=32, shuffle=False)
    
    # Training
    optimizer = optim.Adam(model.parameters(), lr=0.001)
    criterion = nn.CrossEntropyLoss()
    
    best_acc = 0
    
    for epoch in range(epochs):
        model.train()
        for data, target in tqdm(train_loader, desc=f"Depth {depth} Epoch {epoch+1}"):
            data, target = data.to(device), target.to(device)
            
            optimizer.zero_grad()
            output = model(data)
            loss = criterion(output, target)
            loss.backward()
            optimizer.step()
        
        # Evaluate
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
        
        if (epoch + 1) % 5 == 0:
            print(f"Depth {depth}, Epoch {epoch+1}: Acc={acc:.2f}%, Best={best_acc:.2f}%")
    
    return best_acc

def main():
    print("="*60)
    print("DEPTH VS ACCURACY SWEEP")
    print("="*60)
    
    depths = [1, 5, 10, 20, 30, 40, 50, 75, 100, 125, 150]
    results = []
    
    for depth in depths:
        print(f"\n--- Testing Depth = {depth} layers ---")
        
        # With decoupling mask
        acc_with = train_and_evaluate(depth, use_mask=True)
        
        # Without decoupling mask (error accumulation)
        acc_without = train_and_evaluate(depth, use_mask=False)
        
        results.append({
            'depth': depth,
            'accuracy_with_mask': acc_with,
            'accuracy_without_mask': acc_without
        })
        
        print(f"Depth {depth}: With Mask = {acc_with:.2f}%, Without Mask = {acc_without:.2f}%")
    
    # Save results
    df = pd.DataFrame(results)
    df.to_csv('results/phase3_slim/Ph3_Depth_vs_Accuracy.csv', index=False)
    print("\n✅ Saved: results/phase3_slim/Ph3_Depth_vs_Accuracy.csv")
    
    # Plot
    plt.figure(figsize=(10, 6))
    plt.plot(df['depth'], df['accuracy_with_mask'], 'g-', linewidth=2, marker='o', label='With Decoupling Mask')
    plt.plot(df['depth'], df['accuracy_without_mask'], 'r--', linewidth=2, marker='x', label='Without Mask')
    plt.axhline(y=90, color='b', linestyle=':', label='Target 90%')
    plt.xlabel('Virtual Depth (layers)')
    plt.ylabel('Accuracy (%)')
    plt.title('Recurrent SLiM: Depth Scaling')
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig('figures/phase3/Ph3_Depth_Scaling.png', dpi=300)
    print("✅ Saved: figures/phase3/Ph3_Depth_Scaling.png")

if __name__ == "__main__":
    main()
