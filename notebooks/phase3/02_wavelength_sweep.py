"""
Wavelength Gap Optimization Sweep
Tests different Δλ values to find optimal separation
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
from datetime import datetime

from src.architectures.slim_dual_lambda import SLiMNetwork

def train_epoch(model, loader, optimizer, criterion, device):
    """Train for one epoch"""
    model.train()
    total_loss = 0
    correct = 0
    total = 0
    
    for data, target in loader:
        data, target = data.to(device), target.to(device)
        
        # Resize to match metasurface (64x64)
        data = torch.nn.functional.interpolate(data, size=(64, 64))
        
        optimizer.zero_grad()
        output = model(data)
        loss = criterion(output, target)
        loss.backward()
        optimizer.step()
        
        total_loss += loss.item()
        _, predicted = output.max(1)
        total += target.size(0)
        correct += predicted.eq(target).sum().item()
    
    return total_loss / len(loader), 100. * correct / total

def evaluate(model, loader, device):
    """Evaluate model"""
    model.eval()
    correct = 0
    total = 0
    
    with torch.no_grad():
        for data, target in loader:
            data, target = data.to(device), target.to(device)
            data = torch.nn.functional.interpolate(data, size=(64, 64))
            output = model(data)
            _, predicted = output.max(1)
            total += target.size(0)
            correct += predicted.eq(target).sum().item()
    
    return 100. * correct / total

def main():
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print("="*60)
    print("WAVELENGTH GAP OPTIMIZATION SWEEP")
    print("="*60)
    
    # Configuration
    lambda_c = 1550.0  # Central wavelength (nm)
    delta_lambdas = [1, 5, 10, 15, 20, 25, 30, 40, 50]
    materials = ['SiN', 'LiNbO3']
    epochs = 30  # Reduced for sweep
    batch_size = 32
    
    # Data
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.1307,), (0.3081,))
    ])
    
    train_dataset = datasets.MNIST('./data', train=True, download=True, transform=transform)
    test_dataset = datasets.MNIST('./data', train=False, transform=transform)
    
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)
    
    criterion = nn.CrossEntropyLoss()
    
    # Results storage
    results = []
    
    for material in materials:
        print(f"\n{'='*60}")
        print(f"MATERIAL: {material}")
        print(f"{'='*60}")
        
        for dλ in delta_lambdas:
            λ1 = lambda_c - dλ/2
            λ2 = lambda_c + dλ/2
            
            print(f"\n--- Testing Δλ = {dλ} nm (λ₁={λ1:.1f}, λ₂={λ2:.1f}) ---")
            
            # Create model
            model = SLiMNetwork(
                height_resolution=(64, 64),
                lambda1=λ1,
                lambda2=λ2,
                material=material
            ).to(device)
            
            optimizer = optim.Adam(model.parameters(), lr=0.001)
            
            # Train
            start_time = time.time()
            best_acc = 0
            
            for epoch in range(epochs):
                train_loss, train_acc = train_epoch(model, train_loader, optimizer, criterion, device)
                
                if (epoch + 1) % 10 == 0:
                    test_acc = evaluate(model, test_loader, device)
                    print(f"  Epoch {epoch+1}: Test Acc = {test_acc:.2f}%")
                    
                    if test_acc > best_acc:
                        best_acc = test_acc
            
            train_time = time.time() - start_time
            
            results.append({
                'material': material,
                'delta_lambda': dλ,
                'lambda1': λ1,
                'lambda2': λ2,
                'best_accuracy': best_acc,
                'training_time_min': train_time / 60
            })
            
            print(f"  ✓ Best accuracy: {best_acc:.2f}%")
    
    # Save results
    df = pd.DataFrame(results)
    df.to_csv('results/phase3_slim/optimization/02_wavelength_sweep_results.csv', index=False)
    print("\n✅ Saved: results/phase3_slim/optimization/02_wavelength_sweep_results.csv")
    
    # Plot results
    plt.figure(figsize=(12, 6))
    
    for material in materials:
        material_data = df[df['material'] == material]
        plt.plot(material_data['delta_lambda'], material_data['best_accuracy'], 
                'o-', linewidth=2, markersize=8, label=material)
    
    plt.xlabel('Wavelength Separation Δλ (nm)')
    plt.ylabel('Test Accuracy (%)')
    plt.title('Wavelength Gap Optimization')
    plt.grid(True, alpha=0.3)
    plt.legend()
    
    # Highlight optimal region
    optimal_idx = df.groupby('material')['best_accuracy'].idxmax()
    for idx in optimal_idx:
        row = df.loc[idx]
        plt.plot(row['delta_lambda'], row['best_accuracy'], 'r*', markersize=15, 
                label=f"Optimal {row['material']}: {row['delta_lambda']} nm")
    
    plt.tight_layout()
    plt.savefig('figures/phase3/02_accuracy_vs_delta_lambda.png', dpi=300)
    print("✅ Saved: figures/phase3/02_accuracy_vs_delta_lambda.png")
    
    # Create table
    print("\n" + "="*60)
    print("WAVELENGTH OPTIMIZATION RESULTS")
    print("="*60)
    print(df.to_string(index=False))

if __name__ == "__main__":
    main()
