"""
Show that decoupling masks are necessary for depth scaling
Compares: With masks vs Without masks at various depths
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

from src.architectures.slim_working import WorkingSLiM

class SLiMWithoutMasks(nn.Module):
    """SLiM without decoupling masks (for comparison)"""
    def __init__(self, virtual_depth=10, num_classes=10):
        super().__init__()
        self.virtual_depth = virtual_depth
        self.encoder = nn.Sequential(
            nn.Flatten(),
            nn.Linear(784, 512),
            nn.ReLU(),
            nn.Linear(512, 32*32)
        )
        self.phase = nn.Parameter(torch.randn(1, 1, 32, 32) * 0.1)
        self.scale = nn.Parameter(torch.ones(1) * 0.01)
        self.classifier = nn.Sequential(
            nn.Linear(32*32, 256),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(128, num_classes)
        )
    
    def forward(self, x):
        batch_size = x.shape[0]
        x = self.encoder(x)
        x = x.view(batch_size, 1, 32, 32)
        x = x * self.scale
        field = x.to(torch.complex64)
        
        for k in range(self.virtual_depth):
            # Apply same phase every time (no mask variation)
            phase_complex = torch.exp(1j * self.phase)
            field = field * phase_complex
            
            # Normalize intensity
            intensity = torch.abs(field)**2
            mean_intensity = intensity.mean(dim=[1,2,3], keepdim=True)
            field = field / (torch.sqrt(mean_intensity) + 1e-8)
            
            # Nonlinearity
            magnitude = torch.abs(field)
            phase = torch.angle(field)
            magnitude = torch.relu(magnitude - 0.1)
            field = magnitude * torch.exp(1j * phase)
        
        features = torch.abs(field)**2
        features = features.view(batch_size, -1)
        return self.classifier(features)

def train_and_evaluate(model, train_loader, test_loader, epochs=10, device='cuda'):
    """Train model and return best accuracy"""
    optimizer = optim.Adam(model.parameters(), lr=0.001)
    criterion = nn.CrossEntropyLoss()
    
    best_acc = 0
    for epoch in range(epochs):
        model.train()
        for data, target in tqdm(train_loader, desc=f"Epoch {epoch+1}"):
            data, target = data.to(device), target.to(device)
            optimizer.zero_grad()
            loss = criterion(model(data), target)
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
    
    return best_acc

def main():
    device = 'cuda'
    print("="*60)
    print("DECOUPLING MASK ABLATION STUDY")
    print("="*60)
    
    # Data
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.1307,), (0.3081,))
    ])
    train_dataset = datasets.MNIST('./data', train=True, transform=transform)
    test_dataset = datasets.MNIST('./data', train=False, transform=transform)
    train_loader = DataLoader(train_dataset, batch_size=64, shuffle=True)
    test_loader = DataLoader(test_dataset, batch_size=64, shuffle=False)
    
    # Test depths
    depths = [1, 5, 10, 20, 30, 40, 50]
    results = []
    
    for depth in depths:
        print(f"\n--- Testing Depth = {depth} layers ---")
        
        # With masks
        model_with = WorkingSLiM(virtual_depth=depth).to(device)
        acc_with = train_and_evaluate(model_with, train_loader, test_loader, epochs=5)
        
        # Without masks
        model_without = SLiMWithoutMasks(virtual_depth=depth).to(device)
        acc_without = train_and_evaluate(model_without, train_loader, test_loader, epochs=5)
        
        results.append({
            'depth': depth,
            'accuracy_with_masks': acc_with,
            'accuracy_without_masks': acc_without
        })
        
        print(f"Depth {depth}: With Masks = {acc_with:.2f}%, Without Masks = {acc_without:.2f}%")
    
    # Save results
    df = pd.DataFrame(results)
    df.to_csv('results/phase3_slim/Ph3_Mask_Ablation.csv', index=False)
    print("\n✅ Saved: results/phase3_slim/Ph3_Mask_Ablation.csv")
    
    # Plot
    plt.figure(figsize=(10, 6))
    plt.plot(df['depth'], df['accuracy_with_masks'], 'g-', linewidth=2, marker='o', label='With Decoupling Masks')
    plt.plot(df['depth'], df['accuracy_without_masks'], 'r--', linewidth=2, marker='x', label='Without Masks')
    plt.xlabel('Virtual Depth (layers)')
    plt.ylabel('Accuracy (%)')
    plt.title('Decoupling Masks: Essential for Deep Recurrent SLiM')
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig('figures/phase3/Ph3_Mask_Ablation.png', dpi=300)
    print("✅ Saved: figures/phase3/Ph3_Mask_Ablation.png")

if __name__ == "__main__":
    main()
