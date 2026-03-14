"""
Final MNIST Check - Original 64-dim mesh with optimizations
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
import numpy as np
from tqdm import tqdm
import time

from src.architectures.clements_mesh import ClementsMesh
from torch.cuda.amp import autocast, GradScaler

class FinalMNISTNet(nn.Module):
    def __init__(self, hidden_dim=64):  # Back to original 64
        super().__init__()
        self.downsample = nn.Linear(784, hidden_dim, bias=False)
        self.optical_mesh = ClementsMesh(hidden_dim, trainable=True)
        # Keep original classifier
        self.classifier = nn.Sequential(
            nn.ReLU(),
            nn.Linear(hidden_dim, 128),
            nn.ReLU(),
            nn.Linear(128, 10)
        )
    
    def forward(self, x):
        x = x.view(x.size(0), -1)
        x = self.downsample(x)
        x = x.to(torch.complex64)
        x = self.optical_mesh(x)
        x = torch.abs(x)**2
        x = x.float()
        return self.classifier(x)

def train():
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print("="*60)
    print("FINAL CHECK - ORIGINAL SPECS")
    print("="*60)
    print(f"Device: {device}")
    print(f"Hidden dim: 64 (original)")
    print(f"Classifier: 64→128→10 (original)")
    
    # Optimized data loading
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.1307,), (0.3081,))
    ])
    
    train_loader = DataLoader(
        datasets.MNIST('./data', train=True, download=True, transform=transform),
        batch_size=128, shuffle=True, num_workers=4, pin_memory=True
    )
    test_loader = DataLoader(
        datasets.MNIST('./data', train=False, transform=transform),
        batch_size=128, shuffle=False, num_workers=4, pin_memory=True
    )
    
    # Model with original specs
    model = FinalMNISTNet(hidden_dim=64).to(device)
    
    # Count parameters
    total_params = sum(p.numel() for p in model.parameters())
    optical_params = model.optical_mesh.get_parameter_count()
    print(f"\nTotal parameters: {total_params}")
    print(f"  Optical mesh: {optical_params}")
    print(f"  Classifier: {total_params - optical_params}")
    
    # Training setup
    scaler = GradScaler()
    optimizer = optim.Adam(model.parameters(), lr=0.001)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=20)
    criterion = nn.CrossEntropyLoss()
    
    best_acc = 0
    start_time = time.time()
    
    for epoch in range(15):
        # Train
        model.train()
        train_correct = 0
        train_total = 0
        
        for data, target in tqdm(train_loader, desc=f"Epoch {epoch+1}"):
            data, target = data.to(device), target.to(device)
            
            optimizer.zero_grad()
            
            with autocast():
                output = model(data)
                loss = criterion(output, target)
            
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            
            _, predicted = output.max(1)
            train_total += target.size(0)
            train_correct += predicted.eq(target).sum().item()
        
        train_acc = 100. * train_correct / train_total
        
        # Test
        model.eval()
        test_correct = 0
        test_total = 0
        
        with torch.no_grad():
            for data, target in test_loader:
                data, target = data.to(device), target.to(device)
                with autocast():
                    output = model(data)
                _, predicted = output.max(1)
                test_total += target.size(0)
                test_correct += predicted.eq(target).sum().item()
        
        test_acc = 100. * test_correct / test_total
        scheduler.step()
        
        if test_acc > best_acc:
            best_acc = test_acc
        
        elapsed = time.time() - start_time
        print(f"Epoch {epoch+1}: Train={train_acc:.2f}%, Test={test_acc:.2f}%, Best={best_acc:.2f}%, Time={elapsed/60:.1f}min")
        
        if best_acc >= 98.0:
            print(f"\n✅ TARGET ACHIEVED: {best_acc:.2f}%")
            break
    
    print(f"\nFinal best accuracy: {best_acc:.2f}%")
    return best_acc

if __name__ == "__main__":
    acc = train()
    
    print("\n" + "="*60)
    if acc >= 98.0:
        print("✅ PHASE 1 TARGET 1.5 ACHIEVED")
    else:
        print(f"⚠️ Current: {acc:.2f}% (Target: 98.0%)")
    print("="*60)
