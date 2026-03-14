"""
Optimized Phase 1 Training for 98% Accuracy
- Uses better optimizer (AdamW)
- Cosine annealing learning rate
- Data augmentation
- Gradient clipping
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
from tqdm import tqdm
import os
from datetime import datetime
import numpy as np

from src.architectures.clements_mesh import ClementsMesh

class Phase1ModelOpt(nn.Module):
    """Optimized Phase 1 architecture"""
    def __init__(self, hidden_dim=64):
        super().__init__()
        self.downsample = nn.Linear(784, hidden_dim, bias=False)
        self.optical_mesh = ClementsMesh(hidden_dim, trainable=True)
        self.classifier = nn.Sequential(
            nn.ReLU(),
            nn.Linear(hidden_dim, 256),  # Wider layer
            nn.ReLU(),
            nn.Dropout(0.3),              # Prevent overfitting
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Dropout(0.2),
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
    device = 'cuda'
    print("="*60)
    print("OPTIMIZED PHASE 1 TRAINING (Target: 98%)")
    print("="*60)
    
    # Create run directory
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_dir = f"results/phase1/mnist/run_98_{timestamp}"
    os.makedirs(run_dir, exist_ok=True)
    
    # Enhanced data augmentation
    transform_train = transforms.Compose([
        transforms.RandomRotation(5),           # Small rotations
        transforms.RandomAffine(0, shear=5),    # Small shear
        transforms.ToTensor(),
        transforms.Normalize((0.1307,), (0.3081,))
    ])
    
    transform_test = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.1307,), (0.3081,))
    ])
    
    train_dataset = datasets.MNIST('./data', train=True, download=True, transform=transform_train)
    test_dataset = datasets.MNIST('./data', train=False, transform=transform_test)
    
    train_loader = DataLoader(train_dataset, batch_size=128, shuffle=True, num_workers=4, pin_memory=True)
    test_loader = DataLoader(test_dataset, batch_size=128, shuffle=False, num_workers=4, pin_memory=True)
    
    # Model with optimized architecture
    model = Phase1ModelOpt(hidden_dim=64).to(device)
    print(f"Total parameters: {sum(p.numel() for p in model.parameters()):,}")
    
    # Better optimizer
    optimizer = optim.AdamW(model.parameters(), lr=0.001, weight_decay=1e-4)
    
    # Cosine annealing scheduler
    scheduler = optim.lr_scheduler.CosineAnnealingWarmRestarts(
        optimizer, T_0=10, T_mult=2, eta_min=1e-6
    )
    
    criterion = nn.CrossEntropyLoss()
    
    best_acc = 0
    patience = 0
    max_patience = 10
    
    print("\nTraining...")
    print("-" * 60)
    
    for epoch in range(30):  # 30 epochs max
        # Training
        model.train()
        train_loss = 0
        correct = 0
        total = 0
        
        pbar = tqdm(train_loader, desc=f"Epoch {epoch+1}")
        for data, target in pbar:
            data, target = data.to(device), target.to(device)
            
            optimizer.zero_grad()
            output = model(data)
            loss = criterion(output, target)
            loss.backward()
            
            # Gradient clipping
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            
            optimizer.step()
            scheduler.step()  # Update learning rate each batch
            
            train_loss += loss.item()
            _, predicted = output.max(1)
            total += target.size(0)
            correct += predicted.eq(target).sum().item()
            
            pbar.set_postfix({
                'loss': f'{train_loss/(pbar.n+1):.4f}',
                'acc': f'{100.*correct/total:.2f}%',
                'lr': f'{optimizer.param_groups[0]["lr"]:.2e}'
            })
        
        train_acc = 100. * correct / total
        
        # Testing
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
        
        test_acc = 100. * correct / total
        
        print(f"\nEpoch {epoch+1}: Train Acc={train_acc:.2f}%, Test Acc={test_acc:.2f}%, Best={best_acc:.2f}%")
        
        # Save best model
        if test_acc > best_acc:
            best_acc = test_acc
            torch.save(model.state_dict(), f"{run_dir}/best_model.pt")
            torch.save(model.state_dict(), 'results/phase1/phase1_98.pt')
            print(f"  ✅ New best model saved! ({best_acc:.2f}%)")
            patience = 0
        else:
            patience += 1
            
        # Early stopping
        if patience >= max_patience:
            print(f"\nEarly stopping at epoch {epoch+1}")
            break
        
        print("-" * 60)
    
    print(f"\n{'='*60}")
    print(f"TRAINING COMPLETE")
    print(f"{'='*60}")
    print(f"Best accuracy: {best_acc:.2f}%")
    print(f"Model saved: {run_dir}/best_model.pt")
    print(f"Copy saved: results/phase1/phase1_98.pt")
    
    if best_acc >= 98.0:
        print(f"\n🎉 TARGET ACHIEVED: 98%!")
    else:
        print(f"\n⚠️ Final accuracy: {best_acc:.2f}% (target 98%)")

if __name__ == "__main__":
    train()
