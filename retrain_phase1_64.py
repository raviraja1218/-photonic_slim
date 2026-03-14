"""
Retrain Phase 1 model with 64 modes for proper Phase 2 integration
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
from tqdm import tqdm
import os
from datetime import datetime

from src.architectures.clements_mesh import ClementsMesh

class Phase1Model64(nn.Module):
    """Phase 1 model with 64 modes"""
    def __init__(self, hidden_dim=64):
        super().__init__()
        self.downsample = nn.Linear(784, hidden_dim, bias=False)
        self.optical_mesh = ClementsMesh(hidden_dim, trainable=True)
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
    device = 'cuda'
    print("="*60)
    print("RETRAINING PHASE 1 MODEL (64 MODES)")
    print("="*60)
    
    # Create run directory
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_dir = f"results/phase1/mnist/run_64_{timestamp}"
    os.makedirs(run_dir, exist_ok=True)
    
    # Data
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.1307,), (0.3081,))
    ])
    
    train_loader = DataLoader(
        datasets.MNIST('./data', train=True, download=True, transform=transform),
        batch_size=64, shuffle=True
    )
    test_loader = DataLoader(
        datasets.MNIST('./data', train=False, transform=transform),
        batch_size=64, shuffle=False
    )
    
    # Model
    model = Phase1Model64(hidden_dim=64).to(device)
    print(f"Total parameters: {sum(p.numel() for p in model.parameters()):,}")
    
    optimizer = optim.Adam(model.parameters(), lr=0.001)
    criterion = nn.CrossEntropyLoss()
    
    best_acc = 0
    print("\nTraining...")
    
    for epoch in range(15):
        # Train
        model.train()
        train_loss = 0
        correct = 0
        total = 0
        
        for data, target in tqdm(train_loader, desc=f"Epoch {epoch+1}"):
            data, target = data.to(device), target.to(device)
            
            optimizer.zero_grad()
            output = model(data)
            loss = criterion(output, target)
            loss.backward()
            optimizer.step()
            
            train_loss += loss.item()
            _, predicted = output.max(1)
            total += target.size(0)
            correct += predicted.eq(target).sum().item()
        
        train_acc = 100. * correct / total
        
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
        
        test_acc = 100. * correct / total
        
        if test_acc > best_acc:
            best_acc = test_acc
            torch.save(model.state_dict(), f"{run_dir}/best_model.pt")
        
        print(f"Epoch {epoch+1}: Train Acc={train_acc:.2f}%, Test Acc={test_acc:.2f}%, Best={best_acc:.2f}%")
    
    print(f"\n✅ Best accuracy: {best_acc:.2f}%")
    print(f"✅ Model saved: {run_dir}/best_model.pt")
    
    # Save a copy for Phase 2
    torch.save(model.state_dict(), 'results/phase1/phase1_64.pt')
    print("✅ Copy saved: results/phase1/phase1_64.pt")

if __name__ == "__main__":
    train()
