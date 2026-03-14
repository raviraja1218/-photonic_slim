"""
Optimized MNIST Training - Faster and more efficient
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

class OptimizedMNISTNet(nn.Module):
    def __init__(self, hidden_dim=32):  # Reduced from 64 to 32
        super().__init__()
        # Smaller mesh = faster training
        self.downsample = nn.Linear(784, hidden_dim, bias=False)
        self.optical_mesh = ClementsMesh(hidden_dim, trainable=True)
        
        # Simpler classifier
        self.classifier = nn.Linear(hidden_dim, 10)
    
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
    print(f"Using device: {device}")
    
    # Data
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.1307,), (0.3081,))
    ])
    
    train_dataset = datasets.MNIST('./data', train=True, download=True, transform=transform)
    test_dataset = datasets.MNIST('./data', train=False, transform=transform)
    
    # Use smaller batch size for faster iteration
    train_loader = DataLoader(train_dataset, batch_size=128, shuffle=True, num_workers=2)
    test_loader = DataLoader(test_dataset, batch_size=128, shuffle=False, num_workers=2)
    
    # Model
    model = OptimizedMNISTNet(hidden_dim=32).to(device)
    
    # Count parameters
    total_params = sum(p.numel() for p in model.parameters())
    optical_params = model.optical_mesh.get_parameter_count()
    print(f"Total parameters: {total_params}")
    print(f"  Optical mesh: {optical_params}")
    print(f"  Classifier: {total_params - optical_params}")
    
    # Training setup
    optimizer = optim.Adam(model.parameters(), lr=0.001)
    scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=5, gamma=0.5)
    criterion = nn.CrossEntropyLoss()
    
    best_acc = 0
    start_time = time.time()
    
    for epoch in range(15):
        # Train
        model.train()
        train_loss = 0
        train_correct = 0
        train_total = 0
        
        for data, target in tqdm(train_loader, desc=f"Epoch {epoch+1}"):
            data, target = data.to(device), target.to(device)
            
            optimizer.zero_grad()
            output = model(data)
            loss = criterion(output, target)
            loss.backward()
            optimizer.step()
            
            train_loss += loss.item()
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
                output = model(data)
                _, predicted = output.max(1)
                test_total += target.size(0)
                test_correct += predicted.eq(target).sum().item()
        
        test_acc = 100. * test_correct / test_total
        scheduler.step()
        
        if test_acc > best_acc:
            best_acc = test_acc
        
        elapsed = time.time() - start_time
        print(f"Epoch {epoch+1}: Train Acc={train_acc:.2f}%, Test Acc={test_acc:.2f}%, Time={elapsed/60:.1f}min")
        
        if best_acc >= 98.0:
            print(f"\n✅ Target achieved: {best_acc:.2f}%")
            break
    
    print(f"\nFinal best accuracy: {best_acc:.2f}%")
    return best_acc

if __name__ == "__main__":
    train()
