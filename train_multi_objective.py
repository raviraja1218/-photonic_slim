"""
Multi-objective PINN training for both ER and accuracy
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
import numpy as np
from tqdm import tqdm
from datetime import datetime

from src.physics.thermal_crosstalk import ThermalCrosstalk
from src.physics.noise_models import NoisePipeline
from src.architectures.clements_mesh import ClementsMesh
from src.pinn.target_pinn import TargetPINN

class Phase1Model(nn.Module):
    def __init__(self):
        super().__init__()
        self.downsample = nn.Linear(784, 64, bias=False)
        self.optical_mesh = ClementsMesh(64, trainable=False)
        self.classifier = nn.Sequential(
            nn.ReLU(),
            nn.Linear(64, 256),
            nn.ReLU(),
            nn.Dropout(0.3),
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
    print("MULTI-OBJECTIVE PINN TRAINING")
    print("="*60)
    
    # Load Phase 1 model for accuracy feedback
    phase1 = Phase1Model().to(device)
    phase1.load_state_dict(torch.load('results/phase1/phase1_98.pt'))
    phase1.eval()
    
    # Freeze Phase 1
    for param in phase1.parameters():
        param.requires_grad = False
    
    # Initialize
    thermal = ThermalCrosstalk(64).to(device)
    noise = NoisePipeline(thermal, n_bits=4, noise_std=0.05).to(device)
    pinn = TargetPINN(64).to(device)
    
    # Dataset with MNIST-like distribution
    n_samples = 10000
    train_phases = torch.randn(n_samples, 64).to(device) * 0.5  # Match Phase 1 distribution
    train_loader = DataLoader(TensorDataset(train_phases), batch_size=128, shuffle=True)
    
    # Use real MNIST data for validation
    from torchvision import datasets, transforms
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.1307,), (0.3081,))
    ])
    val_dataset = datasets.MNIST('./data', train=False, transform=transform)
    val_loader = DataLoader(val_dataset, batch_size=128, shuffle=False)
    
    # Optimizer
    optimizer = optim.AdamW(pinn.parameters(), lr=0.0001, weight_decay=1e-5)
    
    best_acc = 0
    best_er = 0
    
    for epoch in range(50):
        pinn.train()
        total_loss = 0
        
        for batch in tqdm(train_loader, desc=f"Epoch {epoch+1}"):
            phases = batch[0]
            
            # Forward through PINN and noise
            compensated = pinn(phases)
            noisy = noise(compensated)
            
            # ER loss (optical quality)
            er_val = torch.std(noisy, dim=1).mean()
            loss_er = -er_val  # Maximize variation
            
            # Phase preservation loss (MSE)
            loss_mse = nn.MSELoss()(noisy, phases)
            
            # Combined loss - balance both objectives
            loss = loss_mse + 0.01 * loss_er
            
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(pinn.parameters(), 1.0)
            optimizer.step()
            
            total_loss += loss.item()
        
        # Validate on real MNIST every 5 epochs
        if (epoch + 1) % 5 == 0:
            pinn.eval()
            correct = 0
            total = 0
            ers = []
            
            with torch.no_grad():
                for data, target in val_loader:
                    data, target = data.to(device), target.to(device)
                    
                    # Apply PINN and noise
                    x = phase1.downsample(data.view(data.size(0), -1))
                    x = pinn(x)
                    x = noise(x)
                    
                    # Forward through optical mesh
                    x = x.to(torch.complex64)
                    x = phase1.optical_mesh(x)
                    x = torch.abs(x)**2
                    x = x.float()
                    output = phase1.classifier(x)
                    
                    # Accuracy
                    _, predicted = output.max(1)
                    total += target.size(0)
                    correct += predicted.eq(target).sum().item()
                    
                    # ER
                    er = torch.std(x, dim=1).mean().item()
                    ers.append(er)
            
            acc = 100. * correct / total
            mean_er = np.mean(ers)
            
            print(f"\nEpoch {epoch+1}:")
            print(f"  Loss: {total_loss/len(train_loader):.4f}")
            print(f"  Accuracy: {acc:.2f}%")
            print(f"  ER: {mean_er:.2f}")
            
            # Save best models
            if acc > best_acc:
                best_acc = acc
                torch.save(pinn.state_dict(), 'results/phase2/pinn/best_accuracy.pt')
                print(f"  ✅ New best accuracy model: {acc:.2f}%")
            
            if mean_er > best_er:
                best_er = mean_er
                torch.save(pinn.state_dict(), 'results/phase2/pinn/best_er.pt')
                print(f"  ✅ New best ER model: {mean_er:.2f}")
            
            # Check if we hit target
            if acc > 95 and mean_er > 40:
                print(f"\n🎉 TARGET ACHIEVED! Accuracy={acc:.2f}%, ER={mean_er:.2f}")
                return
    
    print(f"\n✅ Training complete. Best accuracy: {best_acc:.2f}%, Best ER: {best_er:.2f}")

if __name__ == "__main__":
    train()
