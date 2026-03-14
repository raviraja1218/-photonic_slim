"""
Multi-objective PINN training - FIXED with correct ER calculation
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

def compute_extinction_ratio(intensity):
    """Compute ER in dB"""
    max_vals = torch.max(intensity, dim=1)[0]
    min_vals = torch.min(intensity, dim=1)[0] + 1e-10
    er = 10 * torch.log10(max_vals / min_vals)
    return er.mean().item()

def train():
    device = 'cuda'
    print("="*60)
    print("MULTI-OBJECTIVE PINN TRAINING - FIXED")
    print("="*60)
    
    # Load Phase 1 model
    phase1 = Phase1Model().to(device)
    phase1.load_state_dict(torch.load('results/phase1/phase1_98.pt'))
    phase1.eval()
    for param in phase1.parameters():
        param.requires_grad = False
    
    # Initialize
    thermal = ThermalCrosstalk(64).to(device)
    noise = NoisePipeline(thermal, n_bits=4, noise_std=0.05).to(device)
    pinn = TargetPINN(64).to(device)
    
    # Training dataset - random phases
    n_samples = 20000
    train_phases = torch.rand(n_samples, 64).to(device) * 2 * np.pi
    train_loader = DataLoader(TensorDataset(train_phases), batch_size=256, shuffle=True)
    
    # Validation with real MNIST
    from torchvision import datasets, transforms
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.1307,), (0.3081,))
    ])
    val_dataset = datasets.MNIST('./data', train=False, transform=transform)
    val_loader = DataLoader(val_dataset, batch_size=256, shuffle=False)
    
    optimizer = optim.AdamW(pinn.parameters(), lr=0.0001, weight_decay=1e-5)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='max', patience=5, factor=0.5)
    
    best_acc = 0
    best_er = 0
    
    for epoch in range(50):
        # Training
        pinn.train()
        total_loss = 0
        
        for batch in tqdm(train_loader, desc=f"Epoch {epoch+1}"):
            phases = batch[0]
            
            # Forward through PINN and noise
            compensated = pinn(phases)
            noisy = noise(compensated)
            
            # Phase preservation loss
            loss_mse = nn.MSELoss()(noisy, phases)
            
            # ER loss (in dB) - maximize ER
            max_vals = torch.max(noisy, dim=1)[0]
            min_vals = torch.min(noisy, dim=1)[0] + 1e-10
            er_db = 10 * torch.log10(max_vals / min_vals)
            loss_er = -torch.mean(er_db)  # Negative because we want to maximize
            
            # Combined loss - weighted for ER
            loss = loss_mse + 0.1 * loss_er
            
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(pinn.parameters(), 1.0)
            optimizer.step()
            
            total_loss += loss.item()
        
        # Validation every 5 epochs
        if (epoch + 1) % 5 == 0:
            pinn.eval()
            correct = 0
            total = 0
            ers = []
            
            with torch.no_grad():
                for data, target in val_loader:
                    data, target = data.to(device), target.to(device)
                    
                    # Get downsampled phases
                    x = phase1.downsample(data.view(data.size(0), -1))
                    
                    # Apply PINN and noise
                    x = pinn(x)
                    x = noise(x)
                    
                    # Forward through optical mesh
                    x = x.to(torch.complex64)
                    x = phase1.optical_mesh(x)
                    intensity = torch.abs(x)**2
                    
                    # Compute ER for this batch
                    er_batch = compute_extinction_ratio(intensity)
                    ers.append(er_batch)
                    
                    # Classification
                    output = phase1.classifier(intensity)
                    _, predicted = output.max(1)
                    total += target.size(0)
                    correct += predicted.eq(target).sum().item()
            
            acc = 100. * correct / total
            mean_er = np.mean(ers)
            
            print(f"\nEpoch {epoch+1}:")
            print(f"  Loss: {total_loss/len(train_loader):.4f}")
            print(f"  Accuracy: {acc:.2f}%")
            print(f"  Extinction Ratio: {mean_er:.2f} dB")
            
            scheduler.step(acc)
            
            # Save best models
            if acc > best_acc:
                best_acc = acc
                torch.save(pinn.state_dict(), 'results/phase2/pinn/best_accuracy.pt')
                print(f"  ✅ New best accuracy: {acc:.2f}%")
            
            if mean_er > best_er:
                best_er = mean_er
                torch.save(pinn.state_dict(), 'results/phase2/pinn/best_er.pt')
                print(f"  ✅ New best ER: {mean_er:.2f} dB")
            
            # Check targets
            if acc > 95:
                print(f"  ✅ Accuracy target achieved! >95%")
            if mean_er > 60:
                print(f"  ✅ ER target achieved! >60 dB")
            
            if acc > 95 and mean_er > 60:
                print(f"\n🎉🎉🎉 ALL TARGETS ACHIEVED! Accuracy={acc:.2f}%, ER={mean_er:.2f}dB")
                return
    
    print(f"\n✅ Training complete. Best accuracy: {best_acc:.2f}%, Best ER: {best_er:.2f} dB")

if __name__ == "__main__":
    train()
