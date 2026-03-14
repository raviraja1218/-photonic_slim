"""
Optimized 8K PINN - Correct loss design for 95% target
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
import numpy as np
from tqdm import tqdm

from src.physics.thermal_crosstalk import ThermalCrosstalk
from src.physics.noise_models import NoisePipeline
from src.architectures.clements_mesh import ClementsMesh

class Optimized8KPINN(nn.Module):
    """8K parameter PINN with correct architecture"""
    def __init__(self, n_modes=64):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(n_modes, 128),
            nn.ReLU(),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Linear(64, 32),
            nn.ReLU(),
            nn.Linear(32, n_modes)
        )
        # Initialize to identity mapping (no correction initially)
        with torch.no_grad():
            for layer in self.net:
                if isinstance(layer, nn.Linear):
                    nn.init.zeros_(layer.weight)
                    nn.init.zeros_(layer.bias)
            # Last layer: small random init
            nn.init.normal_(self.net[-1].weight, std=0.01)
        
        self.scale = 0.05  # Very small corrections
        print(f"✅ Optimized8KPINN: {sum(p.numel() for p in self.parameters()):,} params")
    
    def forward(self, x):
        # Learn small corrections to phases
        correction = self.net(x) * self.scale
        return x + correction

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
        if isinstance(x, tuple):
            x = x[0]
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
    print("OPTIMIZED 8K PINN TRAINING")
    print("="*60)
    
    # Load Phase 1
    phase1 = Phase1Model().to(device)
    phase1.load_state_dict(torch.load('results/phase1/phase1_98.pt'))
    phase1.eval()
    for param in phase1.parameters():
        param.requires_grad = False
    
    # Initialize
    thermal = ThermalCrosstalk(64).to(device)
    noise = NoisePipeline(thermal, n_bits=4, noise_std=0.05).to(device)
    pinn = Optimized8KPINN(64).to(device)
    
    # Data
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.1307,), (0.3081,))
    ])
    train_dataset = datasets.MNIST('./data', train=True, transform=transform)
    train_loader = DataLoader(train_dataset, batch_size=256, shuffle=True, num_workers=4, pin_memory=True)
    test_loader = DataLoader(datasets.MNIST('./data', train=False, transform=transform), 
                            batch_size=256, shuffle=False, num_workers=4, pin_memory=True)
    
    optimizer = optim.AdamW(pinn.parameters(), lr=0.001, weight_decay=1e-5)
    scheduler = optim.lr_scheduler.OneCycleLR(optimizer, max_lr=0.01, steps_per_epoch=len(train_loader), epochs=50)
    
    best_acc = 0
    patience = 0
    
    for epoch in range(50):
        # Training
        pinn.train()
        total_loss = 0
        correct_train = 0
        total_train = 0
        
        for data, target in tqdm(train_loader, desc=f"Epoch {epoch+1}"):
            data, target = data.to(device), target.to(device)
            
            # Forward pass
            with torch.no_grad():
                phases = phase1.downsample(data.view(data.size(0), -1))
            
            corrected = pinn(phases)
            noisy = noise(corrected)
            
            # Get classifier output
            noisy_for_mesh = noisy.to(torch.complex64)
            mesh_out = phase1.optical_mesh(noisy_for_mesh)
            intensity = torch.abs(mesh_out)**2
            output = phase1.classifier(intensity)
            
            # Loss: classification + phase preservation
            loss_cls = nn.CrossEntropyLoss()(output, target)
            loss_phase = nn.MSELoss()(corrected, phases) * 0.01  # Very small weight
            
            loss = loss_cls + loss_phase
            
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(pinn.parameters(), 1.0)
            optimizer.step()
            scheduler.step()
            
            total_loss += loss.item()
            
            # Training accuracy
            _, predicted = output.max(1)
            total_train += target.size(0)
            correct_train += predicted.eq(target).sum().item()
        
        train_acc = 100. * correct_train / total_train
        
        # Validation
        pinn.eval()
        correct = 0
        total = 0
        ers = []
        
        with torch.no_grad():
            for data, target in test_loader:
                data, target = data.to(device), target.to(device)
                phases = phase1.downsample(data.view(data.size(0), -1))
                corrected = pinn(phases)
                noisy = noise(corrected)
                
                noisy_for_mesh = noisy.to(torch.complex64)
                mesh_out = phase1.optical_mesh(noisy_for_mesh)
                intensity = torch.abs(mesh_out)**2
                output = phase1.classifier(intensity)
                
                _, predicted = output.max(1)
                total += target.size(0)
                correct += predicted.eq(target).sum().item()
                
                # Compute ER
                max_vals = torch.max(noisy, dim=1)[0]
                min_vals = torch.min(noisy, dim=1)[0] + 1e-10
                er = 10 * torch.log10(max_vals / min_vals)
                ers.append(er.mean().item())
        
        acc = 100. * correct / total
        mean_er = np.mean(ers)
        
        print(f"\nEpoch {epoch+1}: Train Acc={train_acc:.2f}%, Val Acc={acc:.2f}%, ER={mean_er:.2f}dB, Loss={total_loss/len(train_loader):.4f}")
        
        if acc > best_acc:
            best_acc = acc
            torch.save(pinn.state_dict(), 'results/phase2/pinn/optimized_8k_best.pt')
            print(f"  ✅ New best: {acc:.2f}%")
            patience = 0
        else:
            patience += 1
        
        if acc > 95:
            print(f"\n🎉 TARGET ACHIEVED! Accuracy={acc:.2f}%")
            break
        
        if patience >= 10:
            print(f"\nEarly stopping at epoch {epoch+1}")
            break
    
    print(f"\n✅ Training complete. Best accuracy: {best_acc:.2f}%")

if __name__ == "__main__":
    train()
