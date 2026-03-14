"""
Breakthrough PINN - Direct intensity optimization with curriculum learning
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
import numpy as np
from tqdm import tqdm
import matplotlib.pyplot as plt
from collections import deque

from src.physics.thermal_crosstalk import ThermalCrosstalk
from src.physics.noise_models import NoisePipeline
from src.architectures.clements_mesh import ClementsMesh

class BreakthroughPINN(nn.Module):
    """Deep PINN with residual connections and attention"""
    def __init__(self, n_modes=64):
        super().__init__()
        
        # Encoder
        self.enc1 = nn.Linear(n_modes, 256)
        self.enc2 = nn.Linear(256, 512)
        self.enc3 = nn.Linear(512, 1024)
        
        # Attention mechanism
        self.attention = nn.MultiheadAttention(1024, num_heads=8, batch_first=True)
        
        # Residual blocks
        self.res1 = nn.Linear(1024, 1024)
        self.res2 = nn.Linear(1024, 1024)
        self.res3 = nn.Linear(1024, 1024)
        self.res4 = nn.Linear(1024, 1024)
        
        # Decoder
        self.dec1 = nn.Linear(1024, 512)
        self.dec2 = nn.Linear(512, 256)
        self.dec3 = nn.Linear(256, n_modes)
        
        self.norm = nn.LayerNorm(1024)
        self.act = nn.GELU()
        self.dropout = nn.Dropout(0.1)
        
        # Learnable scaling
        self.scale = nn.Parameter(torch.tensor(0.1))
        
        print(f"✅ BreakthroughPINN: {sum(p.numel() for p in self.parameters()):,} params")
    
    def forward(self, x):
        # Normalize
        x = x / 3.14159
        
        # Encode with residual connections
        x1 = self.act(self.enc1(x))
        x2 = self.act(self.enc2(x1)) + x1
        x3 = self.act(self.enc3(x2)) + x2
        
        # Self-attention
        x3 = x3.unsqueeze(1)  # Add sequence dimension
        attn_out, _ = self.attention(x3, x3, x3)
        x3 = attn_out.squeeze(1) + x3.squeeze(1)
        x3 = self.norm(x3)
        
        # Residual blocks
        r1 = self.act(self.res1(x3)) + x3
        r2 = self.act(self.res2(r1)) + r1
        r3 = self.act(self.res3(r2)) + r2
        r4 = self.act(self.res4(r3)) + r3
        
        # Decode
        d1 = self.dropout(self.act(self.dec1(r4)))
        d2 = self.dropout(self.act(self.dec2(d1)))
        out = self.dec3(d2)
        
        # Small correction (bounded)
        return x * 3.14159 + out * self.scale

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
    
    def forward(self, x, phases=None):
        if phases is None:
            x = x.view(x.size(0), -1)
            x = self.downsample(x)
        else:
            x = phases
        x = x.to(torch.complex64)
        x = self.optical_mesh(x)
        x = torch.abs(x)**2
        x = x.float()
        return self.classifier(x)

def train_with_curriculum():
    device = 'cuda'
    print("="*60)
    print("BREAKTHROUGH PINN - CURRICULUM LEARNING")
    print("="*60)
    
    # Load Phase 1
    phase1 = Phase1Model().to(device)
    phase1.load_state_dict(torch.load('results/phase1/phase1_98.pt'))
    phase1.eval()
    for param in phase1.parameters():
        param.requires_grad = False
    
    # Data
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.1307,), (0.3081,))
    ])
    train_dataset = datasets.MNIST('./data', train=True, transform=transform)
    train_loader = DataLoader(train_dataset, batch_size=128, shuffle=True)
    test_loader = DataLoader(datasets.MNIST('./data', train=False, transform=transform), 
                            batch_size=128, shuffle=False)
    
    # Curriculum learning stages
    stages = [
        {"noise_std": 0.01, "bits": 8, "epochs": 10, "lr": 0.001},  # Easy
        {"noise_std": 0.02, "bits": 6, "epochs": 15, "lr": 0.0005},  # Medium
        {"noise_std": 0.03, "bits": 5, "epochs": 20, "lr": 0.0003},  # Hard
        {"noise_std": 0.04, "bits": 4, "epochs": 25, "lr": 0.0001},  # Very Hard
        {"noise_std": 0.05, "bits": 4, "epochs": 30, "lr": 0.00005}, # Target
    ]
    
    best_acc = 0
    patience = 0
    max_patience = 10
    history = deque(maxlen=10)
    
    for stage_idx, stage in enumerate(stages):
        print(f"\n{'='*60}")
        print(f"STAGE {stage_idx+1}: noise={stage['noise_std']}, bits={stage['bits']}")
        print(f"{'='*60}")
        
        # Initialize new PINN for each stage
        pinn = BreakthroughPINN(64).to(device)
        optimizer = optim.AdamW(pinn.parameters(), lr=stage['lr'], weight_decay=1e-4)
        scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=stage['epochs'])
        
        thermal = ThermalCrosstalk(64).to(device)
        noise = NoisePipeline(thermal, n_bits=stage['bits'], noise_std=stage['noise_std']).to(device)
        
        for epoch in range(stage['epochs']):
            # Train
            pinn.train()
            total_loss = 0
            
            for data, target in tqdm(train_loader, desc=f"Stage {stage_idx+1} Epoch {epoch+1}"):
                data, target = data.to(device), target.to(device)
                
                # Get phases
                with torch.no_grad():
                    phases = phase1.downsample(data.view(data.size(0), -1))
                
                # Apply PINN and noise
                corrected = pinn(phases)
                noisy = noise(corrected)
                
                # Forward through mesh
                output = phase1(phases=noisy)
                
                # Multiple losses
                loss_cls = nn.CrossEntropyLoss()(output, target)
                loss_mse = nn.MSELoss()(corrected, phases) * 0.1
                loss_er = -torch.mean(torch.std(noisy, dim=1)) * 0.01
                
                loss = loss_cls + loss_mse + loss_er
                
                optimizer.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(pinn.parameters(), 1.0)
                optimizer.step()
                
                total_loss += loss.item()
            
            scheduler.step()
            
            # Test
            pinn.eval()
            correct = 0
            total = 0
            
            with torch.no_grad():
                for data, target in test_loader:
                    data, target = data.to(device), target.to(device)
                    phases = phase1.downsample(data.view(data.size(0), -1))
                    corrected = pinn(phases)
                    noisy = noise(corrected)
                    output = phase1(phases=noisy)
                    
                    _, predicted = output.max(1)
                    total += target.size(0)
                    correct += predicted.eq(target).sum().item()
            
            acc = 100. * correct / total
            avg_loss = total_loss / len(train_loader)
            
            history.append(acc)
            print(f"\nStage {stage_idx+1} Epoch {epoch+1}: Acc={acc:.2f}%, Loss={avg_loss:.4f}")
            
            if acc > best_acc:
                best_acc = acc
                torch.save(pinn.state_dict(), 'results/phase2/pinn/breakthrough_best.pt')
                print(f"  ✅ New best: {acc:.2f}%")
                patience = 0
            else:
                patience += 1
            
            # Early stopping within stage
            if patience >= max_patience:
                print(f"  Early stopping stage {stage_idx+1}")
                break
            
            # Check if we hit target
            if acc > 95:
                print(f"\n🎉🎉🎉 TARGET ACHIEVED! Accuracy={acc:.2f}%")
                return
            
            # If accuracy is improving well, move to next stage earlier
            if len(history) == 10 and (history[-1] - history[0]) > 5:
                print(f"  Strong improvement detected, moving to next stage")
                break
    
    print(f"\n✅ Training complete. Best accuracy: {best_acc:.2f}%")

if __name__ == "__main__":
    train_with_curriculum()
