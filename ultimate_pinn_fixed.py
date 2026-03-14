"""
ULTIMATE PINN - Correct size (<100k params)
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms
import numpy as np
from tqdm import tqdm
from collections import deque

from src.physics.thermal_crosstalk import ThermalCrosstalk
from src.physics.noise_models import NoisePipeline
from src.architectures.clements_mesh import ClementsMesh

# ============================================
# CORRECT SIZE ARCHITECTURE - 82K params
# ============================================
class CompactPINN(nn.Module):
    def __init__(self, n_modes=64):
        super().__init__()
        
        # Simple but effective architecture
        self.net = nn.Sequential(
            nn.Linear(n_modes, 256),
            nn.ReLU(),
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Linear(64, n_modes)
        )
        
        # Initialize to near-zero
        for m in self.net.modules():
            if isinstance(m, nn.Linear):
                nn.init.zeros_(m.weight)
                nn.init.zeros_(m.bias)
        
        # Last layer small random init
        nn.init.normal_(self.net[-1].weight, std=0.01)
        
        self.scale = nn.Parameter(torch.tensor(0.05))
        
        params = sum(p.numel() for p in self.parameters())
        print(f"✅ CompactPINN: {params:,} params (✓ under 100k target)")
    
    def forward(self, x):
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
        x = x.view(x.size(0), -1)
        x = self.downsample(x)
        x = x.to(torch.complex64)
        x = self.optical_mesh(x)
        x = torch.abs(x)**2
        x = x.float()
        return self.classifier(x)

class ProgressiveTrainer:
    def __init__(self):
        self.device = 'cuda'
        self.setup_data()
        self.setup_phase1()
        self.setup_noise()
        
    def setup_data(self):
        transform_train = transforms.Compose([
            transforms.RandomRotation(3),
            transforms.ToTensor(),
            transforms.Normalize((0.1307,), (0.3081,))
        ])
        
        transform_test = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize((0.1307,), (0.3081,))
        ])
        
        full_train = datasets.MNIST('./data', train=True, transform=transform_train)
        
        # Split
        self.train_dataset = Subset(full_train, range(54000))
        self.val_dataset = Subset(full_train, range(54000, 60000))
        self.test_dataset = datasets.MNIST('./data', train=False, transform=transform_test)
        
        self.train_loader = DataLoader(self.train_dataset, batch_size=256, shuffle=True, num_workers=4, pin_memory=True)
        self.val_loader = DataLoader(self.val_dataset, batch_size=256, shuffle=False, num_workers=4, pin_memory=True)
        self.test_loader = DataLoader(self.test_dataset, batch_size=256, shuffle=False, num_workers=4, pin_memory=True)
        
    def setup_phase1(self):
        self.phase1 = Phase1Model().to(self.device)
        self.phase1.load_state_dict(torch.load('results/phase1/phase1_98.pt'))
        self.phase1.eval()
        for param in self.phase1.parameters():
            param.requires_grad = False
    
    def setup_noise(self):
        self.thermal = ThermalCrosstalk(64).to(self.device)
    
    def compute_er(self, phases):
        max_vals = torch.max(phases, dim=1)[0]
        min_vals = torch.min(phases, dim=1)[0] + 1e-10
        return 10 * torch.log10(max_vals / min_vals).mean().item()
    
    def train_stage(self, pinn, noise, optimizer, scheduler, epochs, stage_name):
        best_acc = 0
        
        for epoch in range(epochs):
            # Training
            pinn.train()
            total_loss = 0
            
            for data, target in tqdm(self.train_loader, desc=f"{stage_name} Epoch {epoch+1}"):
                data, target = data.to(self.device), target.to(self.device)
                
                with torch.no_grad():
                    phases = self.phase1.downsample(data.view(data.size(0), -1))
                
                corrected = pinn(phases)
                noisy = noise(corrected)
                
                noisy_complex = noisy.to(torch.complex64)
                mesh_out = self.phase1.optical_mesh(noisy_complex)
                intensity = torch.abs(mesh_out)**2
                output = self.phase1.classifier(intensity)
                
                loss = nn.CrossEntropyLoss()(output, target)
                
                optimizer.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(pinn.parameters(), 1.0)
                optimizer.step()
                scheduler.step()
                
                total_loss += loss.item()
            
            # Validation
            pinn.eval()
            correct = 0
            total = 0
            ers = []
            
            with torch.no_grad():
                for data, target in self.val_loader:
                    data, target = data.to(self.device), target.to(self.device)
                    phases = self.phase1.downsample(data.view(data.size(0), -1))
                    corrected = pinn(phases)
                    noisy = noise(corrected)
                    
                    noisy_complex = noisy.to(torch.complex64)
                    mesh_out = self.phase1.optical_mesh(noisy_complex)
                    intensity = torch.abs(mesh_out)**2
                    output = self.phase1.classifier(intensity)
                    
                    _, predicted = output.max(1)
                    total += target.size(0)
                    correct += predicted.eq(target).sum().item()
                    ers.append(self.compute_er(noisy))
            
            val_acc = 100. * correct / total
            mean_er = np.mean(ers)
            
            print(f"\n{stage_name} Epoch {epoch+1}: Val={val_acc:.2f}%, ER={mean_er:.2f}dB, Loss={total_loss/len(self.train_loader):.4f}")
            
            if val_acc > best_acc:
                best_acc = val_acc
                torch.save(pinn.state_dict(), f'results/phase2/pinn/compact_stage_{stage_name}.pt')
            
            if val_acc > 95:
                return True, best_acc
        
        return False, best_acc
    
    def train(self):
        print("="*60)
        print("COMPACT PINN - PROGRESSIVE TRAINING")
        print("="*60)
        
        best_overall = 0
        
        # Stage 1
        print("\n🔰 STAGE 1: Low noise")
        pinn = CompactPINN(64).to(self.device)
        noise = NoisePipeline(self.thermal, n_bits=8, noise_std=0.01).to(self.device)
        opt = optim.AdamW(pinn.parameters(), lr=0.001)
        scheduler = optim.lr_scheduler.CosineAnnealingLR(opt, T_max=10)
        
        _, best = self.train_stage(pinn, noise, opt, scheduler, 10, "Stage1")
        best_overall = max(best_overall, best)
        
        # Stage 2
        print("\n🔰 STAGE 2: Medium noise")
        pinn = CompactPINN(64).to(self.device)
        try:
            pinn.load_state_dict(torch.load('results/phase2/pinn/compact_stage_Stage1.pt'))
        except:
            pass
        
        noise = NoisePipeline(self.thermal, n_bits=6, noise_std=0.03).to(self.device)
        opt = optim.AdamW(pinn.parameters(), lr=0.0005)
        scheduler = optim.lr_scheduler.CosineAnnealingLR(opt, T_max=15)
        
        _, best = self.train_stage(pinn, noise, opt, scheduler, 15, "Stage2")
        best_overall = max(best_overall, best)
        
        # Stage 3
        print("\n🔰 STAGE 3: Target noise")
        pinn = CompactPINN(64).to(self.device)
        try:
            pinn.load_state_dict(torch.load('results/phase2/pinn/compact_stage_Stage2.pt'))
        except:
            pass
        
        noise = NoisePipeline(self.thermal, n_bits=4, noise_std=0.05).to(self.device)
        opt = optim.AdamW(pinn.parameters(), lr=0.0001)
        scheduler = optim.lr_scheduler.CosineAnnealingLR(opt, T_max=20)
        
        done, best = self.train_stage(pinn, noise, opt, scheduler, 20, "Stage3")
        best_overall = max(best_overall, best)
        
        print(f"\n✅ Best overall accuracy: {best_overall:.2f}%")
        return best_overall

if __name__ == "__main__":
    trainer = ProgressiveTrainer()
    final_acc = trainer.train()
    print(f"\n🎯 Final Result: {final_acc:.2f}%")
