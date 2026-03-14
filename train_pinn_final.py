"""
FINAL PINN TRAINING - Direct ER optimization with proper architecture
Target: 60 dB extinction ratio
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
import numpy as np
from tqdm import tqdm
import time
import os
from datetime import datetime

from src.architectures.clements_mesh import ClementsMesh
from src.physics.thermal_crosstalk import ThermalCrosstalk
from src.physics.noise_models import NoisePipeline

# ============================================
# CORRECT ARCHITECTURE - Deep enough to learn inversion
# ============================================
class FinalPINN(nn.Module):
    """Deep PINN designed specifically for crosstalk inversion"""
    def __init__(self, n_modes=64):
        super().__init__()
        
        # Encoder - compress to latent space
        self.encoder = nn.Sequential(
            nn.Linear(n_modes, 256),
            nn.ReLU(),
            nn.Linear(256, 512),
            nn.ReLU(),
            nn.Linear(512, 1024),
            nn.ReLU(),
        )
        
        # Residual blocks - learn the inversion
        self.res1 = nn.Linear(1024, 1024)
        self.res2 = nn.Linear(1024, 1024)
        self.res3 = nn.Linear(1024, 1024)
        self.res4 = nn.Linear(1024, 1024)
        self.act = nn.ReLU()
        
        # Decoder - expand back to phase space
        self.decoder = nn.Sequential(
            nn.Linear(1024, 512),
            nn.ReLU(),
            nn.Linear(512, 256),
            nn.ReLU(),
            nn.Linear(256, n_modes)
        )
        
        # Learnable scaling
        self.scale = nn.Parameter(torch.tensor(3.14159))
        self.shift = nn.Parameter(torch.tensor(0.0))
        
        # Initialize weights properly
        self._init_weights()
        
        params = sum(p.numel() for p in self.parameters())
        print(f"✅ FinalPINN created: {params:,} parameters")
    
    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                nn.init.zeros_(m.bias)
    
    def forward(self, x):
        # Normalize input
        x_norm = x / self.scale - 1
        
        # Encode
        encoded = self.encoder(x_norm)
        
        # Residual blocks with skip connections
        r1 = self.act(self.res1(encoded) + encoded)
        r2 = self.act(self.res2(r1) + r1)
        r3 = self.act(self.res3(r2) + r2)
        r4 = self.act(self.res4(r3) + r3)
        
        # Decode
        decoded = self.decoder(r4)
        
        # Scale output to [0, 2π]
        return (decoded + 1) * self.scale + self.shift

# ============================================
# CUSTOM LOSS - Directly optimize extinction ratio
# ============================================
class ERLoss(nn.Module):
    """Loss function that directly maximizes extinction ratio"""
    def forward(self, pred_intensity, target_intensity):
        # Compute extinction ratio for each sample
        max_vals = torch.max(pred_intensity, dim=1)[0]
        min_vals = torch.min(pred_intensity, dim=1)[0] + 1e-10
        er = 10 * torch.log10(max_vals / min_vals)
        
        # We want to maximize ER, so minimize negative ER
        er_loss = -torch.mean(er)
        
        # Add MSE to maintain phase matching
        mse_loss = nn.MSELoss()(pred_intensity, target_intensity)
        
        # Combined loss - weight ER heavily
        return er_loss + 0.01 * mse_loss

# ============================================
# TRAINING LOOP
# ============================================
def train_epoch(model, mesh, noise, loader, optimizer, criterion, device):
    model.train()
    total_loss = 0
    total_er = 0
    
    pbar = tqdm(loader, desc="Training")
    for batch in pbar:
        desired = batch[0].to(device)
        
        # Forward pass
        pre = model(desired)
        actual = noise(pre)
        
        # Get intensities
        int_actual = torch.abs(mesh(actual.to(torch.complex64)))**2
        int_desired = torch.abs(mesh(desired.to(torch.complex64)))**2
        
        # Compute loss
        loss = criterion(int_actual, int_desired)
        
        # Compute current ER for monitoring
        max_val = torch.max(int_actual, dim=1)[0]
        min_val = torch.min(int_actual, dim=1)[0] + 1e-10
        er = torch.mean(10 * torch.log10(max_val / min_val))
        
        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        
        total_loss += loss.item()
        total_er += er.item()
        
        pbar.set_postfix({'loss': f'{loss.item():.2f}', 'er': f'{er.item():.1f}dB'})
    
    return total_loss / len(loader), total_er / len(loader)

def validate(model, mesh, noise, loader, device):
    model.eval()
    ers = []
    
    with torch.no_grad():
        for batch in tqdm(loader, desc="Validating"):
            desired = batch[0].to(device)
            pre = model(desired)
            actual = noise(pre)
            int_actual = torch.abs(mesh(actual.to(torch.complex64)))**2
            
            max_val = torch.max(int_actual, dim=1)[0]
            min_val = torch.min(int_actual, dim=1)[0] + 1e-10
            er = 10 * torch.log10(max_val / min_val)
            ers.extend(er.cpu().numpy())
    
    return np.mean(ers)

def main():
    device = 'cuda'
    print("="*60)
    print("FINAL PINN TRAINING - TARGET: 60 dB ER")
    print("="*60)
    
    # Create run directory
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_dir = f"results/phase2/pinn/final_run_{timestamp}"
    os.makedirs(run_dir, exist_ok=True)
    
    # Initialize components
    print("\nInitializing components...")
    mesh = ClementsMesh(64, trainable=False).to(device)
    thermal = ThermalCrosstalk(64, decay_length=5.0).to(device)
    noise = NoisePipeline(thermal, n_bits=4, noise_std=0.05).to(device)
    model = FinalPINN(64).to(device)
    
    # Create datasets - LARGE dataset for good generalization
    print("\nCreating datasets...")
    n_train = 50000
    n_val = 10000
    train_phases = torch.rand(n_train, 64).to(device) * 2 * np.pi
    val_phases = torch.rand(n_val, 64).to(device) * 2 * np.pi
    
    train_loader = DataLoader(TensorDataset(train_phases), batch_size=256, shuffle=True)
    val_loader = DataLoader(TensorDataset(val_phases), batch_size=256)
    
    # Training setup
    criterion = ERLoss()
    optimizer = optim.Adam(model.parameters(), lr=0.001)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=1000)
    
    print("\nStarting training...")
    print("-" * 60)
    
    best_er = 0
    start_time = time.time()
    
    for epoch in range(1000):
        # Train
        train_loss, train_er = train_epoch(model, mesh, noise, train_loader, optimizer, criterion, device)
        
        # Validate every 50 epochs
        if (epoch + 1) % 50 == 0:
            val_er = validate(model, mesh, noise, val_loader, device)
            
            elapsed = time.time() - start_time
            
            print(f"\nEpoch {epoch+1}/1000")
            print(f"  Train Loss: {train_loss:.4f}")
            print(f"  Train ER: {train_er:.2f} dB")
            print(f"  Val ER: {val_er:.2f} dB")
            print(f"  Time: {elapsed/60:.1f} minutes")
            
            # Save if best
            if val_er > best_er:
                best_er = val_er
                torch.save(model.state_dict(), f"{run_dir}/best_model.pt")
                print(f"  ✅ New best model! ER: {best_er:.2f} dB")
            
            print("-" * 40)
            
            # Check if we hit target
            if val_er >= 60:
                print(f"\n🎉 TARGET ACHIEVED! ER = {val_er:.2f} dB")
                break
        
        scheduler.step()
    
    print(f"\n✅ Training completed in {(time.time()-start_time)/60:.1f} minutes")
    print(f"Best validation ER: {best_er:.2f} dB")
    
    # Final evaluation
    if best_er >= 60:
        print("\n🎉🎉🎉 SUCCESS! 60 dB TARGET ACHIEVED! 🎉🎉🎉")
    else:
        print(f"\n⚠️ Final ER: {best_er:.2f} dB (Target: 60 dB)")

if __name__ == "__main__":
    main()
