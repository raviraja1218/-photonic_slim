"""
Proper PINN training with visible progress bars
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
import numpy as np
from tqdm import tqdm
import time
from src.architectures.clements_mesh import ClementsMesh
from src.physics.thermal_crosstalk import ThermalCrosstalk
from src.physics.noise_models import NoisePipeline
from src.pinn.proper_pinn import ProperPINN

def train_epoch(model, mesh, noise_pipeline, loader, optimizer, device, epoch):
    model.train()
    total_loss = 0
    pbar = tqdm(loader, desc=f"Epoch {epoch+1}")
    
    for batch in pbar:
        phases = batch[0].to(device)
        
        # Forward pass
        compensated = model(phases)
        noisy_comp = noise_pipeline(compensated)
        int_comp = torch.abs(mesh(noisy_comp.to(torch.complex64)))**2
        int_ideal = torch.abs(mesh(phases.to(torch.complex64)))**2
        
        # Extinction ratio
        max_val = torch.max(int_comp, dim=1)[0]
        min_val = torch.min(int_comp, dim=1)[0] + 1e-10
        er = 10 * torch.log10(max_val / min_val)
        
        # Loss
        mse_loss = nn.MSELoss()(int_comp, int_ideal)
        er_loss = -torch.mean(er)
        l2_reg = sum(p.pow(2).sum() for p in model.parameters()) * 0.0001
        loss = er_loss + 0.5 * mse_loss + l2_reg
        
        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        
        total_loss += loss.item()
        pbar.set_postfix({'loss': f'{loss.item():.2f}', 'er': f'{torch.mean(er):.1f}dB'})
    
    return total_loss / len(loader)

def validate(model, mesh, noise_pipeline, loader, device):
    model.eval()
    ers_comp = []
    
    with torch.no_grad():
        for batch in tqdm(loader, desc="Validating"):
            phases = batch[0].to(device)
            compensated = model(phases)
            noisy_comp = noise_pipeline(compensated)
            int_comp = torch.abs(mesh(noisy_comp.to(torch.complex64)))**2
            
            max_val = torch.max(int_comp, dim=1)[0]
            min_val = torch.min(int_comp, dim=1)[0] + 1e-10
            er = 10 * torch.log10(max_val / min_val)
            ers_comp.extend(er.cpu().numpy())
    
    return np.mean(ers_comp)

def main():
    device = 'cuda'
    print("="*60)
    print("PROPER PINN V3 - WITH PROGRESS BARS")
    print("="*60)
    
    # Initialize
    print("\nInitializing components...")
    mesh = ClementsMesh(64, trainable=False).to(device)
    thermal = ThermalCrosstalk(64).to(device)
    noise = NoisePipeline(thermal, n_bits=4, noise_std=0.05).to(device)
    model = ProperPINN(64).to(device)
    
    # Data
    print("\nCreating datasets...")
    train_phases = torch.rand(8000, 64).to(device) * 2 * np.pi
    val_phases = torch.rand(2000, 64).to(device) * 2 * np.pi
    train_loader = DataLoader(TensorDataset(train_phases), batch_size=64, shuffle=True)
    val_loader = DataLoader(TensorDataset(val_phases), batch_size=64)
    
    # Optimizer
    optimizer = optim.Adam(model.parameters(), lr=0.001, weight_decay=1e-4)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='max', patience=5)
    
    print("\nStarting training...")
    print("-" * 60)
    
    best_er = 0
    start_time = time.time()
    
    for epoch in range(50):
        # Train
        loss = train_epoch(model, mesh, noise, train_loader, optimizer, device, epoch)
        
        # Validate every 5 epochs
        if (epoch + 1) % 5 == 0:
            val_er = validate(model, mesh, noise, val_loader, device)
            
            if val_er > best_er:
                best_er = val_er
                torch.save(model.state_dict(), 'results/phase2/pinn/proper_best_v3.pt')
                print(f"\n✅ New best model! ER: {best_er:.2f} dB")
            
            elapsed = time.time() - start_time
            print(f"\nEpoch {epoch+1}: Loss={loss:.2f}, Val ER={val_er:.2f} dB, Best={best_er:.2f} dB, Time={elapsed/60:.1f}min")
            print("-" * 40)
        
        scheduler.step(val_er if 'val_er' in locals() else 0)
    
    print(f"\n✅ Training completed in {(time.time()-start_time)/60:.1f} minutes")
    print(f"Best validation ER: {best_er:.2f} dB")

if __name__ == "__main__":
    main()
