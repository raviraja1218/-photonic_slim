"""
Proper PINN training with momentum and cyclic LR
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

def train_epoch(model, mesh, noise, loader, optimizer, device, epoch):
    model.train()
    total_loss = 0
    ers = []
    pbar = tqdm(loader, desc=f"Epoch {epoch+1}")
    
    for batch in pbar:
        phases = batch[0].to(device)
        
        # Forward
        comp = model(phases)
        noisy = noise(comp)
        int_comp = torch.abs(mesh(noisy.to(torch.complex64)))**2
        int_ideal = torch.abs(mesh(phases.to(torch.complex64)))**2
        
        # ER
        max_val = torch.max(int_comp, dim=1)[0]
        min_val = torch.min(int_comp, dim=1)[0] + 1e-10
        er = 10 * torch.log10(max_val / min_val)
        ers.append(torch.mean(er).item())
        
        # Loss - focus on ER directly
        loss = -torch.mean(er) + 0.1 * nn.MSELoss()(int_comp, int_ideal)
        
        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        
        total_loss += loss.item()
        pbar.set_postfix({'loss': f'{loss.item():.2f}', 'er': f'{np.mean(ers[-10:]):.1f}dB'})
    
    return total_loss / len(loader), np.mean(ers)

def validate(model, mesh, noise, loader, device):
    model.eval()
    ers = []
    with torch.no_grad():
        for batch in tqdm(loader, desc="Validating"):
            phases = batch[0].to(device)
            comp = model(phases)
            noisy = noise(comp)
            int_comp = torch.abs(mesh(noisy.to(torch.complex64)))**2
            
            max_val = torch.max(int_comp, dim=1)[0]
            min_val = torch.min(int_comp, dim=1)[0] + 1e-10
            er = 10 * torch.log10(max_val / min_val)
            ers.extend(er.cpu().numpy())
    return np.mean(ers)

def main():
    device = 'cuda'
    print("="*60)
    print("PROPER PINN V4 - WITH CYCLIC LR")
    print("="*60)
    
    # Initialize
    mesh = ClementsMesh(64, trainable=False).to(device)
    thermal = ThermalCrosstalk(64).to(device)
    noise = NoisePipeline(thermal, n_bits=4, noise_std=0.05).to(device)
    model = ProperPINN(64).to(device)
    
    # Data
    train_phases = torch.rand(8000, 64).to(device) * 2 * np.pi
    val_phases = torch.rand(2000, 64).to(device) * 2 * np.pi
    train_loader = DataLoader(TensorDataset(train_phases), batch_size=64, shuffle=True)
    val_loader = DataLoader(TensorDataset(val_phases), batch_size=64)
    
    # Optimizer with higher momentum
    optimizer = optim.SGD(model.parameters(), lr=0.01, momentum=0.9, weight_decay=1e-4)
    
    # Cyclic LR to escape plateau
    scheduler = optim.lr_scheduler.CyclicLR(optimizer, 
                                           base_lr=0.001, 
                                           max_lr=0.02,
                                           step_size_up=10,
                                           mode='triangular2')
    
    print("\nStarting training with cyclic LR...")
    print("-" * 60)
    
    best_er = 0
    start_time = time.time()
    
    for epoch in range(100):
        # Train
        loss, train_er = train_epoch(model, mesh, noise, train_loader, optimizer, device, epoch)
        
        # Validate
        val_er = validate(model, mesh, noise, val_loader, device)
        
        # Update LR
        scheduler.step()
        current_lr = scheduler.get_last_lr()[0]
        
        if val_er > best_er:
            best_er = val_er
            torch.save(model.state_dict(), 'results/phase2/pinn/proper_best_v4.pt')
            print(f"\n✅ New best! ER: {best_er:.2f} dB")
        
        if (epoch + 1) % 5 == 0:
            elapsed = time.time() - start_time
            print(f"\nEpoch {epoch+1}: Loss={loss:.2f}, Train ER={train_er:.2f}dB, Val ER={val_er:.2f}dB, Best={best_er:.2f}dB, LR={current_lr:.5f}, Time={elapsed/60:.1f}min")
            print("-" * 40)
    
    print(f"\n✅ Training completed in {(time.time()-start_time)/60:.1f} minutes")
    print(f"Best validation ER: {best_er:.2f} dB")

if __name__ == "__main__":
    main()
