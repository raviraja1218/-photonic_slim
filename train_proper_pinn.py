"""
Training script for ProperPINN
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
import numpy as np
import matplotlib.pyplot as plt
from tqdm import tqdm
import time
import os
from datetime import datetime

from src.architectures.clements_mesh import ClementsMesh
from src.physics.thermal_crosstalk import ThermalCrosstalk
from src.physics.noise_models import NoisePipeline
from src.pinn.proper_pinn import ProperPINN

def create_datasets(n_train=10000, n_val=2000, n_modes=64):
    """Create training and validation datasets"""
    train_phases = torch.rand(n_train, n_modes) * 2 * np.pi
    val_phases = torch.rand(n_val, n_modes) * 2 * np.pi
    return train_phases, val_phases

def compute_extinction_ratio(intensity):
    """Compute extinction ratio from intensity"""
    max_val = torch.max(intensity, dim=1)[0]
    min_val = torch.min(intensity, dim=1)[0] + 1e-10
    return 10 * torch.log10(max_val / min_val)

def train_epoch(model, mesh, noise_pipeline, loader, optimizer, device):
    """Single training epoch"""
    model.train()
    total_loss = 0
    all_er_comp = []
    
    for batch in tqdm(loader, desc="Training", leave=False):
        phases = batch[0].to(device)
        
        # With PINN compensation
        compensated = model(phases)
        noisy_comp = noise_pipeline(compensated)
        int_comp = torch.abs(mesh(noisy_comp.to(torch.complex64)))**2
        er_comp = compute_extinction_ratio(int_comp)
        
        # Ideal (no noise) for reference
        int_ideal = torch.abs(mesh(phases.to(torch.complex64)))**2
        
        # Loss: maximize extinction ratio
        loss = -torch.mean(er_comp) + 0.1 * torch.mean((int_comp - int_ideal)**2)
        
        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        
        total_loss += loss.item()
        all_er_comp.extend(er_comp.detach().cpu().numpy())
    
    return total_loss / len(loader), np.mean(all_er_comp)

def validate(model, mesh, noise_pipeline, loader, device):
    """Validation loop"""
    model.eval()
    all_er_noisy = []
    all_er_comp = []
    all_er_ideal = []
    
    with torch.no_grad():
        for batch in loader:
            phases = batch[0].to(device)
            
            # Ideal
            int_ideal = torch.abs(mesh(phases.to(torch.complex64)))**2
            er_ideal = compute_extinction_ratio(int_ideal)
            
            # Noisy (no compensation)
            noisy_only = noise_pipeline(phases)
            int_noisy = torch.abs(mesh(noisy_only.to(torch.complex64)))**2
            er_noisy = compute_extinction_ratio(int_noisy)
            
            # Compensated
            compensated = model(phases)
            noisy_comp = noise_pipeline(compensated)
            int_comp = torch.abs(mesh(noisy_comp.to(torch.complex64)))**2
            er_comp = compute_extinction_ratio(int_comp)
            
            all_er_ideal.extend(er_ideal.cpu().numpy())
            all_er_noisy.extend(er_noisy.cpu().numpy())
            all_er_comp.extend(er_comp.cpu().numpy())
    
    return (np.mean(all_er_ideal), 
            np.mean(all_er_noisy), 
            np.mean(all_er_comp))

def main():
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    n_modes = 64
    batch_size = 128
    n_epochs = 100
    
    print("="*60)
    print("PROPER PINN TRAINING (82K parameters)")
    print("="*60)
    
    # Initialize components
    print("\nInitializing components...")
    mesh = ClementsMesh(n_modes, trainable=False).to(device)
    thermal = ThermalCrosstalk(n_modes=n_modes, decay_length=5.0).to(device)
    noise_pipeline = NoisePipeline(thermal, n_bits=4, noise_std=0.05).to(device)
    model = ProperPINN(n_modes=n_modes).to(device)
    
    # Create datasets
    print("\nCreating datasets...")
    train_phases, val_phases = create_datasets(n_train=10000, n_val=2000)
    train_loader = DataLoader(TensorDataset(train_phases), batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(TensorDataset(val_phases), batch_size=batch_size, shuffle=False)
    
    # Training setup
    optimizer = optim.Adam(model.parameters(), lr=0.001)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=n_epochs)
    
    print("\nStarting training...")
    print("-" * 60)
    
    best_er = 0
    start_time = time.time()
    
    for epoch in range(n_epochs):
        # Train
        train_loss, train_er = train_epoch(model, mesh, noise_pipeline, train_loader, optimizer, device)
        
        # Validate every 10 epochs
        if (epoch + 1) % 10 == 0:
            val_ideal, val_noisy, val_comp = validate(model, mesh, noise_pipeline, val_loader, device)
            
            elapsed = time.time() - start_time
            print(f"\nEpoch {epoch+1}/{n_epochs}")
            print(f"  Train Loss: {train_loss:.4f}")
            print(f"  Train ER: {train_er:.2f} dB")
            print(f"  Val ER - Ideal: {val_ideal:.2f} dB, Noisy: {val_noisy:.2f} dB, Comp: {val_comp:.2f} dB")
            print(f"  Improvement: {val_comp - val_noisy:.2f} dB")
            print(f"  Time: {elapsed/60:.1f} minutes")
            
            # Save best model
            if val_comp > best_er:
                best_er = val_comp
                torch.save(model.state_dict(), f"results/phase2/pinn/proper_best_model.pt")
                print(f"  ✅ New best model! ER: {best_er:.2f} dB")
        
        scheduler.step()
    
    print(f"\n✅ Training completed in {(time.time()-start_time)/60:.1f} minutes")
    print(f"Best validation ER: {best_er:.2f} dB")

if __name__ == "__main__":
    main()
