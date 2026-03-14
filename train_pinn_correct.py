"""
Correct PINN training: learns to invert crosstalk+noise
Loss = MSE( actual_phases, desired_phases )
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
import numpy as np
from tqdm import tqdm
import time
import os

from src.physics.thermal_crosstalk import ThermalCrosstalk
from src.physics.noise_models import NoisePipeline
from src.pinn.proper_pinn import ProperPINN

def main():
    device = 'cuda'
    print("="*60)
    print("CORRECT PINN TRAINING - PHASE MATCHING")
    print("="*60)
    
    # Initialize components
    print("\nInitializing components...")
    thermal = ThermalCrosstalk(64).to(device)
    noise_pipeline = NoisePipeline(thermal, n_bits=4, noise_std=0.05).to(device)
    pinn = ProperPINN(64).to(device)
    
    # Create dataset: random desired phases
    print("\nCreating dataset...")
    n_train = 20000
    n_val = 5000
    train_phases = torch.rand(n_train, 64).to(device) * 2 * np.pi
    val_phases = torch.rand(n_val, 64).to(device) * 2 * np.pi
    
    train_loader = DataLoader(TensorDataset(train_phases), batch_size=128, shuffle=True)
    val_loader = DataLoader(TensorDataset(val_phases), batch_size=128, shuffle=False)
    
    # Optimizer
    optimizer = optim.Adam(pinn.parameters(), lr=0.001)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=100)
    mse = nn.MSELoss()
    
    print("\nStarting training...")
    print("-" * 60)
    
    best_val_loss = float('inf')
    start_time = time.time()
    
    for epoch in range(100):
        # Training
        pinn.train()
        train_loss = 0
        pbar = tqdm(train_loader, desc=f"Epoch {epoch+1:3d}")
        for batch in pbar:
            desired = batch[0]
            
            # Forward: PINN predicts pre-distorted phases
            pre = pinn(desired)
            # Apply noise pipeline to get actual phases
            actual = noise_pipeline(pre)
            
            loss = mse(actual, desired)
            
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(pinn.parameters(), 1.0)
            optimizer.step()
            
            train_loss += loss.item()
            pbar.set_postfix({'loss': f'{loss.item():.6f}'})
        
        avg_train_loss = train_loss / len(train_loader)
        
        # Validation
        pinn.eval()
        val_loss = 0
        with torch.no_grad():
            for batch in val_loader:
                desired = batch[0]
                pre = pinn(desired)
                actual = noise_pipeline(pre)
                loss = mse(actual, desired)
                val_loss += loss.item()
        avg_val_loss = val_loss / len(val_loader)
        
        scheduler.step()
        
        # Save best model
        if avg_val_loss < best_val_loss:
            best_val_loss = avg_val_loss
            torch.save(pinn.state_dict(), 'results/phase2/pinn/correct_best.pt')
        
        if (epoch + 1) % 10 == 0:
            elapsed = time.time() - start_time
            print(f"\nEpoch {epoch+1}: Train Loss = {avg_train_loss:.6f}, Val Loss = {avg_val_loss:.6f}, Best Val = {best_val_loss:.6f}, Time = {elapsed/60:.1f} min")
    
    print(f"\n✅ Training completed in {(time.time()-start_time)/60:.1f} minutes")
    print(f"Best validation loss: {best_val_loss:.6f}")
    
    # Final evaluation with extinction ratio (using mesh)
    print("\nEvaluating extinction ratio with best model...")
    from src.architectures.clements_mesh import ClementsMesh
    mesh = ClementsMesh(64, trainable=False).to(device)
    
    pinn.load_state_dict(torch.load('results/phase2/pinn/correct_best.pt'))
    pinn.eval()
    
    # Generate test phases
    test_phases = torch.rand(1000, 64).to(device) * 2 * np.pi
    
    # Without compensation
    with torch.no_grad():
        noisy_only = noise_pipeline(test_phases)
        int_noisy = torch.abs(mesh(noisy_only.to(torch.complex64)))**2
        max_noisy = torch.max(int_noisy, dim=1)[0]
        min_noisy = torch.min(int_noisy, dim=1)[0] + 1e-10
        er_noisy = 10 * torch.log10(max_noisy / min_noisy)
        
        # With compensation
        pre = pinn(test_phases)
        noisy_comp = noise_pipeline(pre)
        int_comp = torch.abs(mesh(noisy_comp.to(torch.complex64)))**2
        max_comp = torch.max(int_comp, dim=1)[0]
        min_comp = torch.min(int_comp, dim=1)[0] + 1e-10
        er_comp = 10 * torch.log10(max_comp / min_comp)
        
        print(f"Mean ER without PINN: {er_noisy.mean().item():.2f} dB")
        print(f"Mean ER with PINN:    {er_comp.mean().item():.2f} dB")
        print(f"Improvement:          {er_comp.mean().item() - er_noisy.mean().item():.2f} dB")

if __name__ == "__main__":
    main()
