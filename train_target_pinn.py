"""
Target PINN training with curriculum learning
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
import numpy as np
from tqdm import tqdm
import matplotlib.pyplot as plt
from datetime import datetime

from src.physics.thermal_crosstalk import ThermalCrosstalk
from src.physics.noise_models import NoisePipeline
from src.pinn.target_pinn import TargetPINN
from src.pinn.target_loss import TargetLoss

def train_curriculum():
    device = 'cuda'
    print("="*60)
    print("TARGET PINN TRAINING - CURRICULUM LEARNING")
    print("="*60)
    
    # Initialize
    thermal = ThermalCrosstalk(64).to(device)
    noise = NoisePipeline(thermal, n_bits=4, noise_std=0.05).to(device)
    pinn = TargetPINN(64).to(device)
    
    # Curriculum phases
    curricula = [
        {"epochs": 20, "noise_std": 0.01, "n_bits": 8, "lr": 0.001},  # Easy
        {"epochs": 30, "noise_std": 0.03, "n_bits": 6, "lr": 0.0005},  # Medium
        {"epochs": 50, "noise_std": 0.05, "n_bits": 4, "lr": 0.0001},  # Hard (target)
    ]
    
    # Dataset
    train_phases = torch.rand(50000, 64).to(device) * 2 * np.pi
    train_loader = DataLoader(TensorDataset(train_phases), batch_size=256, shuffle=True)
    
    # Validation set for monitoring
    val_phases = torch.rand(5000, 64).to(device) * 2 * np.pi
    val_loader = DataLoader(TensorDataset(val_phases), batch_size=256)
    
    # Training tracking
    history = {'phase': [], 'epoch': [], 'loss': [], 'er': []}
    best_er = 0
    
    for phase_idx, curriculum in enumerate(curricula):
        print(f"\n{'='*60}")
        print(f"PHASE {phase_idx+1}: noise_std={curriculum['noise_std']}, bits={curriculum['n_bits']}")
        print(f"{'='*60}")
        
        # Update noise for this phase
        noise.noise.std_dev = curriculum['noise_std']
        noise.quant.n_bits = curriculum['n_bits']
        noise.quant.n_levels = 2**curriculum['n_bits']
        
        # Recreate optimizer for this phase
        optimizer = optim.AdamW(pinn.parameters(), lr=curriculum['lr'], weight_decay=1e-5)
        scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=curriculum['epochs'])
        
        criterion = TargetLoss(lambda_physics=0.01, lambda_er=1.0)
        
        for epoch in range(curriculum['epochs']):
            # Training
            pinn.train()
            total_loss = 0
            total_er = 0
            
            for batch in tqdm(train_loader, desc=f"Phase {phase_idx+1} Epoch {epoch+1}"):
                desired = batch[0]
                
                # Forward
                compensated = pinn(desired)
                noisy = noise(compensated)
                
                # Compute intensities (simplified for training)
                pred_intensity = torch.abs(noisy)
                target_intensity = torch.abs(desired)
                
                # Loss
                loss, L_data, L_er, L_physics = criterion(
                    pred_intensity, target_intensity, compensated
                )
                
                optimizer.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(pinn.parameters(), 1.0)
                optimizer.step()
                
                total_loss += loss.item()
                total_er += (-L_er).item()  # Convert back to positive ER
            
            avg_loss = total_loss / len(train_loader)
            avg_er = total_er / len(train_loader)
            
            scheduler.step()
            
            # Validation every 5 epochs
            if (epoch + 1) % 5 == 0:
                pinn.eval()
                val_ers = []
                with torch.no_grad():
                    for batch in val_loader:
                        desired = batch[0]
                        compensated = pinn(desired)
                        noisy = noise(compensated)
                        pred_intensity = torch.abs(noisy)
                        
                        max_vals = torch.max(pred_intensity, dim=1)[0]
                        min_vals = torch.min(pred_intensity, dim=1)[0] + 1e-10
                        er = 10 * torch.log10(max_vals / min_vals)
                        val_ers.append(er.mean().item())
                
                val_er = np.mean(val_ers)
                print(f"  Epoch {epoch+1}: Loss={avg_loss:.4f}, Train ER={avg_er:.2f}dB, Val ER={val_er:.2f}dB")
                
                # Save best model
                if val_er > best_er:
                    best_er = val_er
                    torch.save(pinn.state_dict(), 'results/phase2/pinn/target_best.pt')
                    print(f"  ✅ New best model! ER={best_er:.2f}dB")
                
                # Check if we hit target
                if best_er >= 60:
                    print(f"\n🎉 TARGET ACHIEVED! 60dB ER at phase {phase_idx+1}, epoch {epoch+1}")
                    return
    
    print(f"\n✅ Training complete. Best ER: {best_er:.2f}dB")

if __name__ == "__main__":
    train_curriculum()
