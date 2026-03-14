"""
PINN Training for crosstalk compensation - FULLY FIXED
"""

import torch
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
from src.pinn.digital_twin import PINN_DigitalTwin, PhysicsInformedLoss

def generate_dataset(n_samples=10000, n_modes=64):
    """Generate random target phases"""
    phases = torch.rand(n_samples, n_modes) * 2 * np.pi
    return phases

def compute_intensity(mesh, phases):
    """Compute output intensity from optical mesh"""
    phases_complex = phases.to(torch.complex64)
    output = mesh(phases_complex)
    return torch.abs(output)**2

def train_epoch(pinn, mesh, noise_pipeline, dataloader, optimizer, criterion, device, epoch):
    """Single training epoch with progress bar"""
    pinn.train()
    total_loss = 0
    total_data_loss = 0
    total_physics_loss = 0
    
    # Use tqdm for progress
    pbar = tqdm(dataloader, desc=f"Epoch {epoch}")
    for batch_idx, batch in enumerate(pbar):
        # Handle different batch formats
        if isinstance(batch, (list, tuple)):
            target_phases = batch[0].to(device)
        else:
            target_phases = batch.to(device)
        
        batch_size = target_phases.size(0)
        
        # Forward pass through PINN
        compensated_phases = pinn(target_phases)
        
        # Apply noise (crosstalk, quantization, phase noise)
        noisy_phases = noise_pipeline(compensated_phases)
        
        # Get intensities
        target_intensity = compute_intensity(mesh, target_phases)
        pred_intensity = compute_intensity(mesh, noisy_phases)
        
        # Generate temperature field (simplified - from compensated phases)
        # Reshape to 8x8 grid (64 modes = 8x8)
        temperatures = compensated_phases.view(batch_size, 8, 8)
        
        # Compute loss
        L_total, L_data, L_physics = criterion(
            pred_intensity, target_intensity, temperatures
        )
        
        # Backward pass
        optimizer.zero_grad()
        L_total.backward()
        optimizer.step()
        
        total_loss += L_total.item()
        total_data_loss += L_data.item()
        total_physics_loss += L_physics.item()
        
        # Update progress bar
        pbar.set_postfix({
            'loss': f'{L_total.item():.4f}',
            'data': f'{L_data.item():.4f}',
            'phys': f'{L_physics.item():.4f}'
        })
    
    return (total_loss / len(dataloader), 
            total_data_loss / len(dataloader),
            total_physics_loss / len(dataloader))

def evaluate_extinction_ratio(mesh, pinn, noise_pipeline, device):
    """Compute extinction ratio improvement"""
    with torch.no_grad():
        # Test with aligned phases (all zeros)
        aligned = torch.zeros(1, 64).to(device)
        
        # Without compensation
        noisy = noise_pipeline(aligned)
        I_noisy = compute_intensity(mesh, noisy)
        er_noisy = 10 * torch.log10(torch.max(I_noisy) / (torch.min(I_noisy) + 1e-10))
        
        # With PINN compensation
        compensated = pinn(aligned)
        noisy_comp = noise_pipeline(compensated)
        I_comp = compute_intensity(mesh, noisy_comp)
        er_comp = 10 * torch.log10(torch.max(I_comp) / (torch.min(I_comp) + 1e-10))
        
        return er_noisy.item(), er_comp.item()

def main():
    # Configuration
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    n_modes = 64
    batch_size = 64
    n_epochs = 100
    learning_rate = 0.001
    lambda_physics = 0.1
    
    print("="*60)
    print("PINN TRAINING FOR CROSSTALK COMPENSATION")
    print("="*60)
    print(f"Device: {device}")
    print(f"Epochs: {n_epochs}")
    print(f"Batch size: {batch_size}")
    print(f"Physics weight λ: {lambda_physics}")
    
    # Create run directory
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_dir = f"results/phase2/pinn/run_{timestamp}"
    os.makedirs(run_dir, exist_ok=True)
    
    # Initialize components
    print("\nInitializing components...")
    mesh = ClementsMesh(n_modes, trainable=False).to(device)
    thermal = ThermalCrosstalk(n_modes=n_modes, decay_length=5.0).to(device)
    noise_pipeline = NoisePipeline(thermal, n_bits=4, noise_std=0.05).to(device)
    pinn = PINN_DigitalTwin(n_modes=n_modes).to(device)
    criterion = PhysicsInformedLoss(lambda_physics=lambda_physics).to(device)
    optimizer = optim.Adam(pinn.parameters(), lr=learning_rate)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=n_epochs)
    
    # Generate dataset
    print("\nGenerating dataset...")
    phases = generate_dataset(n_samples=10000)
    dataset = TensorDataset(phases)
    dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=True, num_workers=0)
    print(f"Dataset size: {len(dataset)} samples, {len(dataloader)} batches")
    
    # Training loop
    train_losses = []
    data_losses = []
    physics_losses = []
    er_noisy_list = []
    er_comp_list = []
    
    print("\nStarting training...")
    print("-" * 60)
    start_time = time.time()
    
    for epoch in range(1, n_epochs + 1):
        # Train
        loss, data_loss, physics_loss = train_epoch(
            pinn, mesh, noise_pipeline, dataloader, optimizer, criterion, device, epoch
        )
        
        train_losses.append(loss)
        data_losses.append(data_loss)
        physics_losses.append(physics_loss)
        
        # Evaluate extinction ratio every 10 epochs
        if epoch % 10 == 0:
            er_noisy, er_comp = evaluate_extinction_ratio(mesh, pinn, noise_pipeline, device)
            er_noisy_list.append(er_noisy)
            er_comp_list.append(er_comp)
            
            elapsed = time.time() - start_time
            print(f"\nEpoch {epoch}/{n_epochs}:")
            print(f"  Loss: {loss:.4f} (Data: {data_loss:.4f}, Physics: {physics_loss:.4f})")
            print(f"  Extinction Ratio: Noisy={er_noisy:.2f}dB, Compensated={er_comp:.2f}dB")
            print(f"  Time elapsed: {elapsed/60:.1f} minutes")
            print("-" * 40)
        
        # Scheduler step
        scheduler.step()
    
    print(f"\n✅ Training completed in {(time.time()-start_time)/60:.1f} minutes")
    
    # Save results
    torch.save(pinn.state_dict(), f"{run_dir}/Ph2_Best_PINN_Model.pt")
    print(f"✅ Saved model: {run_dir}/Ph2_Best_PINN_Model.pt")
    
    # Save training curves
    epochs = np.arange(1, n_epochs+1)
    np.savetxt(f"{run_dir}/Ph2_Training_Losses.csv", 
               np.column_stack([epochs, train_losses, data_losses, physics_losses]),
               delimiter=',', header='epoch,total_loss,data_loss,physics_loss', comments='')
    
    np.savetxt(f"{run_dir}/Ph2_Extinction_Ratio_Recovery.csv",
               np.column_stack([range(10, n_epochs+1, 10), er_noisy_list, er_comp_list]),
               delimiter=',', header='epoch,er_noisy_dB,er_compensated_dB', comments='')
    
    print("✅ Saved training data")
    
    # Plot training curves
    plt.figure(figsize=(15, 4))
    
    plt.subplot(1, 3, 1)
    plt.plot(epochs, train_losses, 'b-', linewidth=2)
    plt.xlabel('Epoch')
    plt.ylabel('Total Loss')
    plt.title('Training Loss')
    plt.grid(True, alpha=0.3)
    
    plt.subplot(1, 3, 2)
    plt.plot(epochs, data_losses, 'g-', linewidth=2, label='Data Loss')
    plt.plot(epochs, physics_losses, 'r-', linewidth=2, label='Physics Loss')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.title('Loss Components')
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    plt.subplot(1, 3, 3)
    if er_noisy_list:
        er_epochs = range(10, n_epochs+1, 10)
        plt.plot(er_epochs, er_noisy_list, 'r--', linewidth=2, label='Noisy')
        plt.plot(er_epochs, er_comp_list, 'g-', linewidth=2, label='Compensated')
        plt.xlabel('Epoch')
        plt.ylabel('Extinction Ratio (dB)')
        plt.title('Extinction Ratio Recovery')
        plt.legend()
        plt.grid(True, alpha=0.3)
        plt.axhline(y=60, color='b', linestyle=':', label='Target 60dB')
    
    plt.tight_layout()
    plt.savefig(f"{run_dir}/Ph2_Training_Curves.png", dpi=300)
    plt.savefig(f"figures/phase2/Ph2_Training_Curves.png", dpi=300)
    print("✅ Saved training curves")
    
    # Final stats
    if er_comp_list:
        print("\n📊 Final Results:")
        print(f"   Final extinction ratio: {er_comp_list[-1]:.2f} dB")
        print(f"   Improvement: {er_comp_list[-1] - er_noisy_list[-1]:.2f} dB")
        print(f"   Target >60dB: {'✅ PASS' if er_comp_list[-1] > 60 else '❌ FAIL'}")

if __name__ == "__main__":
    main()
