"""
Fixed Extinction Ratio Measurement
"""

import torch
import torch.nn as nn
import numpy as np
from src.architectures.clements_mesh import ClementsMesh
from src.physics.thermal_crosstalk import ThermalCrosstalk
from src.physics.noise_models import NoisePipeline

class PINN64(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(64, 256),
            nn.ReLU(),
            nn.Linear(256, 512),
            nn.ReLU(),
            nn.Linear(512, 256),
            nn.ReLU(),
            nn.Linear(256, 64)
        )
        self.scale = nn.Parameter(torch.tensor(3.14159))
    
    def forward(self, x):
        return self.net(x/self.scale - 1) * self.scale + self.scale

class ImprovedPINN(nn.Module):
    def __init__(self):
        super().__init__()
        self.enc1 = nn.Linear(64, 512)
        self.enc2 = nn.Linear(512, 1024)
        self.res1 = nn.Linear(1024, 1024)
        self.res2 = nn.Linear(1024, 1024)
        self.res3 = nn.Linear(1024, 1024)
        self.dec1 = nn.Linear(1024, 512)
        self.dec2 = nn.Linear(512, 256)
        self.dec3 = nn.Linear(256, 64)
        self.act = nn.ReLU()
        self.scale = nn.Parameter(torch.tensor(3.14159))
    
    def forward(self, x):
        x = x / self.scale - 1
        x = self.act(self.enc1(x))
        x = self.act(self.enc2(x))
        residual = x
        x = self.act(self.res1(x)) + residual
        residual = x
        x = self.act(self.res2(x)) + residual
        residual = x
        x = self.act(self.res3(x)) + residual
        x = self.act(self.dec1(x))
        x = self.act(self.dec2(x))
        x = self.dec3(x)
        return (x + 1) * self.scale

def compute_er(mesh, phases, noise_pipeline=None, pinn=None):
    """Compute extinction ratio"""
    with torch.no_grad():
        if pinn is not None:
            phases = pinn(phases)
        if noise_pipeline is not None:
            phases = noise_pipeline(phases)
        
        intensity = torch.abs(mesh(phases.to(torch.complex64)))**2
        max_val = torch.max(intensity, dim=1)[0]
        min_val = torch.min(intensity, dim=1)[0] + 1e-10
        er = 10 * torch.log10(max_val / min_val)
        return er.mean().item()

def main():
    device = 'cuda'
    print("="*60)
    print("EXTINCTION RATIO MEASUREMENT - FIXED")
    print("="*60)
    
    # Initialize
    mesh = ClementsMesh(64).to(device)
    thermal = ThermalCrosstalk(64).to(device)
    noise = NoisePipeline(thermal, n_bits=4, noise_std=0.05).to(device)
    
    # Load PINNs
    pinn_basic = PINN64().to(device)
    pinn_basic.load_state_dict(torch.load('results/phase2/pinn/pinn_64_new.pt'))
    pinn_basic.eval()
    print("✅ Basic PINN loaded")
    
    pinn_improved = ImprovedPINN().to(device)
    pinn_improved.load_state_dict(torch.load('results/phase2/pinn/pinn_improved.pt'))
    pinn_improved.eval()
    print("✅ Improved PINN loaded")
    
    # Test phases
    n_samples = 500
    test_phases = torch.rand(n_samples, 64).to(device) * 2 * np.pi
    
    # Measure
    er_ideal = compute_er(mesh, test_phases)
    er_noisy = compute_er(mesh, test_phases, noise)
    er_basic = compute_er(mesh, test_phases, noise, pinn_basic)
    er_improved = compute_er(mesh, test_phases, noise, pinn_improved)
    
    print(f"\n📊 Extinction Ratio Results:")
    print(f"  Ideal (no noise) : {er_ideal:.2f} dB")
    print(f"  Noise only       : {er_noisy:.2f} dB")
    print(f"  Basic PINN       : {er_basic:.2f} dB")
    print(f"  Improved PINN    : {er_improved:.2f} dB")
    print(f"  Improvement (Basic)   : {er_basic - er_noisy:.2f} dB")
    print(f"  Improvement (Improved): {er_improved - er_noisy:.2f} dB")
    
    # Save results
    with open('results/phase2/pinn/Ph2_Extinction_Ratio_Results.txt', 'w') as f:
        f.write(f"Ideal: {er_ideal:.2f} dB\n")
        f.write(f"Noise only: {er_noisy:.2f} dB\n")
        f.write(f"Basic PINN: {er_basic:.2f} dB\n")
        f.write(f"Improved PINN: {er_improved:.2f} dB\n")
    
    print("\n✅ Results saved")

if __name__ == "__main__":
    main()
