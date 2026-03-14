"""
Measure extinction ratio for 64-mode PINN
"""

import torch
import numpy as np
import matplotlib.pyplot as plt
from src.architectures.clements_mesh import ClementsMesh
from src.physics.thermal_crosstalk import ThermalCrosstalk
from src.physics.noise_models import NoisePipeline

# PINN architecture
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
    print("EXTINCTION RATIO MEASUREMENT")
    print("="*60)
    
    # Initialize
    mesh = ClementsMesh(64).to(device)
    thermal = ThermalCrosstalk(64).to(device)
    noise = NoisePipeline(thermal, n_bits=4, noise_std=0.05).to(device)
    
    # Load PINN
    pinn = PINN64().to(device)
    pinn.load_state_dict(torch.load('results/phase2/pinn/pinn_64_new.pt'))
    pinn.eval()
    print("✅ PINN loaded")
    
    # Test phases
    n_samples = 500
    test_phases = torch.rand(n_samples, 64).to(device) * 2 * np.pi
    
    # Measure
    er_ideal = compute_er(mesh, test_phases)
    er_noisy = compute_er(mesh, test_phases, noise)
    er_pinn = compute_er(mesh, test_phases, noise, pinn)
    
    print(f"\n📊 Extinction Ratio Results:")
    print(f"  Ideal (no noise): {er_ideal:.2f} dB")
    print(f"  Noise only      : {er_noisy:.2f} dB")
    print(f"  With PINN       : {er_pinn:.2f} dB")
    print(f"  Improvement     : {er_pinn - er_noisy:.2f} dB")
    print(f"  Target >60dB    : {'✅' if er_pinn > 60 else '❌'}")

if __name__ == "__main__":
    main()
