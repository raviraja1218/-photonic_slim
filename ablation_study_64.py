"""
Ablation Study for 64-mode system
Compares: No PINN, PINN w/o physics, Full PINN
"""

import torch
import torch.nn as nn
import numpy as np
import matplotlib.pyplot as plt
import csv
from src.architectures.clements_mesh import ClementsMesh
from src.physics.thermal_crosstalk import ThermalCrosstalk
from src.physics.noise_models import NoisePipeline

class PINN64(nn.Module):
    def __init__(self, n_modes=64):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(n_modes, 256),
            nn.ReLU(),
            nn.Linear(256, 512),
            nn.ReLU(),
            nn.Linear(512, 256),
            nn.ReLU(),
            nn.Linear(256, n_modes)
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
        
        inten = torch.abs(mesh(phases.to(torch.complex64)))**2
        max_val = torch.max(inten, dim=1)[0]
        min_val = torch.min(inten, dim=1)[0] + 1e-10
        er = 10 * torch.log10(max_val / min_val)
        return er.mean().item()

def main():
    device = 'cuda'
    print("="*60)
    print("ABLATION STUDY - 64 MODES")
    print("="*60)
    
    # Initialize
    mesh = ClementsMesh(64).to(device)
    thermal = ThermalCrosstalk(64).to(device)
    noise = NoisePipeline(thermal, n_bits=4, noise_std=0.05).to(device)
    
    # Load trained PINN if available
    pinn = None
    try:
        pinn = PINN64(64).to(device)
        pinn.load_state_dict(torch.load('results/phase2/pinn/pinn_64.pt'))
        pinn.eval()
        print("✅ Loaded trained PINN")
    except:
        print("⚠️ No trained PINN found - using random weights")
        pinn = PINN64(64).to(device)
    
    # Test phases
    test_phases = torch.rand(500, 64).to(device) * 2 * np.pi
    
    # Evaluate configurations
    results = {}
    
    # 1. Ideal (no noise)
    er_ideal = compute_er(mesh, test_phases)
    results['Ideal (No Noise)'] = er_ideal
    
    # 2. Noise only
    er_noise = compute_er(mesh, test_phases, noise)
    results['Noise Only'] = er_noise
    
    # 3. PINN without physics (just MSE training)
    if pinn is not None:
        er_pinn = compute_er(mesh, test_phases, noise, pinn)
        results['PINN (MSE only)'] = er_pinn
    
    # Print results
    print("\n📊 Extinction Ratio Results (dB):")
    print("-" * 40)
    for config, er in results.items():
        print(f"{config:25s}: {er:.2f} dB")
    
    # Save results
    with open('results/phase2/pinn/Ph2_Ablation_Comparison.csv', 'w') as f:
        writer = csv.writer(f)
        writer.writerow(['configuration', 'extinction_ratio_db'])
        for config, er in results.items():
            writer.writerow([config, er])
    
    # Create figure
    plt.figure(figsize=(10, 6))
    configs = list(results.keys())
    ers = list(results.values())
    colors = ['green', 'red', 'blue', 'orange'][:len(configs)]
    
    bars = plt.bar(configs, ers, color=colors, alpha=0.7)
    plt.axhline(y=60, color='black', linestyle='--', linewidth=2, label='Target (60 dB)')
    plt.ylabel('Extinction Ratio (dB)')
    plt.title('Ablation Study: PINN Necessity for 64-mode System')
    plt.xticks(rotation=45, ha='right')
    plt.legend()
    plt.grid(True, alpha=0.3, axis='y')
    
    # Add value labels
    for bar, er in zip(bars, ers):
        height = bar.get_height()
        plt.text(bar.get_x() + bar.get_width()/2., height + 1,
                f'{er:.1f}dB', ha='center', va='bottom')
    
    plt.tight_layout()
    plt.savefig('figures/phase2/Ph2_Ablation_Figure.png', dpi=300)
    plt.savefig('figures/phase2/Ph2_Ablation_Figure.pdf')
    print("\n✅ Saved: figures/phase2/Ph2_Ablation_Figure.png")
    print("✅ Saved: results/phase2/pinn/Ph2_Ablation_Comparison.csv")

if __name__ == "__main__":
    main()
