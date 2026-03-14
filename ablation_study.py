"""
Ablation Study - Compare different PINN configurations
"""

import torch
import numpy as np
import matplotlib.pyplot as plt
import csv
from src.architectures.clements_mesh import ClementsMesh
from src.physics.thermal_crosstalk import ThermalCrosstalk
from src.physics.noise_models import NoisePipeline

def compute_er(model, mesh, noise, phases, device):
    """Compute extinction ratio for given model"""
    with torch.no_grad():
        if model is not None:
            compensated = model(phases)
            noisy = noise(compensated)
        else:
            noisy = noise(phases)
        
        int_actual = torch.abs(mesh(noisy.to(torch.complex64)))**2
        max_val = torch.max(int_actual, dim=1)[0]
        min_val = torch.min(int_actual, dim=1)[0] + 1e-10
        er = 10 * torch.log10(max_val / min_val)
        return er.mean().item()

def main():
    device = 'cuda'
    print("="*60)
    print("ABLATION STUDY")
    print("="*60)
    
    # Initialize
    mesh = ClementsMesh(64).to(device)
    thermal = ThermalCrosstalk(64).to(device)
    noise = NoisePipeline(thermal, n_bits=4, noise_std=0.05).to(device)
    
    # Load trained PINN
    from train_pinn_final_v3 import ProperPINN
    pinn = ProperPINN(64).to(device)
    pinn.load_state_dict(torch.load('results/phase2/pinn/best_v3.pt'))
    pinn.eval()
    
    # Create dummy models for ablation
    class NoPINN:
        pass
    no_pinn = None
    
    class RandomPINN(nn.Module):
        def __init__(self):
            super().__init__()
            self.net = nn.Sequential(
                nn.Linear(64, 128),
                nn.ReLU(),
                nn.Linear(128, 64)
            )
            self.scale = 3.14159
        def forward(self, x):
            return self.net(x/self.scale) * self.scale
    
    random_pinn = RandomPINN().to(device)
    
    # Test phases
    test_phases = torch.rand(1000, 64).to(device) * 2 * np.pi
    
    # Evaluate each configuration
    results = {
        'No PINN (Raw Noise)': compute_er(None, mesh, noise, test_phases, device),
        'Random PINN': compute_er(random_pinn, mesh, noise, test_phases, device),
        'Trained PINN (Full)': compute_er(pinn, mesh, noise, test_phases, device),
        'Ideal (No Noise)': torch.mean(10 * torch.log10(
            torch.max(torch.abs(mesh(test_phases.to(torch.complex64)))**2, dim=1)[0] / 
            (torch.min(torch.abs(mesh(test_phases.to(torch.complex64)))**2, dim=1)[0] + 1e-10)
        )).item()
    }
    
    # Save results
    with open('results/phase2/pinn/Ph2_Ablation_Comparison.csv', 'w') as f:
        writer = csv.writer(f)
        writer.writerow(['configuration', 'extinction_ratio_db'])
        for config, er in results.items():
            writer.writerow([config, er])
    
    print("\n📊 Ablation Results:")
    print("-" * 40)
    for config, er in results.items():
        print(f"{config:25s}: {er:.2f} dB")
    
    # Plot
    plt.figure(figsize=(10, 6))
    configs = list(results.keys())
    ers = list(results.values())
    colors = ['red', 'orange', 'green', 'blue']
    
    bars = plt.bar(configs, ers, color=colors, alpha=0.7)
    plt.axhline(y=60, color='black', linestyle='--', linewidth=2, label='Target (60 dB)')
    plt.ylabel('Extinction Ratio (dB)')
    plt.title('Ablation Study: PINN Necessity')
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
