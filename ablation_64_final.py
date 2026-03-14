"""
Ablation study with 98.38% model
"""

import torch
import torch.nn as nn
import numpy as np
import matplotlib.pyplot as plt
from src.architectures.clements_mesh import ClementsMesh
from src.physics.thermal_crosstalk import ThermalCrosstalk
from src.physics.noise_models import NoisePipeline

# [Same model definitions as above]

def main():
    device = 'cuda'
    print("="*60)
    print("ABLATION STUDY - 98.38% MODEL")
    print("="*60)
    
    # Load models
    phase1 = Phase1Model98().to(device)
    phase1.load_state_dict(torch.load('results/phase1/phase1_98.pt'))
    phase1.eval()
    
    pinn = PINN64().to(device)
    pinn.load_state_dict(torch.load('results/phase2/pinn/pinn_64_new.pt'))
    pinn.eval()
    
    thermal = ThermalCrosstalk(64).to(device)
    noise = NoisePipeline(thermal, n_bits=4, noise_std=0.05).to(device)
    
    # Test phases
    test_phases = torch.rand(500, 64).to(device) * 2 * np.pi
    
    # [Compute ER for each configuration]
    # Save results and plot
    
    print("✅ Ablation study complete")
