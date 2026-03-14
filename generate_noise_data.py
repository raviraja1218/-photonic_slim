"""
Generate noise model data and visualizations
"""

import torch
import numpy as np
import matplotlib.pyplot as plt
from src.physics.thermal_crosstalk import ThermalCrosstalk
from src.physics.noise_models import Quantization, PhaseNoise, NoisePipeline

# Create models
thermal = ThermalCrosstalk(n_modes=64, decay_length=5.0)
quant = Quantization(n_bits=4)
noise = PhaseNoise(std_dev=0.05)
pipeline = NoisePipeline(thermal, n_bits=4, noise_std=0.05)

# Test phases
test_phases = torch.linspace(0, 2*np.pi, 1000)

# Quantization levels
levels = quant.get_levels()
np.savetxt('results/phase2/noise/Ph2_Quantization_Levels.csv', 
           levels, delimiter=',', header='quantization_levels')
print("✅ Saved: results/phase2/noise/Ph2_Quantization_Levels.csv")

# Phase noise distribution
noise_samples = noise(torch.zeros(10000)) * 0  # just noise
noise_np = noise_samples.numpy()
np.save('results/phase2/noise/Ph2_Noise_Samples.npy', noise_np)

# Plot quantization
plt.figure(figsize=(10, 5))
plt.subplot(1, 2, 1)
quantized = quant(test_phases.unsqueeze(0).unsqueeze(0)).squeeze()
plt.plot(test_phases.numpy(), test_phases.numpy(), 'b--', alpha=0.5, label='Ideal')
plt.plot(test_phases.numpy(), quantized.numpy(), 'r.', markersize=2, label='Quantized')
plt.xlabel('Input Phase (rad)')
plt.ylabel('Output Phase (rad)')
plt.title(f'4-bit Quantization ({quant.n_levels} levels)')
plt.legend()
plt.grid(True, alpha=0.3)

# Plot phase noise
plt.subplot(1, 2, 2)
plt.hist(noise_np, bins=50, edgecolor='black', alpha=0.7)
plt.xlabel('Phase Error (rad)')
plt.ylabel('Count')
plt.title(f'Gaussian Phase Noise (σ={noise.std_dev})')
plt.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('figures/phase2/Ph2_Noise_Models.png', dpi=300)
plt.savefig('figures/phase2/Ph2_Noise_Models.pdf')
print("✅ Saved: figures/phase2/Ph2_Noise_Models.png")

# Test pipeline on sample phases
sample_phases = torch.rand(1, 64) * 2*np.pi
noisy_phases = pipeline(sample_phases)

# Save test data
np.save('results/phase2/noise/Ph2_Noise_Impact_Test.npy', 
        noisy_phases.detach().numpy())
print("✅ Saved: results/phase2/noise/Ph2_Noise_Impact_Test.npy")

print("\n📊 Noise Model Stats:")
print(f"   Quantization levels: {len(levels)}")
print(f"   Phase noise std dev: {noise.std_dev} rad")
print(f"   Max quantization error: {np.max(np.abs(levels[1:] - levels[:-1])):.4f} rad")
