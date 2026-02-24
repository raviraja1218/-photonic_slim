"""
Noise models for hardware imperfections
- Quantization (4-bit DAC)
- Phase noise (Gaussian jitter)
"""

import torch
import torch.nn as nn
import numpy as np

class Quantization(nn.Module):
    """
    4-bit quantization with Straight-Through Estimator
    """
    def __init__(self, n_bits=4, phase_range=2*np.pi):
        super().__init__()
        self.n_bits = n_bits
        self.n_levels = 2**n_bits
        self.phase_range = phase_range
        
        # Create quantization levels
        self.levels = torch.linspace(0, phase_range, self.n_levels)
        
    def forward(self, phases):
        """
        Quantize phases to n_bits resolution
        Uses Straight-Through Estimator for gradients
        """
        # Quantize (discrete in forward)
        phases_quant = self.quantize(phases)
        
        # Straight-through estimator: use quantized in forward, continuous in backward
        return phases + (phases_quant - phases).detach()
    
    def quantize(self, phases):
        """Find nearest quantization level"""
        # Expand levels for broadcasting
        levels = self.levels.to(phases.device)
        
        # Find nearest level
        distances = torch.abs(phases.unsqueeze(-1) - levels.unsqueeze(0).unsqueeze(0))
        indices = torch.argmin(distances, dim=-1)
        
        return levels[indices]
    
    def get_levels(self):
        return self.levels.cpu().numpy()

class PhaseNoise(nn.Module):
    """
    Additive Gaussian phase noise
    """
    def __init__(self, std_dev=0.05):
        super().__init__()
        self.std_dev = std_dev
    
    def forward(self, phases):
        noise = torch.randn_like(phases) * self.std_dev
        return phases + noise

class NoisePipeline(nn.Module):
    """
    Complete noise pipeline: crosstalk -> quantization -> phase noise
    """
    def __init__(self, thermal_model, n_bits=4, noise_std=0.05):
        super().__init__()
        self.thermal = thermal_model
        self.quant = Quantization(n_bits=n_bits)
        self.noise = PhaseNoise(std_dev=noise_std)
    
    def forward(self, phases):
        # Apply thermal crosstalk
        phases_thermal = self.thermal(phases)
        
        # Quantize
        phases_quant = self.quant(phases_thermal)
        
        # Add phase noise
        phases_noisy = self.noise(phases_quant)
        
        return phases_noisy
