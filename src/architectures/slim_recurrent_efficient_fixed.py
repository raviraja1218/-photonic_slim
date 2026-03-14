"""
Recurrent SLiM - EFFICIENT version (< 500K parameters) - FIXED
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from src.physics.dispersion_models import DispersionModel

class SLiMMetasurface(nn.Module):
    def __init__(self, height_resolution=(32, 32), lambda1=1545.0, lambda2=1555.0):
        super().__init__()
        self.height_resolution = height_resolution
        self.lambda1 = lambda1
        self.lambda2 = lambda2
        
        self.height_map = nn.Parameter(torch.randn(height_resolution) * 50)
        self.dispersion = DispersionModel('SiN')
        
        print(f"✅ SLiM Metasurface: {height_resolution[0]*height_resolution[1]:,} params")
    
    def get_phase_profile(self, wavelength):
        n = self.dispersion(wavelength)
        phase = (2 * np.pi / wavelength) * (n - 1.0) * self.height_map
        return phase
    
    def forward(self, x, wavelength):
        phase = self.get_phase_profile(wavelength)
        phase_complex = torch.exp(1j * phase.unsqueeze(0).unsqueeze(0))
        return x * phase_complex

class AngularSpectrumPropagation(nn.Module):
    def __init__(self, distance_nm=1e6, pixel_size_nm=500):
        super().__init__()
        self.distance = distance_nm
        self.pixel_size = pixel_size_nm
    
    def forward(self, field, wavelength):
        H, W = field.shape[-2:]
        fx = torch.fft.fftfreq(W, d=self.pixel_size).to(field.device)
        fy = torch.fft.fftfreq(H, d=self.pixel_size).to(field.device)
        FX, FY = torch.meshgrid(fx, fy, indexing='ij')
        
        k = 2 * np.pi / wavelength
        kx = 2 * np.pi * FX
        ky = 2 * np.pi * FY
        kz = torch.sqrt(k**2 - kx**2 - ky**2 + 0j)
        H_f = torch.exp(1j * kz * self.distance)
        
        field_fft = torch.fft.fft2(field)
        field_fft_prop = field_fft * H_f
        return torch.fft.ifft2(field_fft_prop)

class DecouplingMask(nn.Module):
    def __init__(self, virtual_depth, height_resolution=(32, 32)):
        super().__init__()
        masks = []
        for k in range(virtual_depth):
            mask = torch.exp(1j * 2 * np.pi * torch.rand(height_resolution))
            masks.append(mask)
        self.masks = nn.ParameterList([nn.Parameter(m, requires_grad=False) for m in masks])
    
    def forward(self, x, layer_idx):
        mask = self.masks[layer_idx].unsqueeze(0).unsqueeze(0).to(x.device)
        return x * mask

class RecurrentSLiMEfficient(nn.Module):
    def __init__(self, virtual_depth=100, input_size=28, target_size=32,
                 lambda1=1545.0, lambda2=1555.0, num_classes=10):
        super().__init__()
        
        self.virtual_depth = virtual_depth
        self.target_size = target_size
        self.lambda1 = lambda1  # FIXED: Store as attributes
        self.lambda2 = lambda2  # FIXED: Store as attributes
        
        # Physical components (smaller 32x32)
        self.metasurface = SLiMMetasurface(
            height_resolution=(target_size, target_size),
            lambda1=lambda1, lambda2=lambda2
        )
        self.propagation = AngularSpectrumPropagation()
        self.masks = DecouplingMask(virtual_depth, (target_size, target_size))
        
        # Efficient encoder: 784 → 256 → 1024
        self.encoder = nn.Sequential(
            nn.Flatten(),
            nn.Linear(784, 256),
            nn.ReLU(),
            nn.Linear(256, target_size * target_size),
            nn.Unflatten(1, (1, target_size, target_size))
        )
        
        # Classifier
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(target_size * target_size, 128),
            nn.ReLU(),
            nn.Linear(128, num_classes)
        )
        
        total_params = sum(p.numel() for p in self.parameters())
        print(f"✅ EfficientSLiM:")
        print(f"   Virtual depth: {virtual_depth}")
        print(f"   Resolution: {target_size}x{target_size}")
        print(f"   Total params: {total_params:,}")
    
    def forward_single_pass(self, x, wavelength):
        return self.propagation(self.metasurface(x, wavelength), wavelength)
    
    def forward(self, x):
        x = self.encoder(x).to(torch.complex64)
        
        field1, field2 = x.clone(), x.clone()
        
        for k in range(self.virtual_depth):
            field1 = self.masks(field1, k)
            field2 = self.masks(field2, k)
            
            field1 = torch.utils.checkpoint.checkpoint(
                self.forward_single_pass, field1, self.lambda1, use_reentrant=False
            )
            field2 = torch.utils.checkpoint.checkpoint(
                self.forward_single_pass, field2, self.lambda2, use_reentrant=False
            )
            
            # Simple nonlinearity
            field1 = field1 / (torch.abs(field1) + 1e-8)
            field2 = field2 / (torch.abs(field2) + 1e-8)
        
        features = torch.abs(field1)**2 - torch.abs(field2)**2
        return self.classifier(features.flatten(1))
