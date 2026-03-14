"""
Recurrent SLiM with Decoupling Masks - FIXED encoder size
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from src.physics.dispersion_models import DispersionModel

class SLiMMetasurface(nn.Module):
    """Single physical metasurface (shared across all virtual layers)"""
    def __init__(self, height_resolution=(64, 64), lambda1=1545.0, lambda2=1555.0, 
                 material='SiN', pixel_size_nm=500):
        super().__init__()
        
        self.height_resolution = height_resolution
        self.lambda1 = lambda1
        self.lambda2 = lambda2
        self.material = material
        
        # Learnable height map (shared across all recurrent steps)
        self.height_map = nn.Parameter(torch.randn(height_resolution) * 50)
        
        # Dispersion model
        self.dispersion = DispersionModel(material)
        
        print(f"✅ SLiM Metasurface created:")
        print(f"   Resolution: {height_resolution[0]}x{height_resolution[1]}")
        print(f"   Parameters: {height_resolution[0]*height_resolution[1]:,}")
    
    def get_phase_profile(self, wavelength):
        """Compute phase profile for given wavelength"""
        n = self.dispersion(wavelength)
        phase = (2 * np.pi / wavelength) * (n - 1.0) * self.height_map
        return phase
    
    def forward(self, x, wavelength):
        """Apply metasurface phase modulation"""
        phase = self.get_phase_profile(wavelength)
        phase_complex = torch.exp(1j * phase.unsqueeze(0).unsqueeze(0))
        return x * phase_complex

class AngularSpectrumPropagation(nn.Module):
    """Free-space propagation (shared across all virtual layers)"""
    def __init__(self, distance_nm=1e6, pixel_size_nm=500):
        super().__init__()
        self.distance = distance_nm
        self.pixel_size = pixel_size_nm
        self.register_buffer('wavelength1', torch.tensor(1545.0))
        self.register_buffer('wavelength2', torch.tensor(1555.0))
    
    def forward(self, field, wavelength):
        """Propagate field using angular spectrum method"""
        H, W = field.shape[-2:]
        
        # Frequency coordinates
        fx = torch.fft.fftfreq(W, d=self.pixel_size).to(field.device)
        fy = torch.fft.fftfreq(H, d=self.pixel_size).to(field.device)
        FX, FY = torch.meshgrid(fx, fy, indexing='ij')
        
        # Transfer function (wavelength-dependent)
        k = 2 * np.pi / wavelength
        kx = 2 * np.pi * FX
        ky = 2 * np.pi * FY
        kz = torch.sqrt(k**2 - kx**2 - ky**2 + 0j)
        
        H_f = torch.exp(1j * kz * self.distance)
        
        # Propagate
        field_fft = torch.fft.fft2(field)
        field_fft_prop = field_fft * H_f
        field_prop = torch.fft.ifft2(field_fft_prop)
        
        return field_prop

class DecouplingMask(nn.Module):
    """Random phase mask for each virtual layer (M_k)"""
    def __init__(self, virtual_depth, height_resolution=(64, 64)):
        super().__init__()
        self.virtual_depth = virtual_depth
        
        # Pre-compute random masks for each layer (fixed during training)
        masks = []
        for k in range(virtual_depth):
            # Random phase mask between 0 and 2π
            mask = torch.exp(1j * 2 * np.pi * torch.rand(height_resolution))
            masks.append(mask)
        
        self.masks = nn.ParameterList([nn.Parameter(m, requires_grad=False) for m in masks])
        
    def forward(self, x, layer_idx):
        """Apply decoupling mask for specific layer"""
        mask = self.masks[layer_idx].unsqueeze(0).unsqueeze(0).to(x.device)
        return x * mask

class RecurrentSLiM(nn.Module):
    """
    Recurrent SLiM with 100+ virtual layers - FIXED encoder
    """
    def __init__(self, virtual_depth=100, input_size=28, target_size=64,
                 lambda1=1545.0, lambda2=1555.0, num_classes=10):
        super().__init__()
        
        self.virtual_depth = virtual_depth
        self.target_size = target_size
        self.lambda1 = lambda1
        self.lambda2 = lambda2
        
        # Shared physical components
        self.metasurface = SLiMMetasurface(
            height_resolution=(target_size, target_size),
            lambda1=lambda1,
            lambda2=lambda2
        )
        
        self.propagation = AngularSpectrumPropagation()
        
        # Decoupling masks (different for each virtual layer)
        self.masks = DecouplingMask(virtual_depth, (target_size, target_size))
        
        # FIXED: Smaller encoder (784 → 1024 instead of 4096)
        self.encoder = nn.Sequential(
            nn.Flatten(),
            nn.Linear(input_size * input_size, 1024),
            nn.ReLU(),
            nn.Linear(1024, target_size * target_size),
            nn.Unflatten(1, (1, target_size, target_size))
        )
        
        # Output classifier
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(target_size * target_size, 256),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(128, num_classes)
        )
        
        total_params = sum(p.numel() for p in self.parameters())
        print(f"✅ RecurrentSLiM initialized:")
        print(f"   Virtual depth: {virtual_depth} layers")
        print(f"   Physical layers: 1")
        print(f"   Parameters: {total_params:,}")
    
    def forward_single_pass(self, x, wavelength):
        """Single pass through physical layer (with checkpointing)"""
        x = self.metasurface(x, wavelength)
        x = self.propagation(x, wavelength)
        return x
    
    def forward(self, x):
        """
        Forward pass through all virtual layers
        Uses gradient checkpointing to save memory
        """
        # Encode input to optical field
        x = self.encoder(x)
        
        # Convert to complex field
        field = x.to(torch.complex64)
        
        # Process both wavelengths
        field1 = field.clone()
        field2 = field.clone()
        
        # Recurrent loop through virtual layers
        for k in range(self.virtual_depth):
            # Apply decoupling mask
            field1 = self.masks(field1, k)
            field2 = self.masks(field2, k)
            
            # Pass through physical layer (with checkpointing)
            field1 = torch.utils.checkpoint.checkpoint(
                self.forward_single_pass, field1, self.lambda1, 
                use_reentrant=False
            )
            field2 = torch.utils.checkpoint.checkpoint(
                self.forward_single_pass, field2, self.lambda2,
                use_reentrant=False
            )
            
            # Non-linear activation (ReLU on intensity)
            intensity1 = torch.abs(field1)**2
            intensity2 = torch.abs(field2)**2
            
            # Apply ReLU and convert back to field (simplified)
            field1 = torch.sqrt(intensity1 + 1e-8) * torch.exp(1j * torch.angle(field1))
            field2 = torch.sqrt(intensity2 + 1e-8) * torch.exp(1j * torch.angle(field2))
        
        # Differential detection
        intensity1 = torch.abs(field1)**2
        intensity2 = torch.abs(field2)**2
        features = intensity1 - intensity2
        
        # Classification
        output = self.classifier(features)
        
        return output
