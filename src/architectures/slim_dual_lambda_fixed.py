"""
SLiM Dual-Wavelength Metasurface Architecture - FIXED with resizing
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from src.physics.dispersion_models import DispersionModel

class SLiMMetasurface(nn.Module):
    """
    Single-layer metasurface with dual-wavelength modulation
    """
    def __init__(self, height_resolution=(64, 64), lambda1=1545.0, lambda2=1555.0, 
                 material='SiN', pixel_size_nm=500):
        super().__init__()
        
        self.height_resolution = height_resolution
        self.lambda1 = lambda1
        self.lambda2 = lambda2
        self.pixel_size_nm = pixel_size_nm
        self.material = material
        
        # Learnable height map
        self.height_map = nn.Parameter(torch.randn(height_resolution) * 50)
        
        # Dispersion model
        self.dispersion = DispersionModel(material)
        
        print(f"✅ SLiM Metasurface created:")
        print(f"   Resolution: {height_resolution[0]}x{height_resolution[1]}")
        print(f"   λ1: {lambda1} nm, λ2: {lambda2} nm")
        print(f"   Material: {material}")
        print(f"   Parameters: {height_resolution[0]*height_resolution[1]:,}")
    
    def get_phase_profile(self, wavelength):
        """Compute phase profile for given wavelength"""
        n = self.dispersion(wavelength)
        phase = (2 * np.pi / wavelength) * (n - 1.0) * self.height_map
        return phase
    
    def forward(self, x, wavelength=None):
        """Apply metasurface phase modulation"""
        if wavelength is not None:
            phase = self.get_phase_profile(wavelength)
            phase_complex = torch.exp(1j * phase.unsqueeze(0).unsqueeze(0))
            return x * phase_complex
        else:
            phase1 = self.get_phase_profile(self.lambda1)
            phase2 = self.get_phase_profile(self.lambda2)
            
            field1 = x * torch.exp(1j * phase1.unsqueeze(0).unsqueeze(0))
            field2 = x * torch.exp(1j * phase2.unsqueeze(0).unsqueeze(0))
            
            return field1, field2

class AngularSpectrumPropagation(nn.Module):
    """Angular spectrum method for free-space propagation"""
    def __init__(self, distance_nm=1e6, pixel_size_nm=500, wavelength_nm=1550):
        super().__init__()
        self.distance = distance_nm
        self.pixel_size = pixel_size_nm
        self.wavelength = wavelength_nm
        
    def forward(self, field):
        H, W = field.shape[-2:]
        
        # Frequency coordinates
        fx = torch.fft.fftfreq(W, d=self.pixel_size).to(field.device)
        fy = torch.fft.fftfreq(H, d=self.pixel_size).to(field.device)
        FX, FY = torch.meshgrid(fx, fy, indexing='ij')
        
        # Transfer function
        k = 2 * np.pi / self.wavelength
        kx = 2 * np.pi * FX
        ky = 2 * np.pi * FY
        kz = torch.sqrt(k**2 - kx**2 - ky**2 + 0j)
        
        H_f = torch.exp(1j * kz * self.distance)
        
        # Propagate
        field_fft = torch.fft.fft2(field)
        field_fft_prop = field_fft * H_f
        field_prop = torch.fft.ifft2(field_fft_prop)
        
        return field_prop

class DifferentialDetection(nn.Module):
    """Differential detection: S = I_λ1 - I_λ2"""
    def forward(self, field1, field2):
        intensity1 = torch.abs(field1)**2
        intensity2 = torch.abs(field2)**2
        return intensity1 - intensity2

class SLiMNetwork(nn.Module):
    """
    Complete SLiM network with input resizing
    """
    def __init__(self, input_size=28, target_size=64, lambda1=1545.0, lambda2=1555.0,
                 material='SiN', num_classes=10):
        super().__init__()
        
        self.input_size = input_size
        self.target_size = target_size
        
        self.metasurface = SLiMMetasurface(
            height_resolution=(target_size, target_size),
            lambda1=lambda1,
            lambda2=lambda2,
            material=material
        )
        
        self.propagation = AngularSpectrumPropagation()
        self.detection = DifferentialDetection()
        
        # Classifier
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
        
        print(f"✅ Complete SLiM Network initialized")
        print(f"   Input: {input_size}x{input_size} → Resize to {target_size}x{target_size}")
    
    def forward(self, x):
        # Resize input to match metasurface dimensions
        if x.shape[-1] != self.target_size:
            x = F.interpolate(x, size=(self.target_size, self.target_size), 
                             mode='bilinear', align_corners=False)
        
        # Convert to optical field (simple amplitude encoding)
        field = x  # [batch, channels, H, W]
        
        # Apply metasurface for both wavelengths
        field1, field2 = self.metasurface(field)
        
        # Propagate
        field1_prop = self.propagation(field1)
        field2_prop = self.propagation(field2)
        
        # Differential detection
        features = self.detection(field1_prop, field2_prop)
        
        # Classification
        output = self.classifier(features)
        
        return output
