"""
SLiM Dual-Wavelength Metasurface Architecture
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from src.physics.dispersion_models import DispersionModel

class SLiMMetasurface(nn.Module):
    """
    Single-layer metasurface with dual-wavelength modulation
    
    Args:
        height_resolution: tuple (H, W) of height map
        lambda1: first wavelength (nm)
        lambda2: second wavelength (nm)
        material: 'SiN' or 'LiNbO3'
        pixel_size_nm: physical pixel size in nanometers
    """
    def __init__(self, height_resolution=(64, 64), lambda1=1545.0, lambda2=1555.0, 
                 material='SiN', pixel_size_nm=500):
        super().__init__()
        
        self.height_resolution = height_resolution
        self.lambda1 = lambda1
        self.lambda2 = lambda2
        self.pixel_size_nm = pixel_size_nm
        self.material = material
        
        # Learnable height map (physical structure)
        self.height_map = nn.Parameter(torch.randn(height_resolution) * 50)  # nm scale
        
        # Dispersion model
        self.dispersion = DispersionModel(material)
        
        # Free space propagation parameters
        self.register_buffer('k1', torch.tensor(2 * np.pi / lambda1))
        self.register_buffer('k2', torch.tensor(2 * np.pi / lambda2))
        
        print(f"✅ SLiM Metasurface created:")
        print(f"   Resolution: {height_resolution[0]}x{height_resolution[1]}")
        print(f"   λ1: {lambda1} nm, λ2: {lambda2} nm")
        print(f"   Material: {material}")
        print(f"   Parameters: {height_resolution[0]*height_resolution[1]:,}")
    
    def get_phase_profile(self, wavelength):
        """
        Compute phase profile for given wavelength
        
        ϕ(λ) = (2π/λ) * (n(λ) - n_air) * H(x,y)
        """
        n = self.dispersion(wavelength)
        phase = (2 * np.pi / wavelength) * (n - 1.0) * self.height_map
        return phase
    
    def forward(self, x, wavelength=None):
        """
        Apply metasurface phase modulation to input field
        
        Args:
            x: input field tensor [batch, channels, H, W]
            wavelength: if None, apply both wavelengths sequentially
        
        Returns:
            If wavelength specified: modulated field
            If None: tuple of (field1, field2) for both wavelengths
        """
        if wavelength is not None:
            # Single wavelength mode
            phase = self.get_phase_profile(wavelength)
            # Apply phase modulation: E_out = E_in * exp(iϕ)
            phase_complex = torch.exp(1j * phase.unsqueeze(0).unsqueeze(0))
            return x * phase_complex
        else:
            # Dual-wavelength mode
            phase1 = self.get_phase_profile(self.lambda1)
            phase2 = self.get_phase_profile(self.lambda2)
            
            field1 = x * torch.exp(1j * phase1.unsqueeze(0).unsqueeze(0))
            field2 = x * torch.exp(1j * phase2.unsqueeze(0).unsqueeze(0))
            
            return field1, field2

class AngularSpectrumPropagation(nn.Module):
    """
    Angular spectrum method for free-space propagation
    """
    def __init__(self, distance_nm=1e6, pixel_size_nm=500, wavelength_nm=1550):
        super().__init__()
        self.distance = distance_nm
        self.pixel_size = pixel_size_nm
        self.wavelength = wavelength_nm
        
    def forward(self, field):
        """Propagate field using angular spectrum method"""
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
    """
    Differential detection: S = I_λ1 - I_λ2
    """
    def forward(self, field1, field2):
        intensity1 = torch.abs(field1)**2
        intensity2 = torch.abs(field2)**2
        return intensity1 - intensity2

class SLiMNetwork(nn.Module):
    """
    Complete SLiM network with dual-wavelength modulation
    """
    def __init__(self, height_resolution=(64, 64), lambda1=1545.0, lambda2=1555.0,
                 material='SiN', num_classes=10):
        super().__init__()
        
        self.metasurface = SLiMMetasurface(
            height_resolution=height_resolution,
            lambda1=lambda1,
            lambda2=lambda2,
            material=material
        )
        
        self.propagation = AngularSpectrumPropagation()
        self.detection = DifferentialDetection()
        
        # Classifier
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(height_resolution[0] * height_resolution[1], 256),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(128, num_classes)
        )
        
        print(f"✅ Complete SLiM Network initialized")
    
    def forward(self, x):
        """
        Forward pass:
        1. Encode input to optical field
        2. Apply metasurface (both wavelengths)
        3. Propagate
        4. Differential detection
        5. Classify
        """
        # Convert input to optical field (simple amplitude encoding)
        field = x.unsqueeze(1).unsqueeze(1)  # [batch, 1, H, W]
        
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
