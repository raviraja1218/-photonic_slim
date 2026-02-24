"""
Material Dispersion Models
Sellmeier equations for Silicon Nitride and Lithium Niobate
"""

import numpy as np
import torch

def refractive_index_sin(wavelength_nm):
    """
    Silicon Nitride (Si3N4) refractive index via Sellmeier equation
    wavelength in nanometers
    """
    λ = wavelength_nm / 1000.0  # Convert to micrometers
    
    # Sellmeier coefficients for Si3N4
    B1, C1 = 3.0249, 0.1353**2
    B2, C2 = 40314, 1239.8**2
    
    n2 = 1 + (B1 * λ**2) / (λ**2 - C1) + (B2 * λ**2) / (λ**2 - C2)
    return np.sqrt(n2)

def refractive_index_ln(wavelength_nm):
    """
    Lithium Niobate (LiNbO3) refractive index via Sellmeier equation
    wavelength in nanometers
    """
    λ = wavelength_nm / 1000.0  # Convert to micrometers
    
    # Sellmeier coefficients for LiNbO3
    B1, C1 = 2.9804, 0.0201**2
    B2, C2 = 0.5981, 0.0666**2
    B3, C3 = 8.9543, 416.08**2
    
    n2 = 1 + (B1 * λ**2) / (λ**2 - C1) + (B2 * λ**2) / (λ**2 - C2) + (B3 * λ**2) / (λ**2 - C3)
    return np.sqrt(n2)

class DispersionModel(torch.nn.Module):
    """Differentiable dispersion model for PyTorch"""
    def __init__(self, material='SiN'):
        super().__init__()
        self.material = material
        self.n_air = 1.0
        
    def forward(self, wavelength_nm):
        """Return refractive index at given wavelength"""
        if isinstance(wavelength_nm, torch.Tensor):
            wavelength_np = wavelength_nm.detach().cpu().numpy()
        else:
            wavelength_np = wavelength_nm
            
        if self.material == 'SiN':
            n = refractive_index_sin(wavelength_np)
        elif self.material == 'LiNbO3':
            n = refractive_index_ln(wavelength_np)
        else:
            raise ValueError(f"Unknown material: {self.material}")
            
        return torch.tensor(n, dtype=torch.float32)

def generate_dispersion_curve(material='SiN', λ_min=400, λ_max=2000, n_points=500):
    """Generate dispersion curve for visualization"""
    wavelengths = np.linspace(λ_min, λ_max, n_points)
    if material == 'SiN':
        n_vals = [refractive_index_sin(λ) for λ in wavelengths]
    else:
        n_vals = [refractive_index_ln(λ) for λ in wavelengths]
    return wavelengths, n_vals
