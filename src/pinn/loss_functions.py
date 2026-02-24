"""
Physics-Informed Loss Functions
L_total = L_data + λ * L_physics
"""

import torch
import torch.nn as nn
import numpy as np

class PhysicsInformedLoss(nn.Module):
    """
    Composite loss with data fidelity and physics constraints
    """
    def __init__(self, lambda_physics=0.1, grid_size=8):
        super().__init__()
        self.lambda_physics = lambda_physics
        self.grid_size = grid_size
        self.mse = nn.MSELoss()
        
    def compute_laplacian(self, temperature_field):
        """
        Compute ∇²T using finite differences
        temperature_field: (batch, grid_size, grid_size)
        """
        laplacian = torch.zeros_like(temperature_field)
        
        # Interior points (2nd order central difference)
        laplacian[:, 1:-1, 1:-1] = (
            temperature_field[:, 1:-1, 2:] + 
            temperature_field[:, 1:-1, :-2] +
            temperature_field[:, 2:, 1:-1] + 
            temperature_field[:, :-2, 1:-1] -
            4 * temperature_field[:, 1:-1, 1:-1]
        )
        
        return laplacian
    
    def compute_physics_loss(self, compensated_phases, batch_size):
        """
        Compute PDE residual: ||∇²T + Q/κ||²
        """
        # Reshape phases to temperature field (8×8 grid from 64 modes)
        temperature = compensated_phases.view(batch_size, 8, 8)
        
        # Compute Laplacian
        laplacian = self.compute_laplacian(temperature)
        
        # Heat source Q (heaters at grid points)
        Q = torch.ones_like(temperature) * 0.1
        
        # Thermal conductivity κ
        kappa = 1.0
        
        # PDE residual
        residual = laplacian + Q / kappa
        
        return torch.mean(residual**2)
    
    def forward(self, pred_intensity, target_intensity, compensated_phases):
        """
        Args:
            pred_intensity: from optical mesh with compensated phases
            target_intensity: from optical mesh with ideal phases
            compensated_phases: phases after PINN compensation
        """
        batch_size = pred_intensity.size(0)
        
        # Data loss
        L_data = self.mse(pred_intensity, target_intensity)
        
        # Physics loss
        L_physics = self.compute_physics_loss(compensated_phases, batch_size)
        
        # Total loss
        L_total = L_data + self.lambda_physics * L_physics
        
        return L_total, L_data, L_physics

class ERLoss(nn.Module):
    """
    Direct extinction ratio optimization
    """
    def forward(self, intensity):
        max_val = torch.max(intensity, dim=1)[0]
        min_val = torch.min(intensity, dim=1)[0] + 1e-10
        er = 10 * torch.log10(max_val / min_val)
        return -torch.mean(er)  # Negative because we want to maximize ER
