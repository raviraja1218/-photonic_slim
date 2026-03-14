"""
PINN Digital Twin for crosstalk pre-compensation
"""

import torch
import torch.nn as nn
import numpy as np

class PINN_DigitalTwin(nn.Module):
    """
    Lightweight MLP that learns to compensate thermal crosstalk
    Input: target phases (64-dim)
    Output: compensated voltages (64-dim)
    """
    def __init__(self, n_modes=64, hidden_sizes=[128, 256, 128]):
        super().__init__()
        self.n_modes = n_modes
        
        # Build MLP
        layers = []
        prev_size = n_modes
        
        for hidden in hidden_sizes:
            layers.append(nn.Linear(prev_size, hidden))
            layers.append(nn.ReLU())
            layers.append(nn.Dropout(0.1))  # Light regularization
            prev_size = hidden
        
        layers.append(nn.Linear(prev_size, n_modes))
        layers.append(nn.Tanh())  # Output in [-1, 1]
        
        self.network = nn.Sequential(*layers)
        
        # Scaling factor (output phases in [0, 2π])
        self.register_buffer('scale', torch.tensor(np.pi))
        
        print(f"✅ PINN Digital Twin created")
        print(f"   Input dim: {n_modes}")
        print(f"   Hidden layers: {hidden_sizes}")
        print(f"   Total parameters: {sum(p.numel() for p in self.parameters()):,}")
    
    def forward(self, target_phases):
        """
        target_phases: desired phases in [0, 2π]
        returns: compensated phases to apply
        """
        # Normalize to [-1, 1]
        x = target_phases / self.scale - 1
        
        # Pass through network
        compensation = self.network(x)
        
        # Scale back to [0, 2π]
        compensated = (compensation + 1) * self.scale
        
        return compensated

class PhysicsInformedLoss(nn.Module):
    """
    Composite loss: L_total = L_data + λ·L_physics
    """
    def __init__(self, lambda_physics=0.1, grid_size=16):
        super().__init__()
        self.lambda_physics = lambda_physics
        self.grid_size = grid_size
        self.mse = nn.MSELoss()
        
    def compute_physics_loss(self, temperatures):
        """
        Compute PDE residual: ||∇²T + Q/κ||²
        temperatures: (batch, grid_size, grid_size)
        """
        # Finite difference Laplacian
        laplacian = torch.zeros_like(temperatures)
        
        # Interior points (2nd order central difference)
        laplacian[:, 1:-1, 1:-1] = (
            temperatures[:, 1:-1, 2:] + temperatures[:, 1:-1, :-2] +
            temperatures[:, 2:, 1:-1] + temperatures[:, :-2, 1:-1] -
            4 * temperatures[:, 1:-1, 1:-1]
        )
        
        # Heat source Q (simplified - heaters at grid points)
        Q = torch.ones_like(temperatures) * 0.1
        
        # Thermal conductivity κ
        kappa = 1.0
        
        # PDE residual
        residual = laplacian + Q / kappa
        
        return torch.mean(residual**2)
    
    def forward(self, pred_intensity, target_intensity, temperatures):
        """
        pred_intensity: from optical mesh with compensated phases
        target_intensity: from optical mesh with ideal phases
        temperatures: temperature field (batch, grid_size, grid_size)
        """
        # Data loss
        L_data = self.mse(pred_intensity, target_intensity)
        
        # Physics loss
        L_physics = self.compute_physics_loss(temperatures)
        
        # Total loss
        L_total = L_data + self.lambda_physics * L_physics
        
        return L_total, L_data, L_physics
