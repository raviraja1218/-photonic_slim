"""
Physics-informed loss with direct ER optimization
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

class TargetLoss(nn.Module):
    """Loss function designed to hit 60dB ER and 95% accuracy"""
    def __init__(self, lambda_physics=0.01, lambda_er=1.0):
        super().__init__()
        self.lambda_physics = lambda_physics
        self.lambda_er = lambda_er
        self.mse = nn.MSELoss()
    
    def compute_er_loss(self, pred_intensity):
        """Directly optimize extinction ratio"""
        # Compute ER for each sample
        max_vals = torch.max(pred_intensity, dim=1)[0]
        min_vals = torch.min(pred_intensity, dim=1)[0] + 1e-10
        er = 10 * torch.log10(max_vals / min_vals)
        
        # We want to maximize ER, so minimize negative ER
        return -torch.mean(er)
    
    def compute_physics_loss(self, compensated_phases):
        """PDE residual for heat equation"""
        batch_size = compensated_phases.size(0)
        
        # Reshape to 8x8 temperature grid
        temp = compensated_phases.view(batch_size, 8, 8)
        
        # Compute Laplacian (finite differences)
        laplacian = torch.zeros_like(temp)
        laplacian[:, 1:-1, 1:-1] = (
            temp[:, 1:-1, 2:] + temp[:, 1:-1, :-2] +
            temp[:, 2:, 1:-1] + temp[:, :-2, 1:-1] -
            4 * temp[:, 1:-1, 1:-1]
        )
        
        # Heat source Q (heaters at grid points)
        Q = torch.ones_like(temp) * 0.1
        kappa = 1.0
        
        # PDE residual
        residual = laplacian + Q / kappa
        return torch.mean(residual**2)
    
    def forward(self, pred_intensity, target_intensity, compensated_phases):
        # Data fidelity (MSE)
        L_data = self.mse(pred_intensity, target_intensity)
        
        # Extinction ratio optimization
        L_er = self.compute_er_loss(pred_intensity)
        
        # Physics constraint
        L_physics = self.compute_physics_loss(compensated_phases)
        
        # Combined loss - weighted for ER optimization
        L_total = L_data + self.lambda_er * L_er + self.lambda_physics * L_physics
        
        return L_total, L_data, L_er, L_physics
