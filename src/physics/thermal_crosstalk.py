"""
Thermal Crosstalk Model using Thermal Eigenmode Decomposition (TED)
"""

import torch
import torch.nn as nn
import numpy as np

class ThermalCrosstalk(nn.Module):
    """
    Simulates thermal crosstalk between adjacent heaters
    H[i,j] = exp(-|i-j| / L) where L is thermal decay length
    """
    def __init__(self, n_modes=64, decay_length=5.0, device='cpu'):
        super().__init__()
        self.n_modes = n_modes
        self.device = device
        
        # Create thermal coupling matrix H
        H = torch.zeros(n_modes, n_modes, device=device)
        for i in range(n_modes):
            for j in range(n_modes):
                distance = abs(i - j)
                H[i, j] = np.exp(-distance / decay_length)
        
        # Normalize diagonal to 1.0
        diag = torch.diag(H)
        H = H / diag.unsqueeze(1)
        
        self.register_buffer('H', H)
        
        print(f"✅ Thermal coupling matrix created: {n_modes}x{n_modes}")
        print(f"   Max off-diagonal: {H[0,1].item():.4f}")
        print(f"   Decay length: {decay_length}")
    
    def forward(self, phases):
        """
        phases: target phases (batch, n_modes)
        returns: effective phases with crosstalk
        """
        # Power is proportional to phase shift (simplified)
        power = phases / np.pi
        
        # Apply crosstalk
        phases_eff = phases + torch.matmul(power, self.H.T)
        
        return phases_eff
    
    def get_coupling_matrix(self):
        return self.H.cpu().numpy()
