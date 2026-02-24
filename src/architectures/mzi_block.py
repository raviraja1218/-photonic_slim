"""
MZI Block Module - FINAL VERSION
T = [[cos(θ/2), -i sin(θ/2)],
     [-i sin(θ/2)e^{iφ}, cos(θ/2)e^{iφ}]]
"""

import torch
import torch.nn as nn
import numpy as np

class MZIBlock(nn.Module):
    def __init__(self, init_theta=0.0, init_phi=0.0, trainable=True, device='cpu'):
        super().__init__()
        self.device = device
        
        if trainable:
            self.theta = nn.Parameter(torch.tensor(init_theta, dtype=torch.float32, device=device))
            self.phi = nn.Parameter(torch.tensor(init_phi, dtype=torch.float32, device=device))
        else:
            self.register_buffer('theta', torch.tensor(init_theta, dtype=torch.float32, device=device))
            self.register_buffer('phi', torch.tensor(init_phi, dtype=torch.float32, device=device))
    
    def get_transfer_matrix(self):
        cos_half = torch.cos(self.theta/2)
        sin_half = torch.sin(self.theta/2)
        exp_phi = torch.exp(1j * self.phi)
        
        T = torch.zeros((2, 2), dtype=torch.complex64, device=self.theta.device)
        T[0, 0] = cos_half
        T[0, 1] = -1j * sin_half
        T[1, 0] = -1j * sin_half * exp_phi
        T[1, 1] = cos_half * exp_phi
        return T
    
    def forward(self, x):
        T = self.get_transfer_matrix()
        return x @ T.T
    
    def get_phases(self):
        return self.theta.item(), self.phi.item()
    
    def set_phases(self, theta, phi):
        with torch.no_grad():
            self.theta.fill_(theta)
            self.phi.fill_(phi)
    
    def to(self, device):
        super().to(device)
        self.device = device
        return self
