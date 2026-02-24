"""
Clements Mesh - Correct interleaving of row and column operations
"""

import torch
import torch.nn as nn
import numpy as np
from src.architectures.mzi_block import MZIBlock

class ClementsMesh(nn.Module):
    def __init__(self, N, init_phases=None, trainable=True, device='cpu'):
        super().__init__()
        self.N = N
        self.device = device
        self.num_mzis = N * (N - 1) // 2 if N > 1 else 0
        
        self.mzis = nn.ModuleList()
        if init_phases is None:
            for i in range(self.num_mzis):
                mzi = MZIBlock(
                    init_theta=np.random.uniform(0, 2*np.pi),
                    init_phi=np.random.uniform(0, 2*np.pi),
                    trainable=trainable,
                    device=device
                )
                self.mzis.append(mzi)
        else:
            assert len(init_phases) == self.num_mzis
            for theta, phi in init_phases:
                mzi = MZIBlock(
                    init_theta=theta,
                    init_phi=phi,
                    trainable=trainable,
                    device=device
                )
                self.mzis.append(mzi)
        
        if trainable:
            self.diag_phases = nn.Parameter(torch.randn(N, device=device) * 2*np.pi)
        else:
            self.register_buffer('diag_phases', torch.randn(N, device=device) * 2*np.pi)
    
    def get_transfer_matrix(self):
        if self.N == 1:
            return torch.eye(1, dtype=torch.complex64, device=self.diag_phases.device)
        
        device = self.diag_phases.device
        dtype = torch.complex64
        
        # Start with identity
        U = torch.eye(self.N, dtype=dtype, device=device)
        
        # Apply MZIs in Clements order (interleaved)
        mzi_idx = 0
        
        # For each diagonal layer
        for layer in range(self.N):
            # Even layers: apply to odd-even pairs from bottom
            if layer % 2 == 0:
                for i in range(self.N-1, 0, -2):
                    if mzi_idx < len(self.mzis):
                        T_mzi = self.mzis[mzi_idx].get_transfer_matrix()
                        
                        # Create transformation matrix for rows i-1 and i
                        T_full = torch.eye(self.N, dtype=dtype, device=device)
                        T_full[i-1, i-1] = T_mzi[0, 0]
                        T_full[i-1, i] = T_mzi[0, 1]
                        T_full[i, i-1] = T_mzi[1, 0]
                        T_full[i, i] = T_mzi[1, 1]
                        
                        U = T_full @ U
                        mzi_idx += 1
            
            # Odd layers: apply to even-odd pairs from top
            else:
                for i in range(0, self.N-1, 2):
                    if mzi_idx < len(self.mzis):
                        T_mzi = self.mzis[mzi_idx].get_transfer_matrix()
                        
                        T_full = torch.eye(self.N, dtype=dtype, device=device)
                        T_full[i, i] = T_mzi[0, 0]
                        T_full[i, i+1] = T_mzi[0, 1]
                        T_full[i+1, i] = T_mzi[1, 0]
                        T_full[i+1, i+1] = T_mzi[1, 1]
                        
                        U = U @ T_full
                        mzi_idx += 1
        
        # Apply diagonal phases
        D = torch.diag(torch.exp(1j * self.diag_phases))
        U = D @ U
        
        return U
    
    def forward(self, x):
        U = self.get_transfer_matrix()
        return x @ U.T
    
    def get_phases(self):
        phases = [(mzi.get_phases()) for mzi in self.mzis]
        return phases, self.diag_phases.detach().cpu().tolist()
    
    def set_phases(self, mzi_phases, diag_phases=None):
        with torch.no_grad():
            for i, (theta, phi) in enumerate(mzi_phases):
                if i < len(self.mzis):
                    self.mzis[i].set_phases(theta, phi)
            if diag_phases is not None:
                self.diag_phases.copy_(torch.tensor(diag_phases, device=self.diag_phases.device))
    
    def get_parameter_count(self):
        return self.num_mzis * 2 + self.N
    
    def to(self, device):
        super().to(device)
        self.device = device
        for mzi in self.mzis:
            mzi.to(device)
        return self
