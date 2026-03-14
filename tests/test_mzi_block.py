"""
Unit tests for MZIBlock module
Run with: pytest tests/test_mzi_block.py -v
"""

import torch
import numpy as np
import pytest
from src.architectures.mzi_block import MZIBlock

class TestMZIBlock:
    
    def test_initialization(self):
        """Test that MZI initializes correctly"""
        mzi = MZIBlock(init_theta=0.5, init_phi=1.0)
        theta, phi = mzi.get_phases()
        assert abs(theta - 0.5) < 1e-6
        assert abs(phi - 1.0) < 1e-6
    
    def test_matrix_unitarity(self):
        """Test that transfer matrix is unitary: T†T = I"""
        mzi = MZIBlock(init_theta=0.3, init_phi=0.7)
        T = mzi.get_transfer_matrix()
        I = torch.eye(2, dtype=torch.complex64)
        product = T.conj().T @ T
        error = torch.norm(product - I, p='fro')
        assert error < 1e-6, f"Unitarity error too large: {error}"
    
    def test_determinant(self):
        """Test determinant property: det(T) = e^{i(θ+φ)}"""
        theta, phi = 0.4, 0.9
        mzi = MZIBlock(init_theta=theta, init_phi=phi)
        T = mzi.get_transfer_matrix()
        det = torch.det(T)
        expected = torch.exp(1j * (theta + phi))
        error = abs(det - expected)
        assert error < 1e-6, f"Determinant error: {error}"
    
    def test_bar_state(self):
        """Test bar state: θ=0 should give transmission to same port"""
        mzi = MZIBlock(init_theta=0.0, init_phi=0.0)
        T = mzi.get_transfer_matrix()
        # Bar state: input mode 0 should go to output mode 0 with magnitude 1
        assert abs(T[0,0]) > 0.99, "Bar state transmission too low"
        assert abs(T[1,0]) < 0.01, "Cross state leakage too high"
    
    def test_cross_state(self):
        """Test cross state: θ=π should give transmission to opposite port"""
        mzi = MZIBlock(init_theta=np.pi, init_phi=0.0)
        T = mzi.get_transfer_matrix()
        # Cross state: input mode 0 should go to output mode 1 with magnitude 1
        assert abs(T[1,0]) > 0.99, "Cross state transmission too low"
        assert abs(T[0,0]) < 0.01, "Bar state leakage too high"
    
    def test_gradient_flow(self):
        """Test that gradients flow through both parameters"""
        mzi = MZIBlock(trainable=True)
        x = torch.ones(2, dtype=torch.complex64, requires_grad=True)
        
        # Forward pass
        y = mzi(x)
        loss = y.abs().sum()
        
        # Backward pass
        loss.backward()
        
        assert mzi.theta.grad is not None, "θ gradient is None"
        assert mzi.phi.grad is not None, "φ gradient is None"
        assert torch.isfinite(mzi.theta.grad).all(), "θ gradient not finite"
        assert torch.isfinite(mzi.phi.grad).all(), "φ gradient not finite"
    
    def test_parameter_sweep(self):
        """Test behavior across full parameter range"""
        thetas = torch.linspace(0, 2*np.pi, 20)
        transmissions = []
        
        for theta in thetas:
            mzi = MZIBlock(init_theta=theta.item(), init_phi=0.0)
            T = mzi.get_transfer_matrix()
            transmissions.append(abs(T[0,0])**2)  # Bar state power
        
        transmissions = torch.tensor(transmissions)
        # Should oscillate between 0 and 1
        assert transmissions.max() > 0.99, "Max transmission too low"
        assert transmissions.min() < 0.01, "Min transmission too high"
    
    def test_reversible(self):
        """Test that MZI is reversible: applying inverse returns input"""
        mzi = MZIBlock(init_theta=0.7, init_phi=0.3)
        T = mzi.get_transfer_matrix()
        
        # Input vector
        x = torch.tensor([1.0+0j, 0.5+0.5j], dtype=torch.complex64)
        
        # Forward then backward (using conjugate transpose for lossless systems)
        y = T @ x
        x_recovered = T.conj().T @ y
        
        error = torch.norm(x - x_recovered)
        assert error < 1e-6, f"Reversibility error: {error}"

if __name__ == "__main__":
    pytest.main([__file__, "-v"])
