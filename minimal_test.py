"""
Minimal test to debug Clements decomposition
"""

import torch
import numpy as np

def simple_decomposition_test():
    """Test with a simple known matrix"""
    
    # Create a simple 2x2 unitary (beam splitter)
    theta = np.pi/2  # 50/50 split
    phi = 0.0
    
    # Manual MZI matrix
    BS = (1/np.sqrt(2)) * np.array([[1, 1j], [1j, 1]])
    P_theta = np.diag([np.exp(1j*theta), 1])
    P_phi = np.diag([np.exp(1j*phi), 1])
    U_target = P_phi @ BS @ P_theta @ BS
    
    print("Target matrix (should be 50/50 beamsplitter):")
    print(U_target)
    print(f"|U[0,0]|² = {abs(U_target[0,0])**2:.3f}")
    print(f"|U[0,1]|² = {abs(U_target[0,1])**2:.3f}")
    
    # Try to decompose (should recover theta, phi)
    N = 2
    U_copy = U_target.copy()
    
    # Manual nulling for 2x2
    a = U_copy[0, 0]
    b = U_copy[1, 0]
    
    r = np.sqrt(abs(a)**2 + abs(b)**2)
    cos_val = abs(a)/r
    sin_val = abs(b)/r
    
    phi_a = np.angle(a)
    phi_b = np.angle(b)
    
    recovered_theta = 2 * np.arccos(cos_val)
    recovered_phi = phi_b - phi_a
    
    print(f"\nRecovered phases:")
    print(f"  theta: {recovered_theta:.3f} (expected {theta:.3f})")
    print(f"  phi: {recovered_phi:.3f} (expected {phi:.3f})")
    
    # Reconstruct
    P_theta_rec = np.diag([np.exp(1j*recovered_theta), 1])
    P_phi_rec = np.diag([np.exp(1j*recovered_phi), 1])
    U_reconstructed = P_phi_rec @ BS @ P_theta_rec @ BS
    
    fidelity = abs(np.trace(U_target.conj().T @ U_reconstructed)) / N
    print(f"\nReconstruction fidelity: {fidelity:.6f}")
    
    return fidelity

if __name__ == "__main__":
    simple_decomposition_test()
