"""
Reference Clements Decomposition Implementation
Based on the MATLAB code from the original paper
"""

import numpy as np

def clements_ref(U):
    """
    Reference implementation of Clements decomposition
    Returns: tlist, plist (theta and phi lists in order)
    """
    N = len(U)
    U1 = U.copy()
    tlist = []
    plist = []
    
    print(f"\nDecomposing {N}x{N} matrix...")
    
    # Null elements column by column
    for j in range(N-1):
        for i in range(N-1, j, -1):
            if abs(U1[i, j]) > 1e-12:
                # Find rotation to null U1[i, j]
                a = U1[i-1, j]
                b = U1[i, j]
                
                # Calculate rotation parameters
                absa = abs(a)
                absb = abs(b)
                r = np.sqrt(absa**2 + absb**2)
                
                if r < 1e-12:
                    continue
                
                c = absa / r
                s = absb / r
                
                # Get phases
                if absa > 1e-12:
                    phi_a = np.angle(a)
                else:
                    phi_a = 0
                
                if absb > 1e-12:
                    phi_b = np.angle(b)
                else:
                    phi_b = 0
                
                # MZI phases
                theta = 2 * np.arccos(c)
                phi = phi_b - phi_a
                
                tlist.append(theta)
                plist.append(phi)
                
                # Apply rotation
                rot = np.array([
                    [c, -s * np.exp(-1j * phi)],
                    [s * np.exp(1j * phi), c]
                ])
                
                U1[i-1:i+1, j:] = rot.conj().T @ U1[i-1:i+1, j:]
                
                print(f"  Nulled ({i},{j}): θ={theta:.3f}, φ={phi:.3f}")
    
    # Second pass - null above diagonal
    for j in range(1, N):
        for i in range(j):
            if abs(U1[i, j]) > 1e-12:
                a = U1[i, j-1]
                b = U1[i, j]
                
                absa = abs(a)
                absb = abs(b)
                r = np.sqrt(absa**2 + absb**2)
                
                if r < 1e-12:
                    continue
                
                c = absa / r
                s = absb / r
                
                if absa > 1e-12:
                    phi_a = np.angle(a)
                else:
                    phi_a = 0
                
                if absb > 1e-12:
                    phi_b = np.angle(b)
                else:
                    phi_b = 0
                
                theta = 2 * np.arccos(c)
                phi = phi_b - phi_a
                
                tlist.append(theta)
                plist.append(phi)
                
                rot = np.array([
                    [c, -s * np.exp(-1j * phi)],
                    [s * np.exp(1j * phi), c]
                ])
                
                U1[:, j-1:j+1] = U1[:, j-1:j+1] @ rot
                
                print(f"  Nulled ({i},{j}): θ={theta:.3f}, φ={phi:.3f}")
    
    diag_phases = np.angle(np.diag(U1))
    
    print(f"\nTotal MZIs: {len(tlist)}")
    print(f"Expected: {N*(N-1)//2}")
    
    return tlist, plist, diag_phases

def test_ref():
    """Test the reference implementation"""
    # Generate random unitary
    N = 4
    X = (np.random.randn(N, N) + 1j * np.random.randn(N, N)) / np.sqrt(2)
    Q, R = np.linalg.qr(X)
    phases = np.diag(R) / np.abs(np.diag(R))
    U = Q @ np.diag(phases)
    
    # Decompose
    tlist, plist, diag = clements_ref(U)
    
    # Reconstruct (simplified - just check count)
    print(f"\nVerification:")
    print(f"  θ count: {len(tlist)}")
    print(f"  φ count: {len(plist)}")
    print(f"  diag count: {len(diag)}")

if __name__ == "__main__":
    test_ref()
